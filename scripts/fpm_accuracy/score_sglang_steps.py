# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Score an AISim performance model against forward-pass steps recorded from a live SGLang server.

The measured side is the SGLang native forward-pass metrics (FPM) stream that the ``aisim_core.fpm_hooks``
recorder saves while the server runs a real workload (``build_sglang_step_shards.py`` splits those runs into
``step-capture/seed<S>/c<C>/{warmup,profiling}.jsonl.gz`` shards). Every record is one scheduler iteration with its
scheduled work and its device-timer ``wall_time``. The predicted side prices that same scheduled work through
``RustForwardPassPerfModel.estimate_forward_pass_time_ms``, so the score covers the model, its operation data and the
query convention, never the simulator's own schedule.

Nothing is model specific: the model, system, backend and speculation come from the ``--timing-config`` JSON (the
``ForwardPassPerfModelConfig`` fields a replay compiles), so the same file can drive the replay and this score.

Per step, ``APE = 100 * |pred - measured| / measured``. MAPE is the arithmetic mean over predicted steps, with the
standard error ``std / sqrt(n)``. Idle heartbeats are not steps. Unavailable predictions (the estimator refused, or
returned a non-positive time), invalid measurements (a missing or non-positive ``wall_time``), steps dropped as
shifted or perturbed by a logged serving event are counted next to the MAPE and never turned into zeros. A phase whose
predictions are unavailable for more than ``1 - MIN_COVERAGE`` of its priceable steps is not judged: its verdict is
``incomplete`` (or ``unsupported`` below ``--min-steps`` priced steps), never a pass on the steps that happened to
price. Without speculation the phases are ``prefill``, ``decode`` and ``mixed`` (one forward pass per iteration).
With speculation SGLang records one iteration for several forward passes; the gated phases are then per forward
pass (``prefill``, ``verify``, ``draft``, ``draft_extend``, see ``FORWARDS``) and the whole iteration's ``wall_time``
is a second level that is reported, not gated.
Scoring defaults to the held-out seed; the calibration seed is for diagnosis only.
"""

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path

from scripts.e2e_accuracy.agentx_learned import LEARNED, op_level_query
from scripts.e2e_accuracy.agentx_metrics import percentile, step_accumulator, step_summary
from scripts.release.package_identity import installed_distribution, runtime_module

SCHEMA = "aisim.sglang-step-accuracy/v2"
PHASES = ("prefill", "decode", "mixed", "verify", "draft", "draft_extend")
# SGLang records one iteration per scheduler step. With speculation on, an iteration holds several forward passes.
# The AISimLab step phases are per forward pass (EXTEND -> prefill, TARGET_VERIFY -> verify, the draft worker's decode
# -> draft, DRAFT_EXTEND -> draft_extend): each is the recording's device time of one category against the
# estimator's operations whose names match a pattern (``estimate_forward_pass_detailed``).
# SGLang 0.5.23 times the draft extend that follows a prefill on the target's timer (``_draft_extend_for_prefill``
# runs the draft model eagerly), so it is part of the ``extend`` category: a prefill forward is priced with the
# draft prefill ops too.
FORWARDS = {
    "decode": (
        ("verify", "target_verify", r"generation_"),
        ("draft", "eagle_draft", r"draft_.*_decode_"),
        ("draft_extend", "eagle_draft_extend", r"draft_.*_extend_"),
    ),
    "prefill": (("prefill", "extend", r"(context_|draft_.*_prefill_)"),),
}
# Operations a decode iteration prices outside every forward pass: the GPU work SGLang runs between the forwards'
# device timers and the GPU idle there (``iteration_*``, such as Qwen3.8 MTP's sampling and GDN state commit). The
# recorded ``wall_time`` spans the first timer's start to the last one's end, so they are part of the iteration row;
# no forward pass measures them, so none is priced with them.
ITERATION_ONLY = {"decode": r"iteration_"}
# A phase passes up to its nominal gate plus this many points (owner decision for the Qwen3.8 campaign).
PASS_MARGIN_POINTS = 1.0
# Share of a phase's priceable steps (scored plus unavailable) that must have a prediction before its MAPE is judged.
MIN_COVERAGE = 0.95
# Every operation of an iteration's estimate must belong to exactly one phase pattern, up to floating-point noise: a
# renamed operation would otherwise vanish from every forward pass, an overlapping pattern would count one twice.
ASSIGNMENT_TOLERANCE = 1e-9
HELD_OUT_SEED = 7
CALIBRATION_SEED = 42
SHARD_PATH = re.compile(r"step-capture/seed(\d+)/c(\d+)/(warmup|profiling)\.jsonl\.gz$")
# Bins for the optional breakdown: decode by scheduled requests, prefill and mixed by fresh prefill tokens.
DECODE_BINS = (1, 2, 4, 8, 16, 32, 64)
PREFILL_BINS = (256, 1024, 4096, 8192, 16384)


def request_counts(scheduled):
    """``(prefill requests, decode requests)`` of a record's ``scheduled_requests``.

    A count that is missing or is not a non-negative integer is an error: a negative one would otherwise read as no
    work, so the record would leave the run without a row, an exclusion or an error.
    """
    counts = []
    for key in ("num_prefill_requests", "num_decode_requests"):
        value = scheduled.get(key) if isinstance(scheduled, dict) else None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"scheduled_requests.{key} must be a non-negative integer, got {value!r}")
        counts.append(value)
    return counts


def classify(fpm):
    """``prefill``, ``decode`` or ``mixed`` for a busy iteration; ``None`` for an idle heartbeat."""
    prefill, decode = (count > 0 for count in request_counts(fpm["scheduled_requests"]))
    if prefill and decode:
        return "mixed"
    return "prefill" if prefill else "decode" if decode else None


def categories_of(fpm):
    """The device-time seconds by category of a record (nested in the scheduled work, or at the top level).

    A value that is not a mapping is a malformed timer map and reads as no categories, so the record is reported as
    lacking its device times instead of stopping the run.
    """
    value = fpm["scheduled_requests"].get("device_time_s_by_category") or fpm.get("device_time_s_by_category")
    return value if isinstance(value, dict) else None


def shifted(records, speculative):
    """Flags for steps whose device-time categories lack their own target forward, and the record before.

    With overlap scheduling SGLang 0.5.20 could attribute a step's forward to the adjacent record. The target
    category is ``extend`` for a prefill, ``target_verify`` for a speculative decode round and ``decode`` for a
    plain decode (``eager_runner``/``decode_cuda_graph_runner`` timing names). Records without categories are
    never flagged.
    """
    flags = [False] * len(records)
    for index, fpm in enumerate(records):
        phase = classify(fpm)
        categories = categories_of(fpm)
        if phase is None or not categories:
            continue
        target = "extend" if phase in ("prefill", "mixed") else "target_verify" if speculative else "decode"
        if target not in categories:
            flags[index] = True
            if index:
                flags[index - 1] = True
    return flags


def needs_prefix_lengths(fpm):
    """Whether a step with prefill requests lacks usable per-request cached prefixes (``past_kv_lengths``).

    SGLang hook captures total prefix plus fresh tokens in ``sum_prefill_kv_tokens``; the operation-level query needs
    the cached prefix only, which only ``past_kv_lengths`` gives. Without it the step cannot be priced correctly. A
    pure prefill must hold exactly one entry per request (the query sums the whole list, so an extra entry would be
    priced as cached KV); in a mixed step the prefill requests come first and the decode requests follow.
    """
    s = fpm["scheduled_requests"]
    prefill = s["num_prefill_requests"]
    past = s.get("past_kv_lengths")
    if prefill <= 0:
        return False
    if not isinstance(past, list):
        return True
    if len(past) < prefill if s["num_decode_requests"] else len(past) != prefill:
        return True
    # the entries the query sums must be usable prefixes (a null would end the whole run, a negative one misprice it)
    used = past[:prefill] if s["num_decode_requests"] else past
    return not all(type(prefix) is int and prefix >= 0 for prefix in used)


def query(fpm, width, op_level=True):
    """The query for one recorded step: the operation-level convention (see ``agentx_learned.op_level_query``), or the
    capture as recorded for an estimator that reads it so (``op_level`` false, the learned FPM).

    A pure decode packs its requests by the verification width. SGLang degrades the running requests of a mixed
    step to a plain one-token decode (``ScheduleBatch.mix_with_running``), so a mixed step keeps its decode counters
    unpacked and reads the prefill KV as the cached prefix of the prefill requests, which come first in the
    per-request lists.
    """
    if not op_level:
        return fpm
    if classify(fpm) != "mixed":
        return op_level_query(fpm, width)
    source = fpm["scheduled_requests"]
    s = {key: value for key, value in source.items() if not isinstance(value, list)}
    past = source.get("past_kv_lengths")
    if isinstance(past, list):
        s["sum_prefill_kv_tokens"] = sum(past[: source["num_prefill_requests"]])
    return {**fpm, "scheduled_requests": s}


def speculation_depth(timing_config):
    """The speculative depth (``nextn``) of a timing configuration; the verification width is this plus one.

    The canonical identity is ``speculation: {"kind": "mtp", "params": {"depth": N}}``, with the legacy ``nextn`` as
    the same depth (``MTPScheme.verify_width()`` is ``depth + 1``). The native configuration refuses a ``speculation``
    together with a nonzero ``nextn`` (even an equal one), so that is an error here too, as is a scheme other than MTP,
    which has no phase definition.
    """
    nextn = timing_config.get("nextn") or 0
    speculation = timing_config.get("speculation")
    if speculation and nextn:
        raise ValueError(f"speculation cannot be combined with nextn (got nextn {nextn}); set one of them")
    if not speculation or speculation.get("kind") == "none":
        return int(nextn)
    if speculation.get("kind") != "mtp":
        raise ValueError(f"speculation kind {speculation.get('kind')!r} is not supported: only MTP phases are defined")
    depth = (speculation.get("params") or {}).get("depth")
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError(f"speculation mtp needs an integer depth of at least 1, got {depth!r}")
    return depth


def estimation_mode(timing_config):
    """The requested estimation mode: ``estimation_mode``, or ``forward_model``, its alias in the native configuration.

    The native decoder reads both spellings into one field, so the scorer and the writer must too. A configuration that
    sets both is an error (the native decoder refuses a duplicate field as well). None when neither is set.
    """
    keys = [key for key in ("estimation_mode", "forward_model") if key in timing_config]
    if len(keys) > 1:
        raise ValueError(
            "The timing configuration sets both estimation_mode and forward_model, which name one setting; set one"
        )
    return timing_config[keys[0]] if keys else None


def is_local_model(model):
    """Whether the SDK reads ``model`` as a checkpoint directory (``os.path.isdir``, a relative path included)."""
    return isinstance(model, str) and os.path.isdir(model)


def scorer_identity(path=None):
    """What scored: this file's SHA-256 and, inside a git checkout, the commit and whether this file differs from it.

    ``git_revision`` and ``file_modified`` are None unless the file is tracked by the checkout it sits in: an installed
    or copied script, or an ignored copy under a checkout (``.venv/``), has only its digest, because the checkout's
    commit does not contain it.
    """
    here = Path(path or __file__).resolve()
    identity = {"sha256": sha256_file(here), "git_revision": None, "file_modified": None}
    try:
        head = subprocess.run(
            ["git", "-C", str(here.parent), "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=30
        ).stdout.strip()
        tracked = (
            subprocess.run(
                ["git", "-C", str(here.parent), "ls-files", "--error-unmatch", "--", str(here)],
                capture_output=True,
                timeout=30,
            ).returncode
            == 0
        )
        changed = subprocess.run(
            ["git", "-C", str(here.parent), "status", "--porcelain", "--", str(here)],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return identity
    if tracked and re.fullmatch(r"[0-9a-f]{40}", head):
        identity.update(git_revision=head, file_modified=bool(changed))
    return identity


def runtime_distribution():
    """``{name, version}`` of the installed AISim distribution that is evaluated, or None when none is installed."""
    try:
        dist = installed_distribution()
    except (ImportError, RuntimeError):
        return None
    return {"name": dist.metadata["Name"], "version": dist.version}


def system_spec_sha256(timing_config, resolved=None):
    """SHA-256 of the system spec the estimator resolves, or None when it cannot be named from the configuration.

    ``resolved`` is the ``resolved_roots`` of the same configuration: the spec is then read from those real paths (a
    root that did not exist is skipped), so the digest and the recorded roots come from one resolution of the links.

    With explicit ``systems_paths`` the spec is ``<root>/<system>.yaml`` (roots expanded like the SDK does), named only
    when every root that holds one holds the same file, because the root that built the estimator is not reported.
    Omitted roots, or the ``default`` token, are resolved by the SDK from its environment
    (``AICONFIGURATOR_SYSTEMS_PATH``), its configured roots or the default dataset, which is not visible here; roots
    that a data pin supplies replace the requested ones (``score`` records None when the estimator reports a pin). All
    of those give None.
    """
    system, roots = timing_config.get("system"), timing_config.get("systems_paths")
    if not system or not roots or any(not isinstance(r, str) or r.strip().lower() == "default" for r in roots):
        return None  # decided from the configuration alone: no runtime is needed to say that nothing can be named
    if restores_snapshot(timing_config):
        return None  # a state snapshot may carry its own roots, which the estimator reads instead of these
    systems = runtime_module("aisim_core.data.systems")
    if resolved is not None:
        paths = [Path(found) / f"{system}.yaml" for found in resolved if found is not None]
    else:
        paths = [Path(os.path.abspath(os.path.expanduser(root))) / f"{system}.yaml" for root in roots]
    # The native constructor may skip a root whose data is not usable, so the root that built the estimator is not
    # known: the digest is named only when every root that holds the spec holds the same one.
    digests = {systems.spec_file_sha256(path) for path in paths if path.is_file()}
    return digests.pop() if len(digests) == 1 else None


def restores_snapshot(timing_config):
    """Whether the configuration restores a saved estimator state (``estimator_config.state_snapshot``).

    A packed native snapshot replaces ``systems_paths`` with the roots it carries and does not report that, so the
    configured roots are then not what the estimator reads: neither their spec nor their revision is evidence.
    """
    estimator = timing_config.get("estimator_config")
    return isinstance(estimator, dict) and bool(estimator.get("state_snapshot"))


def resolved_roots(timing_config):
    """The directory each explicit ``systems_paths`` root names right now, or None when the roots are not explicit.

    One entry per configured root: its real path (links followed, ``~`` expanded) or None when it does not exist. The
    export reads the operation-data revision from these, which is what the scorer found, not from whatever a link
    points at on the day of the export. Omitted roots and the ``default`` token are resolved by the SDK from its
    environment and cannot be named here, so they give None, like ``system_spec_sha256``; so does a restored state
    snapshot (``restores_snapshot``), whose own roots may replace the configured ones.
    """
    roots = timing_config.get("systems_paths")
    if not roots or not isinstance(roots, list) or restores_snapshot(timing_config):
        return None
    if any(not isinstance(r, str) or r.strip().lower() == "default" for r in roots):
        return None
    expanded = [os.path.expanduser(r) for r in roots]
    return [os.path.realpath(r) if os.path.exists(r) else None for r in expanded]


def bound_to_roots(timing_config, resolved):
    """``timing_config`` with each explicit ``systems_paths`` root replaced by the real path it was resolved to.

    The estimator then opens the directories that the recorded digest and ``inputs.systems_roots`` describe, even if a
    link is retargeted after the resolution. Every explicit root is resolved (``score`` refuses one that does not
    exist). The configuration that the result records is the one given, not this one.
    """
    if resolved is None:
        return timing_config
    return {**timing_config, "systems_paths": list(resolved)}


def build_estimator(timing_config):
    """One estimator from the evaluated wheel; a reviewed collection pin may be absent from the query slots."""
    engine_step = runtime_module("aisim_core.sdk.rust_engine_step")
    previous = os.environ.get("AIC_ALLOW_UNLISTED_VERSIONS")
    os.environ["AIC_ALLOW_UNLISTED_VERSIONS"] = "1"
    try:
        return engine_step.RustForwardPassPerfModel.best_available(timing_config)
    finally:
        if previous is None:
            del os.environ["AIC_ALLOW_UNLISTED_VERSIONS"]
        else:
            os.environ["AIC_ALLOW_UNLISTED_VERSIONS"] = previous


def composed_op_revision(estimator):
    """Read the commit from the systems root actually selected by the native estimator."""
    diagnostics = getattr(estimator, "diagnostics", None)
    provenance = (diagnostics().get("provenance") or {}) if diagnostics else {}
    if not (root := provenance.get("selected_systems_root")):
        return None
    try:
        source = json.loads((Path(root) / ".aisim-default-systems.json").read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    revision = source.get("revision") if isinstance(source, dict) and source.get("source") == "hf" else None
    return revision if isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision) else None


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_shard(data, name="the shard"):
    """``(records, receive times, SHA-256, content SHA-256)`` of the bytes of one shard, so what was parsed is what was
    hashed. The content digest covers the decompressed lines: two builds of one capture differ in their compressed
    bytes (the gzip header) but not in it.

    Records are the FPM dictionaries exactly as the recorder published them, in record order; the receive time (unix
    seconds) is the recorder's. A record that names a ``version`` other than the integer 1 (null included) is refused
    before anything is priced; one without the key is read as before. A line that holds no FPM record with
    ``scheduled_requests`` is an error naming its 1-based line number (the builder writes only such lines), and so is
    one whose request counts are not non-negative integers, so a verdict is never computed over fewer steps than the
    shard holds.
    """
    records, times = [], []
    content = gzip.decompress(data)
    for number, line in enumerate(io.TextIOWrapper(io.BytesIO(content), encoding="utf-8"), 1):
        raw = json.loads(line)
        fpm = raw.get("fpm") or (raw.get("event") or {}).get("fpm")
        if not (isinstance(fpm, dict) and "scheduled_requests" in fpm):
            raise ValueError(f"{name}: line {number} holds no FPM record with scheduled_requests")
        if "version" in fpm and (type(fpm["version"]) is not int or fpm["version"] != 1):
            raise ValueError(f"FPM record version {fpm['version']!r} is not supported (expected 1)")
        try:
            request_counts(fpm["scheduled_requests"])
        except ValueError as error:
            raise ValueError(f"{name}: line {number}: {error}") from None
        records.append(fpm)
        times.append(raw.get("received_unix_s"))
    return records, times, hashlib.sha256(data).hexdigest(), hashlib.sha256(content).hexdigest()


def read_shard(path):
    """FPM dictionaries of one shard in record order, exactly as the recorder published them."""
    return parse_shard(Path(path).read_bytes(), str(path))[0]


def read_shard_times(path):
    """The recorder's receive time (unix seconds) of each record of a shard, aligned with ``read_shard``."""
    return parse_shard(Path(path).read_bytes(), str(path))[1]


def load_intervals(path):
    """The ``{start, end, reason}`` list of an ``--exclude-intervals`` file; a malformed interval is an error."""
    intervals = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(intervals, list):
        raise ValueError(f"{path} must hold a JSON list of {{start, end, reason}}")
    for item in intervals:
        start, end, reason = (item.get(key) if isinstance(item, dict) else None for key in ("start", "end", "reason"))
        numeric = all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in (start, end))
        if not numeric or start > end or not isinstance(reason, str) or not reason:
            raise ValueError(f"{path}: every interval needs numeric start <= end and a non-empty reason, got {item!r}")
    return intervals


def skip_reasons(times, intervals):
    """Per record: the reason of the first interval holding its receive time, or ``None``.

    ``intervals`` is a list of ``{"start", "end", "reason"}`` in unix seconds, for example the seconds around a late
    kernel load or an allocator retry that the serving log recorded inside a profiling window.
    """
    return [
        next((i["reason"] for i in intervals or [] if t is not None and i["start"] <= t <= i["end"]), None)
        for t in times
    ]


def require_receive_times(records, times, name):
    """Refuse a busy record whose receive time is missing or not finite, for a run that excludes time intervals.

    Whether such a record lies inside an excluded interval is unknown, so it would be scored although the intervals
    say which records to leave out. Idle heartbeats carry no scheduled work and are not steps.
    """
    for index, (fpm, t) in enumerate(zip(records, times, strict=True)):
        if classify(fpm) is not None and _finite(t) is None:
            raise ValueError(
                f"{name}: record {index} has no finite received_unix_s ({t!r}), so --exclude-intervals cannot place it"
            )


def _manifest_paths(root):
    return sorted(root.glob("step-capture/manifest*.json")) + sorted(root.glob("aisim-manifest.json"))


def tree_state(root):
    """What a reader of ``root`` depends on: staging markers, every manifest with its bytes, every shard file name."""
    root = Path(root)
    manifests = {}
    for path in _manifest_paths(root):
        try:
            manifests[path.relative_to(root).as_posix()] = path.read_bytes()
        except FileNotFoundError:
            manifests[path.relative_to(root).as_posix()] = None  # removed by a rollback
    return {
        "building": [path.name for path in _building(root)],
        "manifests": manifests,
        "shards": sorted(path.relative_to(root).as_posix() for path in root.glob("step-capture/seed*/c*/*.jsonl.gz")),
    }


def _manifests_unchanged(root, manifests, snapshots):
    """Whether the manifests are the same files with the bytes that were read, and no build is publishing."""
    if _building(root) or _manifest_paths(root) != manifests:
        return False
    try:
        return all(path.read_bytes() == data for path, data in snapshots.items())
    except FileNotFoundError:
        return False  # one was removed by a rollback


def _building(root):
    """The staging directories of a shard build that is publishing, or was interrupted, under ``step-capture``."""
    return sorted((root / "step-capture").glob(".staging*"))


def shards(root, seeds, window, *, verify=True, digests=False):
    """``(seed, cell, path)`` for the shards of ``seeds`` under ``root``, hash-checked against its manifest.

    With ``digests`` each item is ``(seed, cell, path, expected SHA-256)``, so a caller that reads the bytes again can
    compare what it read with what was checked: the manifest's digest, or, in a tree without a manifest (read
    unverified), the digest of the file when it was enumerated, so a shard replaced before it is read is caught too.

    ``root`` is the directory holding ``step-capture/``. When any ``step-capture/manifest*.json`` (written by
    ``build_sglang_step_shards.py``) or ``aisim-manifest.json`` envelope exists, it must list the shards, every shard
    read must be listed with a matching ``sha256``, and every listed shard of the selected seeds and window must be on
    disk; a tree without a manifest is read unverified. A build that is publishing (its ``.staging*`` directory exists)
    is not a manifest-free capture: the scorer refuses it, and refuses a tree whose shards or manifests changed while
    it was read, so it never scores a part of a build.
    """
    root = Path(root)
    expected = {}
    if _building(root):
        raise ValueError(f"A shard build is in progress or was interrupted under {root / 'step-capture'}")
    manifests = _manifest_paths(root)
    snapshots = {}  # each manifest is read once: its bytes are parsed now and compared again at the end
    for manifest_path in manifests:
        snapshots[manifest_path] = manifest_path.read_bytes()
        manifest = json.loads(snapshots[manifest_path].decode("utf-8"))
        listed = 0
        for item in manifest.get("shards") or manifest.get("artifacts") or []:
            key = item.get("path") or item.get("artifact_id")
            if not SHARD_PATH.search(key):
                continue
            listed += 1
            key = SHARD_PATH.search(key).group(0)
            if expected.setdefault(key, item["sha256"]) != item["sha256"]:
                raise ValueError(f"Manifests disagree on the hash of {key}")
        if verify and not listed:
            # each manifest is checked on its own: another manifest's shards must not vouch for this one
            raise ValueError(f"{manifest_path.name} lists no step-capture shard, so none could be verified")
    found = []
    for path in sorted(root.glob("step-capture/seed*/c*/*.jsonl.gz")):
        relative = path.relative_to(root).as_posix()
        match = SHARD_PATH.search(relative)
        if not match or int(match.group(1)) not in seeds or match.group(3) != window:
            continue
        if verify and expected and relative not in expected:
            raise ValueError(f"Step shard {relative} is not listed in any manifest")
        if verify and relative in expected and sha256_file(path) != expected[relative]:
            raise ValueError(f"Step shard checksum mismatch: {relative}")
        pinned = expected.get(relative) if verify else None
        if verify and digests and pinned is None:
            pinned = sha256_file(path)  # no manifest: the bytes as enumerated are the reference for the later read
        found.append((int(match.group(1)), int(match.group(2)), path, pinned))
    names = [(seed, conc) for seed, conc, *_ in found]
    if len(set(names)) != len(names):
        # seed7 and seed07 (or c8 and c08) are one tier, and their rows would share case IDs
        raise ValueError(f"Several {window} shards name the same seed and concurrency under {root / 'step-capture'}")
    if verify:
        wanted = [
            k for k in expected if (m := SHARD_PATH.search(k)) and int(m.group(1)) in seeds and m.group(3) == window
        ]
        absent = sorted(k for k in wanted if not (root / k).is_file())
        if absent:
            raise ValueError(f"Manifest lists shards that are not on disk: {absent[:3]}")
        enumerated = {item[2].relative_to(root).as_posix() for item in found}
        if set(wanted) - enumerated:
            # on disk now but not when the directory was listed: a build installed them meanwhile
            raise ValueError(
                f"Manifest lists shards that appeared after enumeration: {sorted(set(wanted) - enumerated)[:3]}"
            )
    if not _manifests_unchanged(root, manifests, snapshots):
        raise ValueError(
            "The shards or their manifests changed while they were read (a build is publishing); try again"
        )
    if not found:
        raise ValueError(f"No {window} shards for seeds {sorted(seeds)} under {root / 'step-capture'}")
    return found if digests else [item[:3] for item in found]


def _finite(value):
    """``value`` if it is a finite number, else None (a missing, null, NaN or infinite measurement)."""
    ok = isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    return value if ok else None


# Squares and sums of errors must stay finite, so an error beyond this (a measurement of 1e-160 s) is not scored.
MAX_ERROR_PERCENT = 1e100
# A finite prediction that far from a usable measurement is an unavailable prediction, not an invalid measurement.
OUT_OF_RANGE = "prediction_error:the error against this measurement is outside the supported range"


def within_error_range(predicted, measured):
    """Whether ``predicted`` against ``measured`` is an error that the pooled statistics can hold."""
    return math.isfinite(error := 100 * abs(predicted / measured - 1)) and error <= MAX_ERROR_PERCENT


def _ms(seconds):
    """A time in seconds as milliseconds, or None when it is not a finite number or overflows (``1e308`` s)."""
    value = _finite(seconds)
    if value is None:
        return None
    milliseconds = value * 1e3
    return milliseconds if math.isfinite(milliseconds) else None


def spec_fields(fpm):
    """Accept length, verify width and device-time categories of a record, with unusable numbers as None.

    The row is exported as strict JSON, so a NaN or infinite value must not reach it.
    """
    s = fpm["scheduled_requests"]
    accepted = s.get("spec_accept_lengths", fpm.get("spec_accept_lengths"))
    finite = [_finite(a) for a in accepted] if isinstance(accepted, list) else []
    categories = categories_of(fpm)
    # the values pass one by one, but their sum can overflow ([1e308, 1e308]), which strict JSON cannot hold
    mean = (sum(finite) / len(finite)) if finite and None not in finite else None
    return {
        "accept_length": _finite(mean),
        "verify_width": _finite(s.get("spec_num_draft_tokens", fpm.get("spec_num_draft_tokens"))),
        "categories": {k: _finite(v) for k, v in categories.items()} if isinstance(categories, dict) else categories,
    }


WALL_TIME_INVALID = "wall_time is missing or not positive"


def judge_iteration(estimator, fpm, row, width, op_level, *, skipped, is_shifted, wall_time_matters=True):
    """``((status, reason), predicted_ms)`` of one iteration.

    A dropped step, an unusable verify width and an unknown cached prefix decide the status as they are; otherwise the
    estimator prices the step. ``wall_time_matters`` False judges it without the iteration's own measurement (a missing
    or non-positive ``wall_time``, or one the estimate misses by more than the error limit), which is how the forward
    passes of a speculative iteration are judged: each has its own device timer, and the iteration's ``wall_time`` must
    not take them out of the truth table.
    """
    s = fpm["scheduled_requests"]
    measured = row["measured_ms"]
    usable = measured is not None and math.isfinite(measured) and measured > 0
    raw = s.get("spec_num_draft_tokens", fpm.get("spec_num_draft_tokens"))
    if skipped:
        return ("dropped", skipped), None
    if is_shifted:
        return ("dropped", "device time attributed to an adjacent record"), None
    if wall_time_matters and not usable:
        return ("invalid", WALL_TIME_INVALID), None
    if row["verify_width"] is None and raw is not None:
        return ("invalid", f"recorded verify width {raw!r} is not a finite number"), None
    if row["verify_width"] is not None and row["verify_width"] < 0:
        return ("invalid", f"recorded verify width {row['verify_width']} is negative"), None
    # only the explicit zero is the plain-decode sentinel (one token per request); a fractional width is not a width
    recorded_width = None if row["verify_width"] is None else (1 if row["verify_width"] == 0 else row["verify_width"])
    if row["kind"] != "prefill" and recorded_width is not None and recorded_width != width:
        return ("invalid", f"recorded verify width {row['verify_width']} differs from the configured {width}"), None
    if op_level and needs_prefix_lengths(fpm):
        return ("invalid", "prefill step without usable past_kv_lengths: its cached prefix is unknown"), None
    try:
        predicted = estimator.estimate_forward_pass_time_ms([query(fpm, width, op_level)])
    except (ValueError, RuntimeError) as error:
        return ("unavailable", f"{type(error).__name__}: {error}"[:200]), None
    if predicted is None or not (math.isfinite(predicted) and predicted > 0):
        return ("unavailable", f"estimate {predicted!r} is not positive"), None
    if wall_time_matters and usable and not within_error_range(predicted, measured):
        # the measurement is usable; only the prediction cannot be scored, so it stays in truth and coverage
        return ("unavailable", OUT_OF_RANGE), None
    return ("scored", None), predicted


def score_window(estimator, records, width, *, drop_shifted, phase_ops=None, skip=None, op_level=True):
    """Per-step rows for one shard; ``status`` is ``scored``, ``unavailable``, ``invalid`` or ``dropped``.

    ``width`` is the verification width (``speculation_depth + 1``) of the timing configuration. A decode or mixed step
    whose recorded ``spec_num_draft_tokens`` (when the capture carries it) differs from it was captured with other
    speculation than the model is configured for, so it is ``invalid`` instead of priced at the wrong width.
    Without speculation each iteration is one forward pass and its row is at ``level`` ``forward``. With speculation
    the iteration row is at ``level`` ``iteration`` (the recorded ``wall_time``, which E2E latency is made of), and a
    scored prefill or decode iteration adds one ``forward`` row per forward pass it holds (see ``FORWARDS``).
    ``skip`` holds, per record, a reason to drop it as an event-perturbed step (see ``skip_reasons``), or ``None``.
    A step with prefill requests and no ``past_kv_lengths`` is ``invalid`` for an operation-level estimator
    (``op_level``): its cached prefix is unknown, so it would be priced with fresh tokens as cached KV.
    """
    skip = skip or [None] * len(records)
    flags = shifted(records, width > 1) if drop_shifted else [False] * len(records)
    rows = []
    for index, (fpm, is_shifted, skipped) in enumerate(zip(records, flags, skip, strict=True)):
        phase = classify(fpm)
        if phase is None:
            continue
        s = fpm["scheduled_requests"]
        measured = _ms(fpm.get("wall_time"))
        decoders = s["num_decode_requests"] * max(width, 1)
        row = {
            "index": index,
            "level": "iteration" if width > 1 else "forward",
            "kind": phase,
            "phase": phase,
            "batch_size": s["num_prefill_requests"] + s["num_decode_requests"],
            "num_tokens": s["sum_prefill_tokens"] + (decoders if phase != "mixed" else s["num_decode_requests"]),
            "context_len": s["sum_prefill_kv_tokens"] + s["sum_decode_kv_tokens"],
            "prefill_requests": s["num_prefill_requests"],
            "prefill_tokens": s["sum_prefill_tokens"],
            "prefill_kv_tokens": s["sum_prefill_kv_tokens"],
            "decode_requests": s["num_decode_requests"],
            "decode_kv_tokens": s["sum_decode_kv_tokens"],
            "measured_ms": measured,
            "predicted_ms": None,
            **spec_fields(fpm),
        }
        outcome, predicted = judge_iteration(
            estimator, fpm, row, width, op_level, skipped=skipped, is_shifted=is_shifted
        )
        row["predicted_ms"] = predicted
        status, reason = outcome
        rows.append({**row, "status": status, **({"reason": reason} if reason else {})})
        if width > 1 and phase in FORWARDS:
            forward_outcome = outcome
            if outcome in (("invalid", WALL_TIME_INVALID), ("unavailable", OUT_OF_RANGE)):
                # the iteration's wall_time is its own measurement: the forward passes carry their own device timers
                forward_outcome, _ = judge_iteration(
                    estimator,
                    fpm,
                    row,
                    width,
                    op_level,
                    skipped=skipped,
                    is_shifted=is_shifted,
                    wall_time_matters=False,
                )
            rows += forward_rows(estimator, fpm, row, width, phase_ops, forward_outcome, op_level)
    return rows


def forward_tokens(phase, iteration, width):
    """Tokens one forward pass processes: verify and draft extend run ``width`` tokens per request, the draft decodes
    (``width - 2`` of them, one token per request each) run in one case, and a prefill runs its fresh tokens."""
    requests = iteration["decode_requests"]
    if phase == "draft":
        return requests * max(width - 2, 0)
    if phase in ("verify", "draft_extend"):
        return requests * width
    return iteration["num_tokens"]


def forward_rows(estimator, fpm, iteration, width, phase_ops, outcome=("scored", None), op_level=True):
    """Rows for the forward passes of one speculative iteration, one per ``FORWARDS`` entry of its kind.

    Measured is the recording's device time of the forward's category. Predicted is the sum of the estimator's
    operations whose names match the forward's pattern; an estimator without that breakdown, or a breakdown with no
    matching operation, leaves the forward ``unavailable``. So does an iteration with an operation that matches none
    of its kind's patterns (its time would be missing from every forward pass) or more than one (it would be counted
    in several), beyond ``ASSIGNMENT_TOLERANCE`` of the estimate. An operation of the kind's ``ITERATION_ONLY``
    pattern belongs to the iteration alone: it is in no forward pass and is not unassigned (matching a forward pass's
    pattern too makes it ambiguous). An estimator without the breakdown
    (``AttributeError``) is ``prediction_unsupported``; one whose breakdown raises ``ValueError`` or ``RuntimeError``
    after the iteration priced is a ``prediction_error`` carrying the message. A response without rank or operation
    evidence (learned, regression and whole-model estimators, or no rank at all) is ``prediction_unsupported``; a
    malformed one (a ``max_rank`` outside ``ranks``, a rank that is not a mapping) is a bug and propagates. The
    estimate's ``correction_factor`` multiplies the phase sums, as it does the iteration's estimate (the operations
    are uncorrected); one that is not a positive finite number leaves the forward passes ``unavailable``. A forward
    pass without a usable measurement is ``invalid`` in every path (the writer drops those from the truth table),
    unless its iteration was ``dropped``. An iteration
    that was not scored (``outcome`` is its status and reason) passes both on, so its forward passes are counted as
    dropped, invalid or unavailable, never omitted.
    """
    overrides = phase_ops or {}
    categories = iteration["categories"] or {}
    status, reason = outcome
    operations = breakdown_error = None
    correction = 1.0
    detailed = getattr(estimator, "estimate_forward_pass_detailed", None)  # absent: unsupported, not an error
    if status == "scored" and detailed is not None:
        try:
            detail = detailed([query(fpm, width, op_level)])
        except (ValueError, RuntimeError) as error:
            breakdown_error = f"{type(error).__name__}: {error}"[:200]
        else:
            ranks, max_rank = detail.get("ranks"), detail.get("max_rank")
            if ranks and max_rank is not None:  # learned, regression and whole-model estimators have no operations
                if isinstance(max_rank, bool) or not isinstance(max_rank, int) or not 0 <= max_rank < len(ranks):
                    raise IndexError(f"max_rank {max_rank!r} is not an index of the {len(ranks)} ranks")
                operations = ranks[max_rank].get("operations") or None
            # the operations sum to the uncorrected latency of the maximum rank; the model's estimate is that times
            # the correction factor, so the forward passes carry it too
            factor = detail.get("correction_factor")
            correction = 1.0 if factor is None else factor
            if (
                isinstance(correction, bool)
                or not isinstance(correction, int | float)
                or not (math.isfinite(correction) and correction > 0)
            ):
                breakdown_error = f"invalid correction_factor {factor!r}"
    patterns = {
        phase: re.compile(overrides.get(f"{iteration['kind']}:{phase}", default))
        for phase, _, default in FORWARDS[iteration["kind"]]
    }
    outside = re.compile(ITERATION_ONLY[iteration["kind"]]) if iteration["kind"] in ITERATION_ONLY else None
    unassigned = ambiguous = None
    if operations:
        total = sum(o["latency_ms"] for o in operations)
        hits = [
            sum(1 for p in patterns.values() if p.match(o["name"])) + bool(outside and outside.match(o["name"]))
            for o in operations
        ]
        unassigned = sum(o["latency_ms"] for o, n in zip(operations, hits, strict=True) if n == 0)
        ambiguous = sum(o["latency_ms"] for o, n in zip(operations, hits, strict=True) if n > 1)
    rows = []
    for phase, category, default in FORWARDS[iteration["kind"]]:
        part = {
            **iteration,
            "level": "forward",
            "phase": phase,
            "num_tokens": forward_tokens(phase, iteration, width),
            "predicted_ms": None,
            "iteration_phase": iteration["kind"],
        }
        measured = _ms(categories.get(category))
        part["measured_ms"] = measured
        if status == "dropped":
            rows.append({**part, "status": status, "reason": reason})
        elif measured is None:
            rows.append({**part, "status": "invalid", "reason": f"no {category} device time"})
        elif not (math.isfinite(measured) and measured > 0):
            rows.append({**part, "status": "invalid", "reason": "non-positive forward time"})
        elif status != "scored":
            rows.append({**part, "status": status, "reason": reason})
        else:
            matched = [o["latency_ms"] for o in operations or [] if patterns[phase].match(o["name"])]
            if breakdown_error:
                rows.append({**part, "status": "unavailable", "reason": breakdown_error})
            elif not matched:
                rows.append({**part, "status": "unavailable", "reason": "prediction_unsupported:mtp_phase_breakdown"})
            elif ambiguous > ASSIGNMENT_TOLERANCE * total:
                rows.append({**part, "status": "unavailable", "reason": "prediction_unsupported:ambiguous_operations"})
            elif unassigned > ASSIGNMENT_TOLERANCE * total:
                rows.append({**part, "status": "unavailable", "reason": "prediction_unsupported:unassigned_operations"})
            elif not sum(matched) > 0:
                rows.append({**part, "status": "unavailable", "reason": "estimate is not positive"})
            elif not (math.isfinite(sum(matched) * correction) and sum(matched) * correction > 0):
                rows.append(
                    {**part, "status": "unavailable", "reason": "corrected estimate is not positive and finite"}
                )
            elif not within_error_range(sum(matched) * correction, measured):
                rows.append({**part, "status": "unavailable", "reason": OUT_OF_RANGE})
            else:
                rows.append({**part, "status": "scored", "predicted_ms": sum(matched) * correction})
    return rows


def _bin(value, edges):
    for edge in edges:
        if value <= edge:
            return f"<={edge}"
    return f">{edges[-1]}"


def bin_label(row):
    if row["kind"] == "decode":
        return "decode_requests " + _bin(row["decode_requests"], DECODE_BINS)
    return "prefill_tokens " + _bin(row["prefill_tokens"], PREFILL_BINS)


def coverage(counts):
    """Share of the steps a predictor could have priced (scored plus unavailable) that it did; ``None`` if none."""
    priced = counts["scored"] + counts["unavailable"]
    return counts["scored"] / priced if priced else None


def total_error_percent(scored):
    """``(sum predicted / sum measured - 1) * 100`` of scored rows, on a common scale when a plain sum overflows, and
    None when even that is not representable (the per-row scores and the coverage stay)."""
    predicted, measured = sum(r["predicted_ms"] for r in scored), sum(r["measured_ms"] for r in scored)
    if not (math.isfinite(predicted) and math.isfinite(measured)):
        scale = max(max(r["predicted_ms"], r["measured_ms"]) for r in scored)
        predicted = math.fsum(r["predicted_ms"] / scale for r in scored)
        measured = math.fsum(r["measured_ms"] / scale for r in scored)
    error = (predicted / measured - 1) * 100 if measured > 0 else None
    return error if error is not None and math.isfinite(error) else None


def summarize(rows):
    """Counts, MAPE with standard error, bias and tails for one group of step rows."""
    by_status = defaultdict(int)
    for row in rows:
        by_status[row["status"]] += 1
    scored = [r for r in rows if r["status"] == "scored"]
    ape = [abs(r["predicted_ms"] / r["measured_ms"] - 1) * 100 for r in scored]
    signed = [(r["predicted_ms"] / r["measured_ms"] - 1) * 100 for r in scored]
    out = {
        "eligible": len(rows),
        "scored": len(scored),
        "unavailable": by_status["unavailable"],
        "invalid": by_status["invalid"],
        "dropped": by_status["dropped"],
        "accumulator": {**step_accumulator(ape), "sum_signed": math.fsum(signed)},
        "coverage": None,
        "mape": None,
        "se": None,
        "signed_bias": None,
        "median_ape": None,
        "p90_ape": None,
        "total_error": None,
        "measured_p50_ms": None,
        "mean_accept_length": None,
    }
    if ape:
        ordered = sorted(ape)
        out.update(
            mape=sum(ape) / len(ape),
            signed_bias=sum(signed) / len(signed),
            median_ape=percentile(ordered, 50),
            p90_ape=percentile(ordered, 90),
            total_error=total_error_percent(scored),
            measured_p50_ms=percentile(sorted(r["measured_ms"] for r in scored), 50),
        )
        summary = step_summary(out["accumulator"])
        out["se"] = summary["se"] if summary else None
    out["coverage"] = coverage(out)
    accepted = [r["accept_length"] for r in rows if r.get("accept_length") is not None]
    if accepted:
        out["mean_accept_length"] = _finite(sum(accepted) / len(accepted))  # the sum of finite rows can overflow
    return out


def pool(summaries):
    """Exact pooled MAPE and standard error from per-group accumulators (a micro average over steps)."""
    total = {"n": 0, "sum_ape": 0.0, "sum_sq_ape": 0.0, "sum_signed": 0.0}
    counts = dict.fromkeys(("eligible", "scored", "unavailable", "invalid", "dropped"), 0)
    for item in summaries:
        for key in total:
            total[key] += item["accumulator"][key]
        for key in ("eligible", "scored", "unavailable", "invalid", "dropped"):
            counts[key] += item[key]
    result = {
        **counts,
        "accumulator": total,
        "coverage": coverage(counts),
        "mape": None,
        "se": None,
        "signed_bias": None,
    }
    if total["n"]:
        result["mape"] = total["sum_ape"] / total["n"]
        result["signed_bias"] = total["sum_signed"] / total["n"]
        summary = step_summary(total)
        result["se"] = summary["se"] if summary else None
    return result


def verdict(summary, gate, min_steps):
    """``pass`` up to ``gate + PASS_MARGIN_POINTS`` percent, else ``fail``, for a phase that is priced well enough.

    ``gate`` is the nominal threshold. The summary also records whether the MAPE is within the nominal gate itself.
    Not judged: ``unsupported`` (the predictor could not price ``min_steps`` steps although the phase has steps it
    tried to price), ``incomplete`` (fewer than ``MIN_COVERAGE`` of the priceable steps have a prediction, so a MAPE
    over the rest says little) and ``pending evidence`` (too few measured steps).
    """
    if gate is None:
        return "measured, no threshold"
    if summary["scored"] < min_steps:
        return "unsupported" if summary["unavailable"] >= min_steps else "pending evidence"
    if summary["coverage"] is not None and summary["coverage"] < MIN_COVERAGE:
        return "incomplete"
    return "pass" if summary["mape"] <= gate + PASS_MARGIN_POINTS else "fail"


def gate_fields(summary, gate):
    """Nominal gate, pass line and whether the MAPE meets the nominal gate itself."""
    if gate is None:
        return {"gate_percent": None, "pass_line_percent": None, "within_nominal_gate": None}
    return {
        "gate_percent": gate,
        "pass_line_percent": gate + PASS_MARGIN_POINTS,
        "within_nominal_gate": None if summary["mape"] is None else summary["mape"] <= gate,
    }


def _same_destination(first, second):
    """Whether two output paths name one file (the same path once resolved, or one file under two names)."""
    first, second = Path(first), Path(second)
    if first.resolve() == second.resolve():
        return True
    return first.exists() and second.exists() and first.samefile(second)


def refuse_output_over_input(outputs, inputs):
    """Refuse an output that names one of the files being read (the same path, a link to it or a hard link of it).

    ``outputs`` maps an option name to its path (None when not given); a result written over a shard, a manifest or the
    timing file would replace the evidence it was computed from, and the command would still report success.
    """
    for option, destination in outputs.items():
        if destination is None:
            continue
        for source in inputs:
            if _same_destination(destination, source):
                raise ValueError(f"{option} {destination} is one of the inputs ({source}); name another file")


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parse_gates(values):
    gates = {}
    for item in values or []:
        phase, _, number = item.partition("=")
        if phase not in PHASES or not number:
            raise ValueError(f"--gate expects <{'|'.join(PHASES)}>=<percent>, got {item!r}")
        gates[phase] = float(number)
        if not math.isfinite(gates[phase]):
            raise ValueError(f"--gate needs a finite percent, got {item!r}")
    return gates


def parse_phase_ops(values):
    """``<iteration>:<phase>=regex`` overrides for the operation-name patterns of the forward passes."""
    known = {f"{kind}:{phase}" for kind, entries in FORWARDS.items() for phase, _, _ in entries}
    patterns = {}
    for item in values or []:
        key, _, pattern = item.partition("=")
        if key not in known or not pattern:
            raise ValueError(f"--mtp-phase-ops expects <{'|'.join(sorted(known))}>=<regex>, got {item!r}")
        patterns[key] = re.compile(pattern).pattern
    return patterns


def forward_phases(width):
    """The forward-level phases a configuration produces: per forward pass with speculation, else per iteration."""
    return ("prefill", "verify", "draft", "draft_extend") if width > 1 else ("prefill", "decode", "mixed")


def _reject_duplicate_keys(pairs):
    """``dict(pairs)``, but a key that appears twice in one object is an error (a plain decode keeps the last one)."""
    keys = [key for key, _ in pairs]
    duplicated = sorted({key for key in keys if keys.count(key) > 1})
    if duplicated:
        raise ValueError(f"The timing configuration lists {duplicated} more than once in one object")
    return dict(pairs)


def score(args):
    scorer_start = scorer_identity()  # captured before anything is priced: this is the code the run starts with
    timing_config = json.loads(
        Path(args.timing_config).read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys
    )
    if args.pairs_out and _same_destination(args.out, args.pairs_out):
        # the result would overwrite the pairs file that its own digest names
        raise ValueError(f"--out and --pairs-out name the same file: {args.out}")
    root = Path(args.shards)
    refuse_output_over_input(
        {"--out": args.out, "--pairs-out": args.pairs_out},
        [
            Path(args.timing_config),
            *([Path(args.exclude_intervals)] if args.exclude_intervals else []),
            *_manifest_paths(root),
            *root.glob("step-capture/seed*/c*/*.jsonl.gz"),  # every shard of the tree, selected or not
        ],
    )
    # a local checkpoint is pinned by its config.json as it is when the estimator is built, not when a record is
    # written;
    # the SDK reads any existing directory as a checkpoint, a relative path included
    model = timing_config.get("model")
    model_local = is_local_model(model)
    model_config = Path(model) / "config.json" if model_local else None
    model_config_sha256 = sha256_file(model_config) if model_config and model_config.is_file() else None
    systems_roots = resolved_roots(
        timing_config
    )  # one resolution of the links: the digest, the record and the estimator
    if systems_roots is not None and None in systems_roots:
        # the estimator would open such a root by its configured string, so a link created while it is built could be
        # read although the record names no directory for it
        absent = [root for root, found in zip(timing_config["systems_paths"], systems_roots, strict=True) if not found]
        raise ValueError(
            f"systems_paths roots that do not exist: {absent}; the record could not name the data that is read"
        )
    spec_sha256 = system_spec_sha256(timing_config, systems_roots)  # the spec the estimator is about to read
    if any(int(timing_config.get(key) or 1) > 1 for key in ("attention_dp", "attention_dp_size")):
        raise ValueError("attention_dp > 1 needs one record per DP rank joined by iteration; not supported")
    mode = estimation_mode(timing_config)
    if mode not in ("op_level", LEARNED):
        # auto, unset, fpm_interpolation and fpm_regression may all be selected or fallen back to by the runtime, which
        # reads a packed operation-level query as recorded counts: the query convention has to follow the estimator
        raise ValueError(f"estimation_mode must be 'op_level' or {LEARNED!r} to be scored, got {mode!r}")
    # the learned FPM reads captures as recorded; operation-level timing reads replay's query convention
    op_level = mode != LEARNED
    if mode == LEARNED and timing_config.get("fallback_policy") != "deny":
        # the native configuration refuses it too; said here, before an estimator is built
        raise ValueError(f"{LEARNED!r} scoring needs fallback_policy 'deny' in the timing configuration")
    if op_level and timing_config.get("fallback_policy") != "deny":
        # with fallback allowed the runtime may select another estimator, which would read the packed query as counts
        # and which it does not report, so the verdicts could describe the wrong model; refused before one is built
        raise ValueError("op-level scoring needs fallback_policy 'deny' in the timing configuration")
    width = speculation_depth(timing_config) + 1
    estimator = build_estimator(bound_to_roots(timing_config, systems_roots))
    dataset_revisions = dict(getattr(estimator, "dataset_revisions", None) or {})
    if dataset_revisions:
        spec_sha256 = None  # a data pin replaced the requested roots: the spec that was read is not the one named
    if (
        op_level
        and "op-latency" not in dataset_revisions
        and not restores_snapshot(timing_config)
        and (op_revision := composed_op_revision(estimator))
    ):
        dataset_revisions["op-latency"] = op_revision
    gates = parse_gates(args.gate)
    unproducible = sorted(set(gates) - set(forward_phases(width)))
    if unproducible:
        raise ValueError(
            f"With speculation depth {width - 1} the forward-level phases are {', '.join(forward_phases(width))}; a "
            f"{' and a '.join(f'{p} gate' for p in unproducible)} would judge nothing. Gate those phases instead."
        )
    phase_ops = parse_phase_ops(args.mtp_phase_ops)
    intervals = load_intervals(args.exclude_intervals) if args.exclude_intervals else []
    seeds = set(args.seeds)
    groups = defaultdict(list)  # (level, seed, conc, phase) -> rows
    pairs = []
    manifest_hashes, content_hashes, drop_modes, content_owner = {}, {}, {}, {}
    before = tree_state(args.shards)
    selected = shards(args.shards, seeds, args.window, digests=True)
    missing = sorted(seeds - {item[0] for item in selected})
    if missing:
        # a requested seed that supplied no shard is not evidence about that seed
        raise ValueError(
            f"No {args.window} shard for requested seeds {missing} under {Path(args.shards) / 'step-capture'}"
        )
    for seed, conc, path, expected in selected:
        relative = path.relative_to(args.shards).as_posix()
        records, times, digest, content = parse_shard(
            path.read_bytes(), relative
        )  # one read: the rows are the bytes hashed
        if expected is not None and digest != expected:
            raise ValueError(f"Step shard checksum mismatch: {relative}")  # replaced since it was listed or checked
        if content_owner.setdefault(content, relative) != relative:
            # the same capture under two tiers would be priced twice under different case IDs
            raise ValueError(
                f"{relative} holds the same capture content as {content_owner[content]}; scoring both would count its "
                "steps twice"
            )
        if intervals:
            require_receive_times(records, times, relative)
        # an idle heartbeat needs no time, so it is not compared with the intervals (its entry stays None, aligned)
        busy_times = [t if classify(r) is not None else None for r, t in zip(records, times, strict=True)]
        skip = skip_reasons(busy_times, intervals) if intervals else None
        drop = {"on": True, "off": False}.get(args.drop_shifted, any(categories_of(r) for r in records))
        manifest_hashes[relative] = digest
        content_hashes[relative] = content
        drop_modes[relative] = drop
        rows = score_window(
            estimator, records, width, drop_shifted=drop, phase_ops=phase_ops, skip=skip, op_level=op_level
        )
        for row in rows:
            row.update(seed=seed, conc=conc, lanes=conc, window=args.window)
            name = row["phase"] if row["level"] == "forward" else f"iteration_{row['phase']}"
            row["case_id"] = f"{args.cell}:s{seed}:c{conc}:i{row['index']}:{name}"
            groups[(row["level"], seed, conc, row["phase"])].append(row)
            pairs.append(row)
    replaced = []
    for relative, digest in manifest_hashes.items():
        try:
            if sha256_file(Path(args.shards) / relative) != digest:
                replaced.append(relative)
        except FileNotFoundError:
            replaced.append(relative)
    if replaced or tree_state(args.shards) != before:
        # a build published, rolled back or retried while the shards were read: part of one is not a capture to score
        raise ValueError(
            f"The shards or their manifests changed while they were scored ({replaced[:3] or 'the tree'}); "
            "try again once the build has finished"
        )
    if resolved_roots(timing_config) != systems_roots:
        # a link was retargeted or a root appeared or vanished: which operation data priced the steps is not known
        raise ValueError(f"systems_paths {timing_config.get('systems_paths')} resolved differently while scoring")
    scorer_end = scorer_identity()
    if scorer_end != scorer_start:
        # the checkout was updated while scoring: which code priced the steps is not known, so no commit is attributed
        scorer_start = {**scorer_start, "git_revision": None, "file_modified": None, "changed_during_scoring": True}
    cells = []
    for (level, seed, conc, phase), rows in sorted(groups.items()):
        cells.append({"level": level, "seed": seed, "conc": conc, "phase": phase, **summarize(rows)})

    def by_level(level, judged):
        out = {}
        for phase in PHASES:
            selected = [c for c in cells if c["level"] == level and c["phase"] == phase]
            if selected or (judged and phase in gates):  # a gated phase without steps is pending, not absent
                out[phase] = pool(selected)
                out[phase]["verdict"] = verdict(out[phase], gates.get(phase) if judged else None, args.min_steps)
                out[phase].update(gate_fields(out[phase], gates.get(phase) if judged else None))
        return out

    bins = defaultdict(list)
    for row in pairs:
        bins[(row["level"], row["phase"], bin_label(row))].append(row)
    result = {
        "schema": SCHEMA,
        "label": args.cell,
        "seeds": sorted(seeds),
        "held_out_seed": HELD_OUT_SEED,
        "window": args.window,
        "inputs": {
            "shards": manifest_hashes,
            "shard_content_sha256": content_hashes,
            "timing_config": timing_config,
            "phase_ops": phase_ops,
            "exclude_intervals": intervals,
            "drop_shifted": drop_modes,
            "model_local": model_local,
            "model_config_sha256": model_config_sha256,
            "system_spec_sha256": spec_sha256,
            "systems_roots": systems_roots,
        },
        "runtime": {
            "estimator": type(estimator).__name__,
            "dataset_revisions": dataset_revisions or None,
            "distribution": runtime_distribution(),
            "scorer": scorer_start,
        },
        "gates_percent": gates,
        "min_steps": args.min_steps,
        "phases": by_level("forward", True),
        "iterations": by_level("iteration", False),
        "cells": cells,
        "bins": [{"level": lv, "phase": p, "bin": b, **summarize(r)} for (lv, p, b), r in sorted(bins.items())],
        "outputs": {"pairs_sha256": None, "pairs_rows": None},
    }
    if args.pairs_out:
        # no file name and a fixed time in the gzip header: the same rows hash the same wherever they are written; the
        # digest is that of these bytes, not of whatever sits at the path when it is read again
        buffer = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0) as stream:
            for row in pairs:
                stream.write((json.dumps(row, default=str, allow_nan=False) + "\n").encode())
        data = buffer.getvalue()
        Path(args.pairs_out).write_bytes(data)
        result["outputs"] = {"pairs_sha256": hashlib.sha256(data).hexdigest(), "pairs_rows": len(pairs)}
    Path(args.out).write_text(json.dumps(result, indent=1, default=str, allow_nan=False), encoding="utf-8")
    return result


def merge(args):
    """Pool several per-cell results into one label, for example every cell of one SKU.

    Inputs must be distinct cells that scored the same seeds and window; pooling the calibration seed or the
    warm-up window needs ``--allow-diagnostic`` so a diagnostic number is never taken for the held-out one.
    """
    refuse_output_over_input({"--out": args.out}, args.result)
    results = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.result]
    stale = sorted({r.get("schema") for r in results} - {SCHEMA})
    if stale:
        raise ValueError(f"Merge inputs have schema {stale}, expected {SCHEMA}")
    labels = [r["label"] for r in results]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Duplicate cell labels in merge inputs: {sorted(labels)}")
    owner = {}
    for r in results:
        if "inputs" not in r:
            raise ValueError(f"{r['label']}: merge takes per-cell score results, not an earlier merge")
        # the file digest sees one file twice; the content digest (decompressed rows) also one capture built twice. An
        # older result has only the file digest and is checked by it alone.
        pairs = [*r["inputs"]["shards"].items(), *(r["inputs"].get("shard_content_sha256") or {}).items()]
        for path, digest in pairs:
            if owner.setdefault(digest, r["label"]) != r["label"]:
                raise ValueError(
                    f"{path} was scored in both {owner[digest]} and {r['label']}; pooling would count it twice"
                )
    # cells that define a phase differently or select steps differently must not be pooled into one number
    definitions = {json.dumps(r["inputs"].get("phase_ops") or {}, sort_keys=True) for r in results}
    modes = {mode for r in results for mode in (r["inputs"].get("drop_shifted") or {None: None}).values()}
    # a plain cell times a prefill by the iteration's wall time, a speculative one by the extend device timer
    speculative = {speculation_depth(r["inputs"]["timing_config"]) > 0 for r in results}
    # an operation-level and a learned estimator are different models: neither produced a pooled number of both
    estimators = sorted({str(estimation_mode(r["inputs"]["timing_config"])) for r in results})
    mixed = {
        "phase_ops": len(definitions) > 1,
        "drop_shifted": len(modes) > 1,
        "speculation": len(speculative) > 1,
        "estimation_mode": len(estimators) > 1,
    }
    if not args.allow_diagnostic and any(mixed.values()):
        raise ValueError(
            "Merge inputs define the forward-pass phases (--mtp-phase-ops) or drop shifted steps "
            "(--drop-shifted) differently, mix plain and speculative cells (their phases are measured "
            f"differently) or mix estimation modes ({estimators}); pooling needs --allow-diagnostic"
        )
    settings = {(tuple(r["seeds"]), r["window"]) for r in results}
    if len(settings) != 1:
        raise ValueError(f"Merge inputs scored different seeds or windows: {sorted(settings)}")
    (seeds, window) = settings.pop()
    if (seeds != (HELD_OUT_SEED,) or window != "profiling") and not args.allow_diagnostic:
        raise ValueError(f"Merge inputs are not held-out profiling results (seeds {list(seeds)}, {window})")
    gates = parse_gates(args.gate)

    def pooled_level(key, judged):
        pooled = {}
        for phase in PHASES:
            selected = [r[key][phase] for r in results if phase in r.get(key, {})]
            if selected or (judged and phase in gates):  # a gated phase without steps is pending, not absent
                pooled[phase] = pool(selected)
                gate = gates.get(phase) if judged else None
                pooled[phase]["verdict"] = verdict(pooled[phase], gate, args.min_steps)
                pooled[phase].update(gate_fields(pooled[phase], gate))
                pooled[phase]["cells"] = [r["label"] for r in results if phase in r.get(key, {})]
        return pooled

    out = {
        "schema": SCHEMA,
        "label": args.label,
        "seeds": list(seeds),
        "window": window,
        "pooled_from": labels,
        # what a diagnostic pool accepted, so a verdict over mixed definitions is never mistaken for a plain one
        "pooling": {
            "diagnostic_allowed": bool(args.allow_diagnostic),
            "mixed": mixed,
            "estimation_modes": estimators,
            "held_out": seeds == (HELD_OUT_SEED,) and window == "profiling",
        },
        "phases": pooled_level("phases", True),
        "iterations": pooled_level("iterations", False),
    }
    Path(args.out).write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    return out


def _fmt(item):
    if item["mape"] is None:
        return "n/a"
    se = "" if item["se"] is None else f" ± {item['se']:.2f}"
    return f"{item['mape']:.2f}{se} % (n={item['scored']}/{item['eligible']})"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("score", help="score one capture directory against one timing configuration")
    one.add_argument("--shards", required=True, type=Path, help="directory holding step-capture/seed*/c*/*.jsonl.gz")
    one.add_argument("--timing-config", required=True, type=Path)
    one.add_argument("--cell", required=True, help="label of this deployment cell, for example h200-tp2-ep2-c8")
    one.add_argument("--seeds", type=int, nargs="+", default=[HELD_OUT_SEED], help="seeds to score (default: held out)")
    one.add_argument("--window", choices=("profiling", "warmup"), default="profiling")
    one.add_argument("--drop-shifted", choices=("auto", "on", "off"), default="auto")
    one.add_argument(
        "--gate",
        action="append",
        help="nominal gate, phase=percent (pass line is gate + 1 point), for example decode=5",
    )
    one.add_argument(
        "--mtp-phase-ops",
        action="append",
        help="<prefill|decode>:<phase>=regex of the operation names priced as that part of a round, for example "
        "decode:draft=draft_.*_decode_ (repeatable)",
    )
    one.add_argument(
        "--exclude-intervals",
        type=Path,
        help="JSON list of {start, end, reason} (unix s): records received inside are dropped, with the reason counted",
    )
    one.add_argument("--min-steps", type=positive_int, default=30, help="scored steps needed for a pass or fail")
    one.add_argument("--out", required=True, type=Path)
    one.add_argument("--pairs-out", type=Path, help="gzip JSONL with every step row")
    pooled = sub.add_parser("merge", help="pool per-cell results into one label")
    pooled.add_argument("--result", action="append", required=True, type=Path)
    pooled.add_argument("--label", required=True)
    pooled.add_argument("--gate", action="append")
    pooled.add_argument("--min-steps", type=positive_int, default=30)
    pooled.add_argument("--allow-diagnostic", action="store_true", help="pool calibration-seed or warm-up results")
    pooled.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    result = score(args) if args.command == "score" else merge(args)
    for level in ("phases", "iterations"):
        for phase, item in result[level].items():
            bias = item["signed_bias"] or 0
            name = phase if level == "phases" else f"iteration {phase}"
            print(f"{result['label']:28} {name:18} MAPE {_fmt(item):34} bias {bias:+.2f} %  {item['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
