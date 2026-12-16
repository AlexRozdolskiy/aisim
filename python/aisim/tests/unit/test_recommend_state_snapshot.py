# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recommendation roles timed by a calibrated forward-pass model state snapshot.

A role whose timing names only ``estimator_config.state_snapshot`` is pinned to
the snapshot's saved engine identity; replicas and scheduler knobs are still
searched, and Core's restoration rejects any other candidate.
"""

from __future__ import annotations

import json
import shutil
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from aisim.compiler import prediction_to_replay_spec
from aisim.config import CorePredictionConfig, CoreRecommendationConfig
from aisim.recommend import recommendation_from_payload, recommendation_to_sweeper, run_recommendation
from aisim.runner import EngineReplayRunnerFactory
from aisim.sweeper.config import SearchSpace
from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolutionError, ForwardPassEstimatorResolver
from aisim.sweeper.state_snapshot import SnapshotRole, _validate_fitted, saved_snapshot_config
from aisim_core.data.default_systems import default_systems_path
from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel
from aisim_core.sdk.perf_database import resolve_query_version
from tests.private_configs import require_model_config

pytestmark = pytest.mark.unit

_MODEL = "Qwen/Qwen3-0.6B"
_SYSTEM = "h200_sxm"
_BLOCK = 16
_SLOWER = 1.5


@pytest.fixture(scope="module", autouse=True)
def _isolate_sdk_roots_during_snapshot_setup():
    # Module-scoped snapshot fixtures run before function-scoped fixtures.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
        yield


@pytest.fixture(autouse=True)
def _isolate_sdk_roots(monkeypatch):
    # Environment-root tests must not inherit another xdist test's SDK override.
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)


def _rank(prefill: int, decode: int, kv: int) -> dict:
    return {
        "version": 1,
        "wall_time": 0.0,
        "scheduled_requests": {
            "num_prefill_requests": int(prefill > 0),
            "sum_prefill_tokens": prefill,
            "num_decode_requests": decode,
            "sum_decode_kv_tokens": kv if decode else 0,
        },
    }


def _native(worker: str, **overrides) -> RustForwardPassPerfModel:
    fields = {
        "model": _MODEL,
        "system": _SYSTEM,
        "backend": "vllm",
        "worker_type": worker,
        "estimation_mode": "op_level",
        "kv_block_size": _BLOCK,
        "estimator_config": {"correction": {"mode": "fixed", "min_observations": 3}},
        **overrides,
    }
    return RustForwardPassPerfModel.best_available(ForwardPassPerfModelConfig(**fields))


def _calibrate(model: RustForwardPassPerfModel, worker: str) -> RustForwardPassPerfModel:
    """Observe every iteration `_SLOWER` times slower than the native estimate."""
    iterations = []
    for index in range(60):
        prefill = worker != "decode" and (worker == "prefill" or index % 2 == 1)
        rank = _rank(256 * (1 + index % 8), 0, 0) if prefill else _rank(0, 1 + index % 32, 2048 * (1 + index % 16))
        rank["wall_time"] = model.estimate_forward_pass_time_ms([rank]) * _SLOWER / 1000.0
        iterations.append([rank])
    model.tune_with_fpms(iterations)
    return model


def _moved(model: RustForwardPassPerfModel, root: Path, name: str, *, include_perf_db: bool) -> Path:
    """Save as the planner would, then expose only a copy at another mount."""
    saved = root / "planner" / name
    model.save_state_snapshot(saved, include_perf_db=include_perf_db)
    moved = root / "mount" / name
    shutil.copytree(saved, moved)
    shutil.rmtree(saved)
    return moved


@pytest.fixture(scope="module")
def snapshots(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("snapshots")
    regression = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model="dynamo-planner:test",
            system="unprofiled",
            backend="vllm",
            worker_type="aggregated",
            estimation_mode="fpm_regression",
        )
    )
    return {
        "packed": _moved(_calibrate(_native("aggregated"), "aggregated"), root, "packed", include_perf_db=True),
        "referenced": _moved(
            _calibrate(_native("aggregated"), "aggregated"), root, "referenced", include_perf_db=False
        ),
        "decode": _moved(_calibrate(_native("decode"), "decode"), root, "decode", include_perf_db=True),
        "uncalibrated": _moved(_native("aggregated"), root, "uncalibrated", include_perf_db=False),
        "regression": _moved(regression, root, "regression", include_perf_db=False),
        # Equivalent spellings of fields the sweeper never searches.
        "spelled": _moved(
            _calibrate(
                _native("aggregated", dcp=1, cp_size=1, moe_tp_size=1, moe_ep_size=1, moe_backend="default"),
                "aggregated",
            ),
            root,
            "spelled",
            include_perf_db=False,
        ),
        "strict": _moved(
            _calibrate(_native("aggregated", strict_provenance=True), "aggregated"),
            root,
            "strict",
            include_perf_db=True,
        ),
        "trtllm": _moved(
            _calibrate(_native("aggregated", backend="trtllm", kv_block_size=32), "aggregated"),
            root,
            "trtllm",
            include_perf_db=False,
        ),
        "no-block-size": _moved(
            _calibrate(_native("aggregated", kv_block_size=None), "aggregated"),
            root,
            "no-block-size",
            include_perf_db=False,
        ),
        "pipeline": _moved(
            _calibrate(_native("aggregated", pp=2), "aggregated"), root, "pipeline", include_perf_db=False
        ),
    }


def _request(snapshot: Path | None, *, mode: str = "aggregated", role: str = "aggregated") -> dict:
    workers = {name: {} for name in (("aggregated",) if mode == "aggregated" else ("prefill", "decode"))}
    if snapshot is not None:
        workers[role]["timing"] = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
    return {
        "engine": {"mode": mode, "model": _MODEL, "hardware": _SYSTEM, "context_length": 256, "workers": workers},
        "traffic": {
            "source": {"type": "synthetic", "input_tokens": 128, "output_tokens": 16},
            "load": {"type": "concurrency", "concurrency": 4},
            "stop": {"requests": 8},
        },
        "optimization": {"target": "throughput", "constraints": {"max_candidate_gpus": 2}},
        "optimizer": {"algorithm": "random", "max_trials": 1, "parallelism": 1},
    }


def _space(raw: dict) -> SearchSpace:
    return recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw)).search_space


@pytest.mark.parametrize("name", ["packed", "referenced"])
def test_a_snapshot_reference_alone_pins_the_role_to_the_saved_engine(snapshots, name):
    space = _space(_request(snapshots[name]))

    assert space.backend == ["vllm"]
    assert (
        space.backend_version
        == RustForwardPassPerfModel.inspect_state_snapshot(snapshots[name])["identity"]["backend_version"]
    )
    assert space.agg_block_size == _BLOCK
    # Replicas stay free; the role's shape is the saved one.
    assert space.parallel_independent_by_mode["agg"] == {
        "replicas": None,
        "tp": [1],
        "pp": [1],
        "attention_dp": [1],
        "moe_tp": [1],
        "moe_ep": [1],
    }
    assert space.role_estimator_controls["agg"] == {
        "estimation_mode": "op_level",
        "fallback_policy": "deny",
        "estimator_config": {"state_snapshot": {"path": str(snapshots[name])}},
    }
    # The role keeps the request's own roots (none here). A packed snapshot serves its performance data and
    # its capacity hardware itself; it is not turned into a systems root that would override them.
    packed_root = str(snapshots[name] / "perf_db" / "systems")
    assert space.systems_paths_for("agg") is None
    assert space.state_snapshot_role("agg").packed_root == (packed_root if name == "packed" else None)
    # Derived values are ordinary settings: saving and reloading is a fixed point.
    saved = space.model_dump(mode="json")
    reloaded = SearchSpace.model_validate(deepcopy(saved))
    assert reloaded.model_dump(mode="json") == saved
    assert reloaded.systems_paths_for("agg") == space.systems_paths_for("agg")


def test_a_snapshot_pins_only_its_own_role(snapshots):
    space = _space(_request(snapshots["decode"], mode="disaggregated", role="decode"))

    assert space.decode_block_size == _BLOCK
    assert space.prefill_block_size is None
    assert space.parallel_independent_by_mode["disagg"] == {
        "decode_replicas": None,
        "decode_tp": [1],
        "decode_pp": [1],
        "decode_attention_dp": [1],
        "decode_moe_tp": [1],
        "decode_moe_ep": [1],
    }
    assert space.role_estimator_controls.get("prefill", {}) == {}
    assert space.state_snapshot_role("decode").packed_root == str(snapshots["decode"] / "perf_db" / "systems")
    assert space.state_snapshot_role("prefill") is None
    assert space.systems_paths_for("decode") is None
    assert space.systems_paths_for("prefill") is None


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            lambda raw, w: w.update(parallelism={"preset": False, "tensor": 2}),
            r"agg tp choices=\[2\] conflicts with .*saved with 1",
        ),
        (lambda raw, w: w.update(kv_cache={"block_size": 64}), r"agg block_size=64 conflicts .*saved with 16"),
        (lambda raw, w: raw["engine"].update(backend="sglang"), r"engine.backend=\['sglang'\] conflicts"),
        (lambda raw, w: raw["engine"].update(backend_version="0.10.0"), r"engine.backend_version='0.10.0' conflicts"),
        (lambda raw, w: raw["engine"].update(gemm_quant_mode="fp8"), r"engine.gemm_quant_mode='fp8' conflicts"),
        (lambda raw, w: raw["engine"].update(nextn=1, nextn_accepted=0.5), r"engine.nextn=1 conflicts"),
        (lambda raw, w: raw["engine"].update(hardware="b200_sxm"), r"hardware='b200_sxm' conflicts"),
        (
            lambda raw, w: w["timing"].update(estimation_mode="fpm_interpolation"),
            r"estimation_mode='fpm_interpolation' conflicts",
        ),
        (lambda raw, w: w["timing"].update(database_mode="HYBRID"), r"database_mode conflicts .*pins it"),
        (lambda raw, w: w["timing"].update(systems_paths=["default"]), r"carries its own performance data"),
        (
            lambda raw, w: w["timing"]["estimator_config"].update(correction={"enabled": False}),
            r"estimator_config may only name state_snapshot",
        ),
        (
            lambda raw, w: w["timing"]["estimator_config"]["state_snapshot"].update(sha256="0" * 64),
            r"sha256 does not match the snapshot manifest",
        ),
        (
            lambda raw, w: raw["engine"].update(estimator_config=w.pop("timing")["estimator_config"]),
            r"applies to one worker role",
        ),
    ],
)
def test_explicit_settings_that_conflict_with_the_snapshot_fail_validation(snapshots, edit, message):
    raw = _request(snapshots["packed"])
    edit(raw, raw["engine"]["workers"]["aggregated"])

    with pytest.raises((ValidationError, ValueError), match=message):
        _space(raw)


def test_settings_that_agree_with_the_snapshot_are_accepted(snapshots):
    raw = _request(snapshots["packed"])
    worker = raw["engine"]["workers"]["aggregated"]
    worker["parallelism"] = {"preset": False, "tensor": {"choices": [1, 2]}, "replicas": {"choices": [1, 2]}}
    worker["kv_cache"] = {"block_size": {"choices": [16, 64]}}
    worker["timing"].update(estimation_mode="op_level", fallback_policy="deny")
    raw["engine"]["backend"] = {"choices": ["vllm", "sglang"]}

    space = _space(raw)

    assert space.backend == ["vllm"]
    assert space.agg_block_size == _BLOCK
    assert space.parallel_independent_by_mode["agg"]["tp"] == [1]
    assert space.parallel_independent_by_mode["agg"]["replicas"] == [1, 2]


@pytest.mark.parametrize(
    ("name", "role", "message"),
    [
        ("regression", "aggregated", r"records no kv_block_size"),
        ("uncalibrated", "aggregated", r"no enabled, ready correction store"),
        ("no-block-size", "aggregated", r"records no kv_block_size"),
        ("pipeline", "aggregated", r"records pp=2; engine replay has no pipeline-stage model"),
        ("decode", "aggregated", r"calibrated for a decode worker, not aggregated"),
    ],
)
def test_snapshots_replay_cannot_use_are_rejected(snapshots, name, role, message):
    with pytest.raises((ValidationError, ValueError), match=message):
        _space(_request(snapshots[name], role=role))


def test_a_conflicting_candidate_is_rejected_by_restoration(snapshots):
    space = _space(_request(snapshots["packed"]))
    candidate = {
        "deployment_mode": "agg",
        "backend": "vllm",
        "hardware_sku": _SYSTEM,
        "tp": 2,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp": 1,
        "moe_ep": 1,
        "agg_block_size": _BLOCK,
        "agg_timing_model": None,
    }
    resolver = ForwardPassEstimatorResolver(space)
    resolved = resolver.resolve_candidate({**candidate, "tp": 1})
    assert resolved["agg"].config["estimator_config"]["state_snapshot"]["path"] == str(snapshots["packed"])

    with pytest.raises(ForwardPassEstimatorResolutionError, match=r"pinned identity at tp"):
        resolver.resolve_candidate(candidate)


def _throughput_run(raw: dict):
    worker = raw["engine"]["workers"]["aggregated"]
    worker["parallelism"] = {"preset": False, "replicas": 1}
    worker.setdefault("kv_cache", {})
    return run_recommendation(
        CoreRecommendationConfig.model_validate(raw),
        stack="engine",
        runner_factory=EngineReplayRunnerFactory(),
        show_progress=False,
    )


@pytest.mark.parametrize("name", ["packed", "referenced"])
def test_recommendation_replays_the_calibrated_model_and_exports_a_replayable_prediction(snapshots, name):
    calibrated = _throughput_run(_request(snapshots[name]))
    default = _request(None)
    default["engine"]["workers"]["aggregated"]["kv_cache"] = {"block_size": _BLOCK}
    default["engine"]["backend"] = "vllm"
    uncalibrated = _throughput_run(default)

    assert calibrated.counts.feasible == 1, [record.reason for record in calibrated.candidates]
    [candidate] = calibrated.selected_candidates
    [baseline] = uncalibrated.selected_candidates
    estimator = candidate.config["forward_pass_estimators"]["agg"]["config"]
    assert estimator["estimator_config"]["state_snapshot"]["path"] == str(snapshots[name])
    # Every observation was slower than the native estimate, so the calibrated
    # role serves the same traffic more slowly than the default estimator.
    assert candidate.metrics["mean_ttft_ms"] > baseline.metrics["mean_ttft_ms"] * 1.2
    # The exported prediction replays the same calibrated model.
    assert _replay(candidate.prediction_config).metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


def test_equivalent_saved_spellings_resolve_and_the_default_backend_follows_the_snapshot(snapshots):
    space = _space(_request(snapshots["spelled"]))
    candidate = {
        "deployment_mode": "agg",
        "backend": "vllm",
        "hardware_sku": _SYSTEM,
        "tp": 1,
        "pp": 1,
        "attention_dp": 1,
        "moe_tp": 1,
        "moe_ep": 1,
        "agg_block_size": _BLOCK,
        "agg_timing_model": None,
    }
    resolved = ForwardPassEstimatorResolver(space).resolve_candidate(candidate)["agg"].config
    assert (resolved["dcp"], resolved["cp_size"], resolved["moe_tp_size"], resolved["moe_backend"]) == (
        1,
        1,
        1,
        "default",
    )
    # Recommend's default backend domain does not override a snapshot's backend.
    trtllm = _space(_request(snapshots["trtllm"]))
    assert (trtllm.backend, trtllm.agg_block_size) == (["trtllm"], 32)


def test_disaggregated_presets_keep_the_saved_shape_and_sdk_modes_may_be_tuples(snapshots):
    def shape(tensor: int) -> dict:
        return {"replicas": 1, "tensor": tensor, "pipeline": 1, "attention_data": 1, "moe_tensor": 1, "moe_expert": 1}

    raw = _request(snapshots["decode"], mode="disaggregated", role="decode")
    raw["engine"]["workers"]["decode"]["parallelism"] = {"preset": [shape(2), shape(1)]}
    space = _space(raw)
    assert [entry["tp"] for entry in space.parallel_custom_configs_by_mode["disagg"]["decode"]] == [1]
    raw["engine"]["workers"]["prefill"]["parallelism"] = {"preset": [shape(1), shape(2)]}
    space = _space(raw)
    assert {(entry["prefill"]["tp"], entry["decode"]["tp"]) for entry in space.parallel_configs_by_mode["disagg"]} == {
        (1, 1),
        (2, 1),
    }
    raw["engine"]["workers"]["decode"]["parallelism"] = {"preset": [shape(2)]}
    with pytest.raises((ValidationError, ValueError), match="every disagg parallel preset"):
        _space(raw)

    sdk = SearchSpace(
        model_name=_MODEL,
        hardware_sku=_SYSTEM,
        deployment_mode=("agg",),
        role_estimator_controls={"agg": {"estimator_config": {"state_snapshot": {"path": str(snapshots["packed"])}}}},
    )
    assert (sdk.agg_block_size, sdk.parallel_independent_by_mode["agg"]["tp"]) == (_BLOCK, [1])


def _replay(prediction_config: dict):
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction_config))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        return runner.run(spec)
    finally:
        runner.close()


def test_exported_predictions_restore_pinned_controls_and_a_moved_packed_snapshot(snapshots, tmp_path):
    shutil.copytree(snapshots["strict"], tmp_path / "strict")
    result = _throughput_run(_request(tmp_path / "strict"))
    [candidate] = result.selected_candidates
    assert candidate.config["forward_pass_estimators"]["agg"]["config"]["strict_provenance"] is True
    # Prediction YAML has no per-role strict_provenance; predict takes it from the snapshot.
    assert "strict_provenance" not in candidate.prediction_config["engine"]
    assert _replay(candidate.prediction_config).metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]
    # The packed snapshot moves; only its path in the prediction changes.
    shutil.move(tmp_path / "strict", tmp_path / "moved")
    moved = deepcopy(candidate.prediction_config)
    moved["engine"]["workers"]["aggregated"]["timing"]["estimator_config"]["state_snapshot"]["path"] = str(
        tmp_path / "moved"
    )
    assert _replay(moved).metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


def test_exported_predictions_keep_the_snapshots_saved_spellings(snapshots):
    result = _throughput_run(_request(snapshots["spelled"]))
    [candidate] = result.selected_candidates
    assert _replay(candidate.prediction_config).metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


def _disaggregated_candidate(snapshot: Path | None):
    raw = _request(snapshot, mode="disaggregated", role="decode")
    raw["engine"]["backend"] = "vllm"
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"] = {"preset": False, "replicas": 1}
        worker["kv_cache"] = {"block_size": _BLOCK}
    result = run_recommendation(
        CoreRecommendationConfig.model_validate(raw),
        stack="engine",
        runner_factory=EngineReplayRunnerFactory(),
        show_progress=False,
    )
    [candidate] = result.selected_candidates
    return candidate


def test_exported_disaggregated_predictions_follow_a_moved_packed_snapshot(snapshots, tmp_path):
    shutil.copytree(snapshots["decode"], tmp_path / "decode")
    candidate = _disaggregated_candidate(tmp_path / "decode")
    baseline = _disaggregated_candidate(None)
    # Every decode observation was slower than the native estimate.
    assert candidate.metrics["mean_tpot_ms"] > baseline.metrics["mean_tpot_ms"] * 1.2
    timing = candidate.prediction_config["engine"]["workers"]["decode"]["timing"]
    # The packed root belongs to the snapshot, so the prediction names only the snapshot.
    assert "systems_paths" not in timing
    shutil.move(tmp_path / "decode", tmp_path / "moved")
    moved = deepcopy(candidate.prediction_config)
    moved["engine"]["workers"]["decode"]["timing"]["estimator_config"]["state_snapshot"]["path"] = str(
        tmp_path / "moved"
    )
    replayed = _replay(moved).metrics
    assert (replayed["mean_ttft_ms"], replayed["mean_tpot_ms"]) == (
        candidate.metrics["mean_ttft_ms"],
        candidate.metrics["mean_tpot_ms"],
    )


def test_predictions_take_decoder_replay_from_the_snapshot_unless_the_engine_sets_it(snapshots, monkeypatch):
    from aisim.sweeper import state_snapshot

    [candidate] = _throughput_run(_request(snapshots["referenced"])).selected_candidates
    exported = candidate.prediction_config
    assert "decoder_replay" not in exported["engine"]
    saved = state_snapshot.saved_snapshot_config
    # Only a DeepSeek-V4.1 SGLang model can save decoder replay; pretend this one did.
    monkeypatch.setattr(
        state_snapshot, "saved_snapshot_config", lambda config: {**saved(config), "decoder_replay": True}
    )

    def compiled(**engine) -> bool:
        raw = _request(snapshots["referenced"])
        del raw["optimization"], raw["optimizer"]
        raw["engine"].update(backend="vllm", **engine)
        raw["engine"]["workers"]["aggregated"]["kv_cache"] = {"block_size": _BLOCK}
        spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(raw))
        return spec.backend_deployment.agg_engine_args["timing_model"]["config"]["decoder_replay"]

    assert compiled() is True
    # An explicit value is kept, so restoration rejects a conflicting one.
    assert compiled(decoder_replay=False) is False
    # A recommendation's exported prediction leaves the value to the snapshot.
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(exported))
    assert spec.backend_deployment.agg_engine_args["timing_model"]["config"]["decoder_replay"] is True


def test_capacity_lowering_checks_a_snapshot_configuration_without_restoring_it(snapshots):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    def lower(config: dict) -> dict:
        return materialize_aic_num_gpu_blocks(
            {"timing_model": {"type": "external", "provider": "aic", "config": config}, "gpu_memory_utilization": 0.9}
        )

    config = _snapshot_config(snapshots["referenced"])
    lowered = lower(config)
    assert lowered["num_gpu_blocks"] > 0
    assert lowered["timing_model"]["config"] == {
        **RustForwardPassPerfModel.normalize_config(config),
        "gpu_memory_utilization": 0.9,
    }
    with pytest.raises(ValueError, match="pinned identity at tp"):
        lower({**config, "tp": 2})
    with pytest.raises(ValueError, match="is not a directory; a snapshot saved without include_perf_db"):
        lower({**config, "systems_paths": ["/nonexistent/systems"]})
    malformed = deepcopy(config)
    del malformed["estimator_config"]["state_snapshot"]["path"]
    with pytest.raises(ValueError, match="state_snapshot"):
        lower(malformed)


# ---------------------------------------------------------------------------
# Regression and learned snapshots, as a Dynamo planner saves them
# ---------------------------------------------------------------------------

_LIMITS = {
    "num_gpus": 1,
    "max_num_batched_tokens": 8192,
    "max_num_seqs": 256,
    "max_kv_tokens": 16384,
    "context_length": "unknown",
}
_PLANNER_SLOWER = 2.0


def _scheduled(prefills: int, prefill_tokens: int, decodes: int, kv: int) -> dict:
    return {
        "version": 1,
        "wall_time": 0.0,
        "scheduled_requests": {
            "num_prefill_requests": prefills,
            "sum_prefill_tokens": prefill_tokens,
            "num_decode_requests": decodes,
            "sum_decode_kv_tokens": kv,
        },
    }


def _planner(
    worker: str, kinds=("prefill", "decode", "mixed"), *, cross_rank: bool = False, **overrides
) -> RustForwardPassPerfModel:
    """A planner's regression for an unknown deployment: hardware, version and
    shape unknown, its limits recorded. It observes every forward pass
    `_PLANNER_SLOWER` times slower than the op-level estimate; `cross_rank`
    adds two-rank passes on which one rank prefills while the other decodes."""
    fields = {
        "model": _MODEL,
        "system": "unknown",
        "backend": "vllm",
        "backend_version": "unknown",
        "worker_type": worker,
        "tp": "unknown",
        "pp": "unknown",
        "attention_dp": "unknown",
        "kv_block_size": _BLOCK,
        "estimation_mode": "fpm_regression",
        "deployment_limits": _LIMITS,
        **overrides,
    }
    model = RustForwardPassPerfModel.best_available(ForwardPassPerfModelConfig(**fields))
    # The reference only shapes the synthetic observations. This tiny model's
    # decode estimate is flat in batch and KV tokens to within table noise, and
    # on the vLLM 0.32.0 tables the non-negative fit collapses to zero slopes
    # (store never ready), so keep the collection the fixture was tuned on.
    reference = _native(worker, estimator_config={}, backend_version="0.30.0")
    iterations = []
    for index in range(48):
        prefills, decodes = 1 + index % 4, 1 + index % 8
        shapes = {
            "prefill": (prefills, 128 * prefills * (1 + index % 3), 0, 0),
            "decode": (0, 0, decodes, decodes * (128 + 37 * (index % 11))),
            "mixed": (1, 32 * (1 + index % 6), decodes, decodes * (128 + 41 * (index % 7))),
        }
        for kind in kinds:
            rank = _scheduled(*shapes[kind])
            rank["wall_time"] = reference.estimate_forward_pass_time_ms([rank]) * _PLANNER_SLOWER / 1000.0
            iterations.append([rank])
        if cross_rank:
            ranks = [{**_scheduled(*shapes[kind]), "dp_rank": rank} for rank, kind in enumerate(("prefill", "decode"))]
            slowest = max(reference.estimate_forward_pass_time_ms([rank]) for rank in ranks)
            ranks[0]["wall_time"] = slowest * _PLANNER_SLOWER / 1000.0
            iterations.append(ranks)
    model.tune_with_fpms(iterations)
    return model


@pytest.fixture(scope="module")
def planner_snapshots(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("planner")

    def save(name: str, model: RustForwardPassPerfModel) -> Path:
        return _moved(model, root, name, include_perf_db=False)

    return {
        "decode": save("decode", _planner("decode", kinds=("decode",))),
        "aggregated": save("aggregated", _planner("aggregated")),
        "unready": save("unready", _planner("aggregated", kinds=("decode",))),
        "nextn": save("nextn", _planner("decode", kinds=("decode",), nextn=1)),
        "sglang-nextn": save("sglang-nextn", _planner("decode", kinds=("decode",), backend="sglang", nextn=1)),
        "nextn-agg": save("nextn-agg", _planner("aggregated", nextn=1)),
        "mtp-agg": save("mtp-agg", _planner("aggregated", speculation={"kind": "mtp", "params": {"depth": 1}})),
        "mtp-float-agg": save(
            "mtp-float-agg", _planner("aggregated", speculation={"kind": "mtp", "params": {"depth": 1.0}})
        ),
        "no-kv": save(
            "no-kv", _planner("decode", kinds=("decode",), deployment_limits={**_LIMITS, "max_kv_tokens": "unknown"})
        ),
        "no-limits": save("no-limits", _planner("decode", kinds=("decode",), deployment_limits=None)),
        "no-sequences": save(
            "no-sequences",
            _planner("decode", kinds=("decode",), deployment_limits={**_LIMITS, "max_num_seqs": "unknown"}),
        ),
        # Pure prefill and pure decode telemetry, as an SGLang worker reports.
        "sglang-pure": save("sglang-pure", _planner("aggregated", kinds=("prefill", "decode"), backend="sglang")),
        "vllm-pure": save("vllm-pure", _planner("aggregated", kinds=("prefill", "decode"))),
        # Two GPUs per replica, with and without passes whose ranks computed different work.
        "two-gpus": save("two-gpus", _planner("aggregated", deployment_limits={**_LIMITS, "num_gpus": 2})),
        "two-gpus-cross": save(
            "two-gpus-cross",
            _planner("aggregated", cross_rank=True, deployment_limits={**_LIMITS, "num_gpus": 2}),
        ),
        "prefill-unknown-kv": save(
            "prefill-unknown-kv", _planner("prefill", kinds=("prefill",), kvcache_quant_mode="unknown")
        ),
        # Engine model controls a request may omit or spell inactive.
        "moe-controls": save(
            "moe-controls",
            _planner("decode", kinds=("decode",), backend="sglang", enable_eplb=True, moe_backend="deepep_moe"),
        ),
        # A regression whose identity is known pins it like a native snapshot.
        "known": save(
            "known",
            _planner(
                "decode",
                kinds=("decode",),
                system=_SYSTEM,
                backend_version="0.19.0",
                tp=1,
                pp=1,
                attention_dp=1,
            ),
        ),
    }


_DECODE_SHAPE = {"preset": False, "replicas": 1, "tensor": 1, "pipeline": 1, "attention_data": 1}


def _planner_request(snapshot: Path | None, *, decode_parallelism=None, mode: str = "disaggregated") -> dict:
    role = "decode" if mode == "disaggregated" else "aggregated"
    raw = _request(snapshot, mode=mode, role=role)
    raw["engine"]["backend"] = "vllm"
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"] = {"preset": False, "replicas": 1}
        worker["kv_cache"] = {"block_size": _BLOCK}
    raw["engine"]["workers"][role]["parallelism"] = deepcopy(decode_parallelism or _DECODE_SHAPE)
    return raw


def _planner_run(raw: dict):
    return run_recommendation(
        CoreRecommendationConfig.model_validate(raw),
        stack="engine",
        runner_factory=EngineReplayRunnerFactory(),
        show_progress=False,
    )


def test_a_planner_regression_snapshot_times_its_role_in_its_explicit_shape(planner_snapshots):
    space = _space(_planner_request(planner_snapshots["decode"]))
    # Unknown hardware and version take the engine's; the shape is the role's.
    assert space.hardware_sku == _SYSTEM
    assert space.backend_version is None
    assert space.parallel_independent_by_mode["disagg"]["decode_tp"] == [1]
    # KV capacity is the recorded one; scheduler limits are capped.
    assert space.decode_num_gpu_blocks == _LIMITS["max_kv_tokens"] // _BLOCK
    assert space.decode_max_num_seqs == [256]
    assert space.decode_max_num_batched_tokens == [8192]
    # Derived values are ordinary settings: saving and reloading is a fixed point.
    saved = space.model_dump(mode="json")
    assert SearchSpace.model_validate(deepcopy(saved)).model_dump(mode="json") == saved

    result = _planner_run(_planner_request(planner_snapshots["decode"]))
    baseline = _planner_run(_planner_request(None))
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    [reference] = baseline.selected_candidates
    estimator = candidate.config["forward_pass_estimators"]["decode"]["config"]
    assert (estimator["estimation_mode"], estimator["system"], estimator["tp"]) == (
        "fpm_regression",
        "unknown",
        "unknown",
    )
    assert estimator["deployment_limits"] == _LIMITS
    # Every observed pass was twice the op-level estimate, so the regression
    # role decodes the same traffic more slowly than the op-level baseline.
    assert candidate.metrics["mean_tpot_ms"] > reference.metrics["mean_tpot_ms"] * 1.5
    decode = candidate.prediction_config["engine"]["workers"]["decode"]
    capacity = decode["kv_cache"]["capacity"]
    assert (capacity["type"], capacity["blocks"]) == ("fixed", _LIMITS["max_kv_tokens"] // _BLOCK)
    # The model reads no performance data, so the prediction names no
    # environment-specific systems root.
    assert "systems_paths" not in decode["timing"]
    replayed = _replay(candidate.prediction_config).metrics
    assert (replayed["mean_ttft_ms"], replayed["mean_tpot_ms"]) == (
        candidate.metrics["mean_ttft_ms"],
        candidate.metrics["mean_tpot_ms"],
    )
    # Latency-only: the regression role leaves the deployment without
    # operation power, as other latency-only timing does.
    assert candidate.metrics["power_w"] is None


def test_fitted_snapshot_export_preserves_explicit_hardware_root(planner_snapshots, tmp_path, monkeypatch):
    system_dir = tmp_path / "systems"
    system_dir.mkdir()
    shutil.copy(Path(default_systems_path()) / f"{_SYSTEM}.yaml", system_dir)
    raw = _planner_request(planner_snapshots["aggregated"], mode="aggregated")
    raw["engine"]["workers"]["aggregated"]["timing"]["systems_paths"] = [str(system_dir)]
    raw["engine"]["backend_version"] = "0.19.0"
    [candidate] = _planner_run(raw).selected_candidates
    timing = candidate.prediction_config["engine"]["workers"]["aggregated"]["timing"]
    assert timing["systems_paths"] == [str(system_dir)]
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "empty"))
    assert _replay(candidate.prediction_config).metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


def test_an_aggregated_planner_regression_prices_prefill_decode_and_mixed_passes(planner_snapshots, tmp_path):
    raw = _planner_request(planner_snapshots["aggregated"], mode="aggregated")
    result = _planner_run(raw)
    baseline = _planner_run(_planner_request(None, mode="aggregated"))
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    [reference] = baseline.selected_candidates
    assert candidate.config["forward_pass_estimators"]["agg"]["config"]["estimation_mode"] == "fpm_regression"
    # The identity does not know its hardware; the candidate ran on the engine's.
    assert candidate.config["forward_pass_estimators"]["agg"]["config"]["system"] == "unknown"
    assert result.candidates[0].provenance.hardware == _SYSTEM
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert candidate.metrics[metric] > reference.metrics[metric] * 1.5, metric
    assert _replay(candidate.prediction_config).metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]
    # No role knows its version, so a version alias resolves on the hardware
    # the role runs on, never to the identity's "unknown".
    aliased = deepcopy(candidate.prediction_config)
    aliased["engine"]["backend_version"] = "current"
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(aliased))
    assert spec.backend_deployment.backend_version == resolve_query_version(_SYSTEM, "vllm", "current")
    assert spec.backend_deployment.agg_engine_args["timing_model"]["config"]["backend_version"] == "unknown"
    assert _replay(aliased).metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]
    # Roles that name no systems root resolve it on the engine's, here the
    # only root that defines the hardware.
    packaged = Path(default_systems_path())
    custom = tmp_path / "systems"
    custom.mkdir()
    for entry in packaged.iterdir():
        (custom / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    (custom / "review_h200.yaml").write_text((packaged / f"{_SYSTEM}.yaml").read_text())
    aliased["engine"].update(hardware="review_h200", systems_paths=[str(custom)])
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(aliased))
    assert spec.backend_deployment.backend_version == resolve_query_version(
        "review_h200", "vllm", "current", systems_paths=[str(custom)]
    )


@pytest.mark.parametrize(
    ("name", "edit", "message"),
    [
        (
            "decode",
            lambda raw, w: w.update(parallelism={"preset": False, "replicas": 1}),
            r"does not know the deployment's tp, pp, attention_dp.*parallelism.tensor.*single values",
        ),
        (
            "decode",
            lambda raw, w: w["parallelism"].update(tensor={"choices": [1, 2]}),
            r"needs one explicit shape.*tp domain is \[1, 2\]",
        ),
        ("decode", lambda raw, w: w["parallelism"].update(tensor=2), r"uses 2 GPUs per replica.*num_gpus=1"),
        (
            "decode",
            lambda raw, w: w["kv_cache"].update(capacity={"type": "fixed", "blocks": 100}),
            r"decode KV capacity blocks=100 conflicts .*saved with 1024",
        ),
        (
            "decode",
            lambda raw, w: w["kv_cache"].update(capacity={"memory_fraction": {"choices": [0.8, 0.9]}}),
            r"KV memory is not searched",
        ),
        (
            "decode",
            lambda raw, w: w.update(scheduler={"max_sequences": {"choices": [512, 1024]}}),
            r"scheduler max_sequences=\[512, 1024\] exceeds .*deployment_limits.max_num_seqs=256",
        ),
        (
            "decode",
            lambda raw, w: w.update(scheduler={"max_batched_tokens": 16384}),
            r"max_batched_tokens=\[16384\] exceeds .*max_num_batched_tokens=8192",
        ),
        ("nextn", lambda raw, w: None, r"saved with nextn=1; set engine.nextn=1 and engine.nextn_accepted"),
        (
            "sglang-nextn",
            lambda raw, w: raw["engine"].update(backend="sglang"),
            r"records nextn=1; only a vLLM fpm_regression model or an fpm_learned model prices MTP rounds",
        ),
        ("no-kv", lambda raw, w: None, r"does not record deployment_limits.max_kv_tokens"),
        ("no-limits", lambda raw, w: None, r"does not record deployment_limits.max_kv_tokens"),
        ("no-sequences", lambda raw, w: None, r"does not record deployment_limits.max_num_seqs"),
        ("known", lambda raw, w: raw["engine"].update(hardware="b200_sxm"), r"hardware='b200_sxm' conflicts"),
        (
            "known",
            lambda raw, w: raw["engine"].update(backend_version="0.10.0"),
            r"engine.backend_version='0.10.0' conflicts .*saved with '0.19.0'",
        ),
        ("known", lambda raw, w: w["parallelism"].update(tensor=2), r"decode tp choices=\[2\] conflicts .*with 1"),
    ],
)
def test_planner_snapshot_rules_fail_validation(planner_snapshots, name, edit, message):
    raw = _planner_request(planner_snapshots[name])
    edit(raw, raw["engine"]["workers"]["decode"])

    with pytest.raises((ValidationError, ValueError), match=message):
        _space(raw)


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
def test_a_learned_snapshot_fitted_with_mtp_is_accepted(backend):
    # A learned artifact trained on MTP rounds prices them; restoration checks its trained depth.
    summary = {
        "kind": "learned_frozen",
        "selected_estimation_mode": "fpm_learned",
        "readiness": {"stores": [{"workload_kind": "pure_decode", "ready": True}]},
        "identity": {
            "backend": backend,
            "nextn": 1,
            "backend_version": "unknown",
            "deployment_limits": {"max_kv_tokens": 8192, "max_num_batched_tokens": 8192, "max_num_seqs": 256},
        },
    }
    snapshot = SnapshotRole(role="decode", path="snapshot", summary=summary, config={})
    _validate_fitted(snapshot)
    summary["selected_estimation_mode"] = "fpm_regression"
    if backend != "vllm":
        with pytest.raises(ValueError, match=r"records nextn=1; only a vLLM fpm_regression model or an fpm_learned"):
            _validate_fitted(snapshot)


def test_planner_snapshots_without_the_role_stores_are_rejected(planner_snapshots):
    raw = _planner_request(planner_snapshots["unready"], mode="aggregated")
    with pytest.raises((ValidationError, ValueError), match=r"without a ready contains_locally_mixed, pure_prefill"):
        _space(raw)
    raw = _planner_request(planner_snapshots["aggregated"], mode="aggregated")
    raw["engine"]["workers"]["aggregated"]["parallelism"]["attention_data"] = 2
    raw["engine"]["workers"]["aggregated"]["parallelism"]["tensor"] = 1
    with pytest.raises((ValidationError, ValueError), match=r"uses 2 GPUs per replica"):
        _space(raw)


def test_known_snapshot_resolves_version_alias_in_role_hardware_policy(tmp_path, planner_snapshots):
    hardware = tmp_path / "hardware-only"
    hardware.mkdir()
    shutil.copy(Path(default_systems_path()) / f"{_SYSTEM}.yaml", hardware)
    (hardware / "query_versions.yaml").write_text("defaults:\n  vllm: {current: 0.19.0, previous: 0.18.0}\n")
    raw = _planner_request(planner_snapshots["known"])
    raw["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [str(hardware)]
    # Unknown-version fitted roles do not impose their hardware's policy on
    # the role that knows its version.
    raw["engine"]["workers"]["prefill"]["timing"] = {
        "estimator_config": {"state_snapshot": {"path": str(planner_snapshots["prefill-unknown-kv"])}}
    }
    raw["engine"]["workers"]["prefill"]["parallelism"] = deepcopy(_DECODE_SHAPE)
    raw["engine"]["backend_version"] = "current"
    assert _space(raw).backend_version == "0.19.0"

    prediction = {"engine": deepcopy(raw["engine"]), "traffic": raw["traffic"]}
    prediction["engine"].update(backend_version="current", estimation_mode="fpm_regression", fallback_policy="deny")
    for worker in prediction["engine"]["workers"].values():
        worker["parallelism"].pop("preset")
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    assert spec.backend_deployment.decode_engine_args["timing_model"]["config"]["backend_version"] == "0.19.0"

    raw["engine"]["backend_version"] = "previous"
    with pytest.raises(ValueError, match="previous.*0.18.0.*decode.*0.19.0"):
        _space(raw)
    prediction["engine"]["backend_version"] = "previous"
    with pytest.raises(ValueError, match="previous.*0.18.0.*decode.*0.19.0"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))


def _policy_root(path: Path, *, current: str, previous: str | None = None) -> Path:
    path.mkdir()
    shutil.copy(PACKAGED_SYSTEMS_DIR / f"{_SYSTEM}.yaml", path)
    slots = {"current": current, **({"previous": previous} if previous else {})}
    (path / "query_versions.yaml").write_text(yaml.safe_dump({"defaults": {"vllm": slots}}))
    return path


def _compile_alias_request(raw: dict, command: str):
    if command == "recommend":
        space = _space(raw)
        if space.afd_roles:
            from aisim.sweeper.sample import unroll_sample
            from aisim.sweeper.sampler import RandomBranchSampler
            from aisim.sweeper.search_space import enumerate_branches

            smart = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
            branch = enumerate_branches(smart, max_seq_len=256)[0]
            suggestion = RandomBranchSampler(branch, seed=7).suggest(1)[0]
            sample = unroll_sample(
                search_space=space, selection=suggestion.selection, parallel_config=suggestion.parallel_config
            )
            resolver = ForwardPassEstimatorResolver(space)
            resolved = resolver.resolve_candidate(sample)
            resolver.resolve_afd_version(sample, resolved)
            return space
        # Companion alias checks need the concrete estimator's topology and
        # root selection, which the search-space preflight does not know.
        roles = ("agg",) if raw["engine"]["mode"] == "aggregated" else ("prefill", "decode")
        sample = {
            "deployment_mode": "agg" if roles == ("agg",) else "disagg",
            "backend": space.backend[0],
            "hardware_sku": space.hardware_sku,
            "afd_roles": space.afd_roles,
        }
        for role in roles:
            public = "aggregated" if role == "agg" else role
            worker = raw["engine"]["workers"][public]
            prefix = "" if role == "agg" else f"{role}_"
            parallel = worker.get("parallelism", {})
            for name, setting in (
                ("tp", "tensor"),
                ("pp", "pipeline"),
                ("attention_dp", "attention_data"),
                ("moe_tp", "moe_tensor"),
                ("moe_ep", "moe_expert"),
            ):
                sample[f"{prefix}{name}"] = parallel.get(setting, 1)
            sample[f"{role}_hardware_sku"] = space.hardware_sku_for(role)
            sample[f"{role}_block_size"] = getattr(space, f"{role}_block_size")
            sample[f"{role}_timing_model"] = getattr(space, f"{role}_timing_model")
        ForwardPassEstimatorResolver(space).resolve_candidate(sample)
        return space
    return prediction_to_replay_spec(_alias_prediction(raw)).backend_deployment


def _alias_prediction(raw: dict) -> CorePredictionConfig:
    prediction = {"engine": deepcopy(raw["engine"]), "traffic": raw["traffic"]}
    for worker in prediction["engine"]["workers"].values():
        worker.get("parallelism", {}).pop("preset", None)
        timing = worker.get("timing", {})
        saved = saved_snapshot_config(timing.get("estimator_config"))
        if saved:
            # Predict repeats the pinned controls, as an exported
            # recommendation does, while preserving the requested policy roots.
            worker.setdefault("kv_cache", {}).setdefault("block_size", saved["kv_block_size"])
            for name in ("estimation_mode", "fallback_policy", "estimator_config", "database_mode", "transfer_policy"):
                timing[name] = deepcopy(saved[name])
    return CorePredictionConfig.model_validate(prediction)


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("root_source", ["engine", "environment"])
def test_packed_snapshot_alias_uses_the_configured_fleet_policy(tmp_path, monkeypatch, command, root_source):
    model = _synthetic_alias_model(tmp_path)
    config_path = Path(model) / "config.json"
    config = json.loads(config_path.read_text())
    config.update(architectures=["LlamaForCausalLM"], model_type="llama")
    config_path.write_text(json.dumps(config))
    perf = _native("aggregated", model=model, deployment_limits={})
    packed = tmp_path / "packed"
    try:
        _calibrate(perf, "aggregated")
        perf.save_state_snapshot(packed, include_perf_db=True)
        saved = perf.diagnostics()["provenance"]["config"]["backend_version"]
    finally:
        perf.close()
    major, minor, _ = saved.split(".")
    newer = f"{major}.{int(minor) + 1}.0"
    fleet = _policy_root(tmp_path / "fleet", current=saved)
    # Synthetic presence evidence for the slot scanner, not measured timings:
    # a development drop exists on B200 alone, outside the H200 packed root.
    (fleet / "b200_sxm.yaml").write_text("data_dir: data/b200_sxm\n")
    drop = fleet / "data" / "b200_sxm" / "gemm" / "vllm" / newer
    drop.mkdir(parents=True)
    (drop / "gemm_perf.parquet").touch()
    raw = _request(packed)
    raw["engine"].update(model=model, backend="vllm", backend_version="next")
    if root_source == "engine":
        raw["engine"]["systems_paths"] = [str(fleet)]
    else:
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(fleet))
    with pytest.raises(ValueError, match=rf"next.*{newer}.*snapshot records.*{saved}"):
        _compile_alias_request(raw, command)
    # A packed snapshot still restores its own timings under an explicit
    # saved version, even though the policy root has no H200 measurements.
    for version in (saved, "current"):
        raw["engine"]["backend_version"] = version
        assert _compile_alias_request(raw, command).backend_version == saved


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("ordinary_role", ["prefill", "decode"])
def test_snapshot_alias_checks_the_ordinary_roles_policy(tmp_path, command, ordinary_role):
    saved = "0.30.0"
    current = resolve_query_version(_SYSTEM, "vllm", "current")
    snapshot_role = "decode" if ordinary_role == "prefill" else "prefill"
    snapshot = tmp_path / f"known-{snapshot_role}"
    _planner(
        snapshot_role, kinds=(snapshot_role,), system=_SYSTEM, backend_version=saved, tp=1, pp=1, attention_dp=1
    ).save_state_snapshot(snapshot)
    snapshot_policy = _policy_root(tmp_path / "snapshot-policy", current=saved)
    ordinary_policy = _policy_root(tmp_path / "ordinary-policy", current=current, previous=saved)
    # Use real operation tables for the ordinary role, with its own policy.
    (ordinary_policy / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    raw = _planner_request(None)
    raw["engine"]["workers"][snapshot_role]["timing"] = {
        "systems_paths": [str(snapshot_policy)],
        "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
    }
    raw["engine"]["workers"][ordinary_role]["timing"] = {"systems_paths": [str(ordinary_policy)]}
    raw["engine"]["backend_version"] = "current"
    with pytest.raises(ValueError, match=rf"((different|inconsistent) backend versions|{ordinary_role} role.*{saved})"):
        _compile_alias_request(raw, command)
    # A policy that agrees with the saved identity accepts the original alias.
    # Keep a distinct path: policy documents and fleet discovery are cached.
    matching = _policy_root(tmp_path / "matching-policy", current=saved)
    (matching / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    raw["engine"]["workers"][ordinary_role]["timing"]["systems_paths"] = [str(matching)]
    assert _compile_alias_request(raw, command).backend_version == saved


def test_recommend_companion_checks_the_root_its_estimator_actually_selects(tmp_path):
    saved, current = "0.30.0", "0.32.0"
    snapshot = tmp_path / "prefill"
    _planner(
        "prefill", kinds=("prefill",), system=_SYSTEM, backend_version=saved, tp=1, pp=1, attention_dp=1
    ).save_state_snapshot(snapshot)
    policy = _policy_root(tmp_path / "snapshot-policy", current=saved)
    incomplete = _policy_root(tmp_path / "incomplete", current=saved)
    # A real GEMM family makes the first root visible to the Python slot
    # scanner, but it cannot construct this model without attention tables.
    gemm = incomplete / "data" / _SYSTEM / "gemm" / "vllm" / saved
    gemm.parent.mkdir(parents=True)
    gemm.symlink_to(Path(default_systems_path()) / "data" / _SYSTEM / "gemm" / "vllm" / saved, target_is_directory=True)
    complete = _policy_root(tmp_path / "complete", current=current, previous=saved)
    (complete / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    roots = [str(incomplete), str(complete)]
    model = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=_MODEL,
            system=_SYSTEM,
            backend="vllm",
            backend_version="current",
            worker_type="decode",
            systems_paths=tuple(roots),
            kv_block_size=_BLOCK,
        )
    )
    try:
        provenance = model.diagnostics()["provenance"]
        assert provenance["config"]["backend_version"] == current
        assert provenance["selected_systems_root"] == str(complete)
    finally:
        model.close()
    raw = _planner_request(None)
    raw["engine"].update(backend_version="current")
    raw["engine"]["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
    )
    raw["engine"]["workers"]["decode"]["timing"] = {"systems_paths": roots}
    with pytest.raises(ValueError, match="inconsistent backend versions"):
        _compile_alias_request(raw, "recommend")
    result = _planner_run(raw)
    assert result.counts.feasible == 0
    assert any("inconsistent backend versions" in record.reason for record in result.candidates)
    # An explicit shared version remains a supported request on that root.
    raw["engine"]["backend_version"] = saved
    assert _compile_alias_request(raw, "recommend").backend_version == saved


def test_unknown_hardware_takes_the_engine_and_known_regression_identity_is_pinned(planner_snapshots):
    raw = _planner_request(planner_snapshots["decode"])
    raw["engine"]["hardware"] = "b200_sxm"
    raw["engine"]["backend_version"] = "0.10.0"
    space = _space(raw)
    assert (space.hardware_sku, space.backend_version) == ("b200_sxm", "0.10.0")
    known = _space(_planner_request(planner_snapshots["known"], decode_parallelism={"preset": False, "replicas": 1}))
    assert known.backend_version == "0.19.0"
    assert known.parallel_independent_by_mode["disagg"]["decode_tp"] == [1]


@pytest.mark.parametrize(
    ("name", "explicit", "saved"), [("enable_eplb", False, True), ("moe_backend", "default", "deepep_moe")]
)
def test_omitted_engine_controls_take_the_snapshot_and_explicit_defaults_must_agree(
    planner_snapshots, name, explicit, saved
):
    raw = _planner_request(planner_snapshots["moe-controls"])
    raw["engine"]["backend"] = "sglang"
    assert getattr(_space(raw), name) == saved
    raw["engine"][name] = explicit
    with pytest.raises((ValidationError, ValueError), match=rf"engine.{name}={explicit!r} conflicts"):
        _space(raw)
    raw["engine"][name] = saved
    assert getattr(_space(raw), name) == saved
    # A snapshot that saved the inactive value accepts either spelling.
    for value in (None, explicit):
        raw = _planner_request(planner_snapshots["decode"])
        if value is not None:
            raw["engine"][name] = value
        assert getattr(_space(raw), name) == (SearchSpace.model_fields[name].default if value is None else value)


def test_the_supervised_recommendation_keeps_edits_and_which_engine_controls_the_caller_set(
    planner_snapshots, monkeypatch
):
    import pickle

    from aisim import supervision

    seen = {}

    def worker(command, **_):
        with (Path(command[-1]) / "input.pickle").open("rb") as source:
            pickle.load(source)
            raw, _, unset = pickle.load(source)
        config = recommendation_from_payload(raw, unset)
        seen["space"] = recommendation_to_sweeper(config).search_space
        seen["max_trials"] = config.optimizer.max_trials
        return {"status": "failed", "reason": "converted"}

    monkeypatch.setattr(supervision, "run_process", worker)
    raw = _planner_request(planner_snapshots["moe-controls"])
    del raw["engine"]["backend"]
    # The optimizer is omitted, then edited through the section its default created.
    del raw["optimizer"]
    config = CoreRecommendationConfig.model_validate(raw)
    config.optimizer.max_trials = 1
    with pytest.raises(RuntimeError, match="converted"):
        run_recommendation(config, stack="engine", runner_factory=EngineReplayRunnerFactory(), show_progress=False)
    assert (seen["space"].backend, seen["space"].enable_eplb, seen["space"].moe_backend) == (
        ["sglang"],
        True,
        "deepep_moe",
    )
    assert seen["max_trials"] == 1
    # Without a snapshot, an omitted backend's default choices edited to one
    # backend keep that edit.
    config = CoreRecommendationConfig.model_validate(_request(None))
    config.engine.backend.choices = ["sglang"]
    with pytest.raises(RuntimeError, match="converted"):
        run_recommendation(config, stack="engine", runner_factory=EngineReplayRunnerFactory(), show_progress=False)
    assert seen["space"].backend == recommendation_to_sweeper(config).search_space.backend == ["sglang"]


def test_an_sglang_aggregated_planner_snapshot_needs_no_locally_mixed_store(planner_snapshots):
    # An SGLang rank runs a prefill batch alone, so pure prefill and pure
    # decode stores price every pass of its aggregated role.
    raw = _planner_request(planner_snapshots["sglang-pure"], mode="aggregated")
    raw["engine"]["backend"] = "sglang"
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert _replay(candidate.prediction_config).metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]
    # A vLLM scheduler computes chunked prefill beside decode in one rank
    # pass, so the same telemetry cannot price its role.
    with pytest.raises((ValidationError, ValueError), match=r"without a ready contains_locally_mixed workload store"):
        _space(_planner_request(planner_snapshots["vllm-pure"], mode="aggregated"))


@pytest.mark.parametrize("snapshot", ["nextn-agg", "mtp-agg", "mtp-float-agg"])
def test_a_vllm_planner_snapshot_fitted_with_mtp_is_recommended_and_replayed_at_its_nextn(planner_snapshots, snapshot):
    # The snapshot pins depth 1, fitted as nextn or as an MTP scheme; the engine supplies the accepted draft tokens.
    raw = _planner_request(planner_snapshots[snapshot], mode="aggregated")
    raw["engine"].update(nextn=1, nextn_accepted=0.5)
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.prediction_config["engine"]["nextn"] == 1
    assert _replay(candidate.prediction_config).metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]
    # An MTP scheme of the same depth is the same nextn.
    prediction = deepcopy(candidate.prediction_config)
    engine = prediction["engine"]
    engine["speculation"] = {
        "kind": "mtp",
        "params": {"depth": engine.pop("nextn")},
        "expected_accepted_tokens": engine.pop("nextn_accepted"),
    }
    assert _replay(prediction).metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]


@pytest.mark.parametrize("saved", [{"nextn": 1}, {"speculation": {"kind": "mtp", "params": {"depth": 1}}}])
def test_a_learned_snapshot_trained_on_mtp_is_recommended_and_replayed_at_its_depth(tmp_path, saved):
    require_model_config("Qwen/Qwen3-0.6B")  # a child process loads it
    # A constant 5 ms forest trained on depth-1 MTP rounds, saved with either spelling of that depth.
    stump = {"left": [-1], "right": [-1], "feature": [-1], "threshold": [0.0], "value": [0.0]}
    artifact = tmp_path / "forest.json"
    artifact.write_text(
        json.dumps(
            {
                "schema": "aic_fpm_learned_forward_perf",
                "schema_version": 1,
                "worker_type": "aggregated",
                "target": "ms",
                "features": ["num_decode_requests"],
                "stores": {
                    kind: {"baseline": 5.0, "trees": [stump]}
                    for kind in ("pure_decode", "pure_prefill", "contains_locally_mixed")
                },
                "metadata": {"nextn": 1},
            }
        )
    )
    model = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=_MODEL,
            system="unknown",
            backend="vllm",
            backend_version="unknown",
            worker_type="aggregated",
            tp="unknown",
            pp="unknown",
            attention_dp="unknown",
            kv_block_size=_BLOCK,
            estimation_mode="fpm_learned",
            estimator_config={"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
            deployment_limits=_LIMITS,
            **saved,
        )
    )
    raw = _planner_request(_moved(model, tmp_path, "learned-mtp", include_perf_db=False), mode="aggregated")
    raw["engine"].update(nextn=1, nextn_accepted=0.5)
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.prediction_config["engine"]["nextn"] == 1
    assert _replay(candidate.prediction_config).metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]
    # An MTP scheme of the same depth is the same nextn; another depth is rejected.
    prediction = deepcopy(candidate.prediction_config)
    engine = prediction["engine"]
    engine["speculation"] = {
        "kind": "mtp",
        "params": {"depth": engine.pop("nextn")},
        "expected_accepted_tokens": engine.pop("nextn_accepted"),
    }
    assert _replay(prediction).metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]
    raw["engine"].update(nextn=2, nextn_accepted=1.0)
    with pytest.raises((ValidationError, ValueError), match="nextn"):
        _space(raw)


@pytest.mark.parametrize("depth", [3, 3.0])
@pytest.mark.parametrize("saved_spelling", ["nextn", "mtp"])
def test_regression_snapshot_restores_equivalent_mtp_depths(tmp_path, depth, saved_spelling):
    # Synthetic fits exercise persistence, not accuracy. Both integer JSON
    # representations compare alike without changing the saved cost identity.
    fields = (
        {"nextn": int(depth)}
        if saved_spelling == "nextn"
        else {"speculation": {"kind": "mtp", "params": {"depth": depth}}}
    )
    model = _planner("decode", kinds=("decode",), **fields)
    try:
        saved = model.save_state_snapshot(tmp_path / "snapshot")
        query = [_rank(0, 2, 2048)]
        expected = model.estimate_forward_pass_time_ms(query)
        for overrides in (
            {},
            {"nextn": int(depth), "speculation": None},
            {"nextn": 0, "speculation": {"kind": "mtp", "params": {"depth": depth}}},
        ):
            restored = RustForwardPassPerfModel.best_available({**saved, **overrides})
            try:
                assert restored.estimate_forward_pass_time_ms(query) == expected
                identity = restored.diagnostics()["provenance"]["config"]
                if overrides.get("speculation") is not None:
                    # Comparing equivalent identities must not rewrite the saved cost identity.
                    assert identity["speculation"]["params"] == {"depth": depth}
                    assert type(identity["speculation"]["params"]["depth"]) is type(depth)
            finally:
                restored.close()
        with pytest.raises(ValueError, match="differs from the snapshot's pinned identity at nextn"):
            RustForwardPassPerfModel.best_available(
                {**saved, "nextn": 0, "speculation": {"kind": "mtp", "params": {"depth": int(depth) + 1}}}
            )
    finally:
        model.close()


@pytest.mark.parametrize("depth", [6, 6.0])
def test_a_regression_fitted_with_more_mtp_drafts_than_replay_runs_restores(tmp_path, depth):
    # Cost schemes may exceed Replay's 1-5 limit; legacy nextn may not.
    model = _planner("decode", kinds=("decode",), speculation={"kind": "mtp", "params": {"depth": depth}})
    try:
        saved = model.save_state_snapshot(tmp_path / "snapshot")
        query = [_rank(0, 2, 2048)]
        expected = model.estimate_forward_pass_time_ms(query)
        for spelling in (6, 6.0):
            restored = RustForwardPassPerfModel.best_available(
                {**saved, "speculation": {"kind": "mtp", "params": {"depth": spelling}}}
            )
            try:
                assert restored.diagnostics()["provenance"]["config"]["speculation"]["params"] == {"depth": spelling}
                assert restored.estimate_forward_pass_time_ms(query) == expected
            finally:
                restored.close()
        with pytest.raises(ValueError, match="nextn must be in 0..=5"):
            RustForwardPassPerfModel.best_available({**saved, "nextn": 6, "speculation": None})
    finally:
        model.close()


def test_recommendation_keeps_registered_schemes_prediction_only(planner_snapshots):
    raw = _planner_request(planner_snapshots["mtp-agg"], mode="aggregated")
    raw["engine"]["speculation"] = {"kind": "mtp", "params": {"depth": 1}, "expected_accepted_tokens": 0.5}
    # Saved MTP identities are supported above through recommendation's public
    # nextn spelling. Its scheme-block spelling remains prediction-only.
    with pytest.raises(ValidationError, match="Input should be 'ngram'"):
        CoreRecommendationConfig.model_validate(raw)


def test_an_aggregated_planner_snapshot_with_attention_dp_needs_its_cross_rank_store(planner_snapshots):
    # Two attention-DP ranks use the two GPUs the snapshot records.
    shape = {**_DECODE_SHAPE, "attention_data": 2}
    raw = _planner_request(planner_snapshots["two-gpus"], decode_parallelism=shape, mode="aggregated")
    with pytest.raises((ValidationError, ValueError), match=r"no ready cross_rank_aggregated .*attention_dp=2"):
        _space(raw)
    raw = _planner_request(planner_snapshots["two-gpus-cross"], decode_parallelism=shape, mode="aggregated")
    assert _space(raw).parallel_independent_by_mode["agg"]["attention_dp"] == [2]


@pytest.mark.parametrize(
    ("log_range", "expected_range", "expected_domain"),
    [
        # A range that starts at the recorded limit, and one below it of a single value.
        ([256, 1024], None, [256]),
        ([128, 128], None, [128]),
        # A wider range keeps its values up to the limit.
        ([64, 1024], [64, 256], None),
    ],
)
def test_scheduler_ranges_are_capped_by_the_recorded_limits(
    planner_snapshots, log_range, expected_range, expected_domain
):
    space = SearchSpace(
        model_name=_MODEL,
        hardware_sku=_SYSTEM,
        backend=["vllm"],
        deployment_mode=["disagg"],
        role_estimator_controls={
            "decode": {"estimator_config": {"state_snapshot": {"path": str(planner_snapshots["decode"])}}}
        },
        parallel_independent_by_mode={"disagg": {"decode_tp": [1], "decode_pp": [1], "decode_attention_dp": [1]}},
        decode_block_size=_BLOCK,
        engine_integer_log_ranges={"decode_max_num_seqs": log_range},
    )
    assert space.engine_integer_log_ranges.get("decode_max_num_seqs") == expected_range
    if expected_domain is not None:
        # The collapsed range is its one value, not the uncapped default domain.
        assert space.decode_max_num_seqs == expected_domain
    saved = space.model_dump(mode="json")
    assert SearchSpace.model_validate(deepcopy(saved)).model_dump(mode="json") == saved


def test_predict_sizes_a_fitted_role_from_its_recorded_kv_capacity(planner_snapshots):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    def lower(name: str) -> dict:
        config = _snapshot_config(planner_snapshots[name])
        return materialize_aic_num_gpu_blocks(
            {"timing_model": {"type": "external", "provider": "aic", "config": config}, "block_size": _BLOCK}
        )

    assert lower("decode")["num_gpu_blocks"] == _LIMITS["max_kv_tokens"] // _BLOCK
    # Without a recorded capacity, the AIC memory estimate cannot size an unknown deployment.
    with pytest.raises(ValueError, match=r"cannot estimate KV-cache capacity for an identity with unknown .*system"):
        lower("no-kv")

    [candidate] = _planner_run(_planner_request(planner_snapshots["decode"])).selected_candidates
    prediction = deepcopy(candidate.prediction_config)
    decode = prediction["engine"]["workers"]["decode"]
    del decode["kv_cache"]["capacity"]
    replayed = _replay(prediction).metrics
    assert (replayed["mean_ttft_ms"], replayed["mean_tpot_ms"]) == (
        candidate.metrics["mean_ttft_ms"],
        candidate.metrics["mean_tpot_ms"],
    )
    decode["timing"]["estimator_config"]["state_snapshot"] = {"path": str(planner_snapshots["no-kv"])}
    with pytest.raises(ValueError, match=r"cannot estimate KV-cache capacity"):
        _replay(prediction)


def _prefill_planner_candidate(snapshot: Path):
    raw = _request(snapshot, mode="disaggregated", role="prefill")
    raw["engine"]["backend"] = "vllm"
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"] = {"preset": False, "replicas": 1}
        worker["kv_cache"] = {"block_size": _BLOCK}
    raw["engine"]["workers"]["prefill"]["parallelism"] = deepcopy(_DECODE_SHAPE)
    # Transfer bytes per token are estimated from the KV dtype.
    raw["engine"]["kv_transfer"] = {"bandwidth_gb_per_second": 50}
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    return candidate


def test_exported_fitted_predictions_leave_unknown_facts_to_the_snapshot(planner_snapshots):
    candidate = _prefill_planner_candidate(planner_snapshots["prefill-unknown-kv"])
    exported = candidate.prediction_config
    prefill = exported["engine"]["workers"]["prefill"]
    assert "kvcache_quant_mode" not in prefill["timing"]
    capacity = prefill["kv_cache"]["capacity"]
    assert (capacity["type"], capacity["blocks"]) == ("fixed", _LIMITS["max_kv_tokens"] // _BLOCK)
    # The snapshot's identity keeps the unknown dtype; predict estimates the
    # transfer bytes without it and replays the recommended candidate.
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(exported))
    assert spec.backend_deployment.prefill_engine_args["timing_model"]["config"]["kvcache_quant_mode"] == "unknown"
    assert _replay(exported).metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]

    # A version alias resolves from the role that knows its version.
    aliased = deepcopy(exported)
    aliased["engine"]["backend_version"] = "current"
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(aliased))
    known = spec.backend_deployment.performance_model_metadata["decode"]["config"]["backend_version"]
    assert spec.backend_deployment.backend_version == known != "unknown"
    assert spec.backend_deployment.performance_model_metadata["prefill"]["config"]["backend_version"] == "unknown"
    assert _replay(aliased).metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


def test_predict_resolves_snapshot_alias_before_automatic_kv_transfer(tmp_path):
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    # Serialized decoder wrappers use release-sensitive config-only sizing.
    # This is a supported local checkpoint; no model metadata is downloaded.
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({"text_config": _load_pre_downloaded_hf_config(_MODEL)}))
    model = str(checkpoint)
    policy = _policy_root(tmp_path / "hardware-only", current="0.32.0")
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version="current", kv_transfer={"bandwidth_gb_per_second": 50})
    for role, worker in raw["engine"]["workers"].items():
        snapshot = tmp_path / role
        _planner(
            role, kinds=(role,), model=model, system=_SYSTEM, backend_version="0.32.0", tp=1, pp=1, attention_dp=1
        ).save_state_snapshot(snapshot)
        worker["timing"] = {
            "systems_paths": [str(policy)],
            "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
        }
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
    aliased = _compile_alias_request(raw, "predict")
    raw["engine"]["backend_version"] = "0.32.0"
    literal = _compile_alias_request(raw, "predict")
    # Qwen3-0.6B has 28 layers and 8 KV heads of width 128. K and V each
    # use two bytes per element, independently giving 114,688 bytes/token.
    expected = 28 * 8 * 128 * 2 * 2
    assert aliased.prefill_engine_args["kv_transfer_bytes_per_token"] == expected
    assert literal.prefill_engine_args["kv_transfer_bytes_per_token"] == expected
    assert aliased.backend_version == literal.backend_version == "0.32.0"


@pytest.mark.parametrize("prefill_timing", ["snapshot", "fixed", "learned"])
def test_predict_sizes_every_role_from_the_agreed_snapshot_version(tmp_path, prefill_timing):
    from aisim_core.sdk.utils import _load_pre_downloaded_hf_config

    text = deepcopy(_load_pre_downloaded_hf_config("google/gemma-4-26B-A4B")["text_config"])
    text.update(
        layer_types=["full_attention"] * 30,
        head_dim=256,
        num_key_value_heads=8,
        global_head_dim=128,
        num_global_key_value_heads=2,
        attention_k_eq_v=False,
        per_layer_config={str(i): {"head_dim": 128, "num_key_value_heads": 16} for i in range(30)},
    )
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps({**text, "architectures": ["Gemma4ForConditionalGeneration"]}))
    raw = _planner_request(None)
    raw["engine"].update(
        model=str(checkpoint), backend="sglang", backend_version="current", kv_transfer={"bandwidth_gb_per_second": 50}
    )
    for role, worker in raw["engine"]["workers"].items():
        version = "unknown" if role == "prefill" else "0.5.23"
        snapshot = tmp_path / role
        _planner(
            role,
            kinds=(role,),
            model=str(checkpoint),
            backend="sglang",
            system=_SYSTEM,
            backend_version=version,
            tp=1,
            pp=1,
            attention_dp=1,
        ).save_state_snapshot(snapshot)
        policy = _policy_root(tmp_path / f"{role}-policy", current="unused")
        current = "0.5.21" if role == "prefill" else version
        (policy / "query_versions.yaml").write_text(f"defaults: {{sglang: {{current: '{current}'}}}}\n")
        if prefill_timing != "learned" or role != "prefill":
            (policy / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
        else:
            # A matching frozen learned role needs no operation tables even
            # for automatic KV sizing.
            (policy / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.23'}}\n")
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
        if role == "prefill" and prefill_timing == "fixed":
            raw["engine"]["systems_paths"] = [str(policy)]
            worker["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
        elif role == "prefill" and prefill_timing == "learned":
            worker["timing"] = {
                "systems_paths": [str(policy)],
                "estimation_mode": "fpm_learned",
                "estimator_config": {
                    "fpm_learned": {
                        "artifact_path": str(_frozen_forest(tmp_path / "prefill-forest.json", "prefill")),
                        "adaptation": "frozen",
                    }
                },
            }
        if role == "prefill":
            worker["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 4096}
    aliased = _compile_alias_request(raw, "predict")
    raw["engine"]["backend_version"] = "0.5.23"
    literal = _compile_alias_request(raw, "predict")
    # SGLang 0.5.23 uses the per-layer geometry: 30 layers, 16 KV heads,
    # width 128, two K/V tensors, and BF16. Older policy yields 30,720.
    expected = 30 * 16 * 128 * 2 * 2
    assert aliased.prefill_engine_args["kv_transfer_bytes_per_token"] == expected == 245_760
    assert literal.prefill_engine_args["kv_transfer_bytes_per_token"] == expected
    assert aliased.backend_version == literal.backend_version == "0.5.23"
    if prefill_timing == "snapshot":
        assert aliased.prefill_engine_args["timing_model"]["config"]["backend_version"] == "unknown"
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    reports = []
    for deployment in (aliased, literal):
        runner = EngineReplayRunnerFactory().create(0)
        try:
            reports.append(runner.run(replace(spec, backend_deployment=deployment)))
        finally:
            runner.close()
    assert reports[0].metrics["mean_ttft_ms"] == reports[1].metrics["mean_ttft_ms"]


def _frozen_forest(path: Path, role: str) -> Path:
    kinds = ("pure_prefill", "pure_decode", "contains_locally_mixed") if role == "aggregated" else (f"pure_{role}",)
    path.write_text(
        json.dumps(
            {
                "schema": "aic_fpm_learned_forward_perf",
                "schema_version": 1,
                "worker_type": role,
                "target": "ms",
                "features": ["num_decode_requests"],
                "stores": {
                    kind: {
                        "baseline": 5.0,
                        "trees": [
                            {"left": [-1], "right": [-1], "feature": [-1], "threshold": [0.0], "value": [0.0]},
                        ],
                    }
                    for kind in kinds
                },
            }
        )
    )
    return path


@pytest.mark.parametrize("current", ["0.30.0", "0.32.0"])
@pytest.mark.parametrize("identity_bound", [False, True])
@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_compares_concrete_learned_companion_versions(tmp_path, current, identity_bound, command):
    saved = "0.30.0"
    snapshot = tmp_path / "prefill"
    if command == "predict":
        _calibrate(_native("prefill", backend_version=saved), "prefill").save_state_snapshot(
            snapshot, include_perf_db=True
        )
    else:
        # Recommend forbids overriding a packed snapshot's roots. A fitted
        # snapshot carries its timings and accepts this hardware-only policy.
        _planner(
            "prefill",
            kinds=("prefill",),
            system=_SYSTEM,
            backend_version=saved,
            tp=1,
            pp=1,
            attention_dp=1,
        ).save_state_snapshot(snapshot)
    policy = _policy_root(tmp_path / "snapshot-policy", current=saved)
    learned_policy = _policy_root(tmp_path / "learned-policy", current=current, previous=saved)
    artifact = tmp_path / "forest.json"
    artifact.write_text(
        json.dumps(
            {
                "schema": "aic_fpm_learned_forward_perf",
                "schema_version": 1,
                "worker_type": "decode",
                "target": "ms",
                "features": ["num_decode_requests"],
                "stores": {
                    "pure_decode": {
                        "baseline": 5.0,
                        "trees": [{"left": [-1], "right": [-1], "feature": [-1], "threshold": [0.0], "value": [0.0]}],
                    }
                },
            }
        )
    )
    raw = _planner_request(None)
    raw["engine"].update(backend_version="current")
    raw["engine"]["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
    )
    raw["engine"]["workers"]["decode"]["timing"] = {
        "systems_paths": [str(learned_policy)],
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
    }
    raw["engine"]["workers"]["decode"]["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 4096}
    if identity_bound:
        literal_request = deepcopy(raw)
        literal_request["engine"]["backend_version"] = saved
        literal = _compile_alias_request(literal_request, "predict")
        config = dict(literal.decode_engine_args["timing_model"]["config"])
        for name in ("gpu_memory_utilization", "cuda_graph_reserved_bytes"):
            config.pop(name, None)
        bound = json.loads(artifact.read_text())
        bound["metadata"] = {"identity": RustForwardPassPerfModel.learned_identity(config)}
        assert bound["metadata"]["identity"]["backend_version"] == saved
        artifact.write_text(json.dumps(bound))
        assert _compile_alias_request(literal_request, "predict").backend_version == saved
    if current != saved:
        message = "metadata.identity" if identity_bound else "(different|inconsistent) backend versions"
        with pytest.raises(ValueError, match=message):
            _compile_alias_request(raw, command)
        return
    deployment = _compile_alias_request(raw, command)
    assert deployment.backend_version == saved
    if command == "recommend":
        restored = SearchSpace.model_validate(deployment.model_dump())
        assert restored.snapshot_version_alias == "current"
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        assert (
            result.selected_candidates[0].config["forward_pass_estimators"]["decode"]["config"]["backend_version"]
            == saved
        )
        return
    assert deployment.decode_engine_args["timing_model"]["config"]["backend_version"] == saved
    assert deployment.performance_model_metadata["decode"]["config"]["backend_version"] == saved
    raw["engine"]["backend_version"] = saved
    literal = _compile_alias_request(raw, "predict")
    # Construction fills defaults into alias provenance; compare the two
    # canonical models and their actual queries, not the unexpanded input.
    models = []
    try:
        for compiled in (deployment, literal):
            config = dict(compiled.decode_engine_args["timing_model"]["config"])
            for name in ("gpu_memory_utilization", "cuda_graph_reserved_bytes"):
                config.pop(name, None)
            models.append(RustForwardPassPerfModel.best_available(config))
        assert models[0].diagnostics()["provenance"]["config"] == models[1].diagnostics()["provenance"]["config"]
        # The synthetic frozen forest above is a constant 5 ms.
        assert models[0].estimate_forward_pass_time_ms([_rank(0, 2, 256)]) == 5.0
        assert models[1].estimate_forward_pass_time_ms([_rank(0, 2, 256)]) == 5.0
    finally:
        for model in models:
            model.close()


def _snapshot_with_afd_companion(tmp_path, *, known_version=True, snapshot_version=None):
    version = resolve_query_version(_SYSTEM, "sglang", "current")
    model = _synthetic_alias_model(tmp_path, moe=True)
    snapshot = _synthetic_alias_snapshot(
        tmp_path, model, "prefill", (snapshot_version or version) if known_version else "unknown"
    )
    policy = _policy_root(tmp_path / "hardware-only", current=version)
    (policy / "query_versions.yaml").write_text(f"defaults: {{sglang: {{current: '{version}'}}}}\n")
    raw = _planner_request(snapshot)
    raw["engine"].update(model=model, backend="sglang", backend_version="current")
    pool_policy = _policy_root(tmp_path / "pool-policy", current=version)
    (pool_policy / "query_versions.yaml").write_text(f"defaults: {{sglang: {{current: '{version}'}}}}\n")
    (pool_policy / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    raw["engine"]["systems_paths"] = [str(pool_policy)]
    raw["engine"]["workers"]["prefill"] = {
        "parallelism": deepcopy(_DECODE_SHAPE),
        "kv_cache": {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        "timing": {"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
    }
    raw["engine"]["workers"]["decode"] = {
        "type": "afd",
        "afd": {"n_a_nodes": 1, "n_f_nodes": 1, "tp_a": 1, "a_batch_size": 12, "num_microbatches": 3},
    }
    return raw, version


@pytest.mark.parametrize("known_version", [True, False])
def test_predict_snapshot_companion_does_not_require_operation_data_for_afd_preflight(tmp_path, known_version):
    raw, version = _snapshot_with_afd_companion(tmp_path, known_version=known_version)
    deployment = _compile_alias_request(raw, "predict")
    raw["engine"]["backend_version"] = version
    literal = _compile_alias_request(raw, "predict")
    assert deployment.backend_version == literal.backend_version == version
    assert deployment.prefill_engine_args == literal.prefill_engine_args
    assert deployment.decode_engine_args == literal.decode_engine_args


@pytest.mark.parametrize("command", ["recommend", "predict"])
@pytest.mark.parametrize("pool", ["a_system", "f_system"])
def test_snapshot_alias_checks_afd_worker_roots_and_pool_hardware(tmp_path, command, pool):
    raw, version = _snapshot_with_afd_companion(tmp_path)
    policy = _policy_root(tmp_path / "afd-policy", current=version)
    shutil.copy(Path(default_systems_path()) / "b200_sxm.yaml", policy)
    (policy / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    (policy / "query_versions.yaml").write_text(
        yaml.safe_dump(
            {
                "defaults": {"sglang": {"current": version}},
                "overrides": {"b200_sxm": {"sglang": {"current": "0.5.21", "previous": version}}},
            }
        )
    )
    worker = raw["engine"]["workers"]["decode"]
    worker["timing"] = {"systems_paths": [str(policy)]}
    worker["afd"][pool] = "b200_sxm"
    if command == "recommend":
        worker["afd"].pop("n_a_nodes")
        worker["afd"].pop("n_f_nodes")
        raw["optimization"]["constraints"]["max_candidate_gpus"] = 32
    with pytest.raises(ValueError, match="(decode role.*snapshot records|resolve differently across AFD)"):
        _compile_alias_request(raw, command)


def test_recommended_fitted_candidate_with_unknown_kv_dtype_generates_deployment(tmp_path):
    from aisim.generator.api import generate_from_request
    from aisim.generator.request import from_sweeper_candidate
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    paths = {}
    for worker in ("prefill", "decode"):
        dtype = {"kvcache_quant_mode": "unknown"} if worker == "prefill" else {}
        model = RustForwardPassPerfModel.best_available(
            ForwardPassPerfModelConfig(
                model=_MODEL,
                system="unknown",
                backend="vllm",
                backend_version="unknown",
                worker_type=worker,
                tp="unknown",
                pp="unknown",
                attention_dp="unknown",
                kv_block_size=_BLOCK,
                estimation_mode="fpm_regression",
                deployment_limits=_LIMITS,
                systems_paths=[str(PACKAGED_SYSTEMS_DIR)],
                **dtype,
            )
        )
        try:
            # Synthetic timing observations exercise fitted identity persistence,
            # recommendation and deployment lowering without operation tables.
            iterations = []
            for index in range(48):
                rank = (
                    _rank(128 * (1 + index % 8), 0, 0)
                    if worker == "prefill"
                    else _rank(0, 1 + index % 8, 256 * (1 + index % 11))
                )
                scheduled = rank["scheduled_requests"]
                rank["wall_time"] = (
                    0.001
                    + 0.000002 * scheduled["sum_prefill_tokens"]
                    + 0.0001 * scheduled["num_decode_requests"]
                    + 0.0000001 * scheduled["sum_decode_kv_tokens"]
                )
                iterations.append([rank])
            model.tune_with_fpms(iterations)
            assert model.diagnostics()["readiness"] == "ready"
            paths[worker] = tmp_path / worker
            model.save_state_snapshot(paths[worker], include_perf_db=False)
        finally:
            model.close()

    raw = _planner_request(paths["decode"])
    raw["engine"].update(backend_version="0.32.0", systems_paths=[str(PACKAGED_SYSTEMS_DIR)])
    raw["engine"]["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={"estimator_config": {"state_snapshot": {"path": str(paths["prefill"])}}},
    )
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["kvcache_quant_mode"] is None
    assert candidate.config["forward_pass_estimators"]["prefill"]["config"]["kvcache_quant_mode"] == "unknown"
    # Exercise both the returned Candidate and its saved JSON representation.
    for payload in (candidate, json.loads(candidate.model_dump_json())):
        request = from_sweeper_candidate(payload, workload={"isl": 128, "osl": 16}, deployment_target="llm-d-kustomize")
        artifacts = generate_from_request(request)
        for role in ("prefill", "decode"):
            assert "kv_cache_dtype" not in request.topology.roles[role].extra
            assert "--kv-cache-dtype" not in artifacts[f"patch-{role}.yaml"]


def _synthetic_alias_model(tmp_path, *, moe=False):
    """Small authored checkpoints; no Hub configs or weights are needed."""
    path = tmp_path / "checkpoint"
    path.mkdir()
    config = {
        "architectures": ["Qwen3MoeForCausalLM" if moe else "Gemma4ForConditionalGeneration"],
        "hidden_size": 1024,
        "intermediate_size": 2048,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 1024,
        "max_position_embeddings": 8192,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
    }
    if moe:
        # Match a published MoE table key so the literal control can execute
        # real native queries; layer count and vocabulary remain synthetic.
        config.update(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=4,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=14336,
        )
    else:
        config.update(
            layer_types=["full_attention"] * 2,
            head_dim=256,
            global_head_dim=128,
            num_global_key_value_heads=2,
            attention_k_eq_v=False,
            sliding_window=128,
            per_layer_config={str(i): {"head_dim": 128, "num_key_value_heads": 16} for i in range(2)},
        )
    (path / "config.json").write_text(json.dumps(config))
    return str(path)


def _synthetic_alias_snapshot(
    tmp_path, model, role, version, *, backend="sglang", block_size=_BLOCK, system=_SYSTEM, deployment_limits=_LIMITS
):
    artifact = _frozen_forest(tmp_path / f"{role}-forest.json", role)
    perf = RustForwardPassPerfModel.best_available(
        ForwardPassPerfModelConfig(
            model=model,
            system=system,
            backend=backend,
            backend_version=version,
            worker_type=role,
            kv_block_size=block_size,
            deployment_limits=deployment_limits,
            estimation_mode="fpm_learned",
            estimator_config={"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
        )
    )
    snapshot = tmp_path / f"{role}-snapshot"
    try:
        perf.save_state_snapshot(snapshot)
    finally:
        perf.close()
    return snapshot


@pytest.mark.parametrize("canonical_companion", [False, True])
@pytest.mark.parametrize(
    ("saved_version", "recorded_limit"), [("unknown", False), ("unknown", True), ("current", False)]
)
def test_external_snapshot_capacity_receives_deployment_release(
    tmp_path, monkeypatch, canonical_companion, saved_version, recorded_limit
):
    from aisim.sweeper import deploy, kv_load
    from aisim.sweeper.parallel_enum import DisaggParallelConfig, ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.sample import unroll_sample
    from aisim_core.sdk import memory
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    model = _synthetic_alias_model(tmp_path)
    policy = _policy_root(tmp_path / "hardware", current="0.32.0")
    prefill = _synthetic_alias_snapshot(
        tmp_path, model, "prefill", saved_version, backend="vllm", deployment_limits=_LIMITS if recorded_limit else {}
    )
    decode = _synthetic_alias_snapshot(tmp_path, model, "decode", "0.32.0", backend="vllm")
    space = SearchSpace(
        model_name=model,
        hardware_sku=_SYSTEM,
        backend=["vllm"],
        backend_version="0.32.0",
        deployment_mode=["disagg"],
        systems_paths=[str(policy)],
        prefill_block_size=_BLOCK,
        decode_block_size=_BLOCK,
        kv_transfer_bytes_per_token="auto" if canonical_companion else None,
        prefill_timing_model={"type": "external", "provider": "aic", "config": _snapshot_config(prefill)},
        decode_timing_model=None
        if canonical_companion
        else {"type": "external", "provider": "aic", "config": _snapshot_config(decode)},
        role_estimator_controls={"decode": {"estimator_config": {"state_snapshot": {"path": str(decode)}}}}
        if canonical_companion
        else {},
    )
    rank = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    sample = unroll_sample(
        search_space=space,
        selection={
            "deployment_mode": "disagg",
            "backend": "vllm",
            "prefill_max_num_batched_tokens": 8192,
            "prefill_max_num_seqs": 256,
            "decode_max_num_batched_tokens": 8192,
            "decode_max_num_seqs": 256,
        },
        parallel_config=DisaggParallelConfig(prefill=rank, decode=rank),
    )
    estimators = ForwardPassEstimatorResolver(space).resolve_candidate(sample)
    handoffs, releases = [], []
    materialize = deploy.materialize_aic_num_gpu_blocks
    estimate = memory.estimate_num_gpu_blocks

    def record_handoff(payload, **kwargs):
        handoffs.append(kwargs.get("deployment_backend_version"))
        return materialize(payload, **kwargs)

    def record(*args, **kwargs):
        releases.append(kwargs["backend_version"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(deploy, "materialize_aic_num_gpu_blocks", record_handoff)
    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    if saved_version == "unknown" and not recorded_limit:
        # An agreed release does not relax the fitted model's capacity contract.
        with pytest.raises(ValueError, match="cannot estimate KV-cache capacity.*unknown backend_version"):
            deploy.build_backend_deployment(sample, backend_version="0.32.0", forward_pass_estimators=estimators)
        with pytest.raises(ValueError, match="cannot estimate KV-cache capacity.*unknown backend_version"):
            kv_load._role_capacity_tokens(sample, role="prefill", config=rank, backend_version="0.32.0")
        # An explicit capacity needs no inferred backend identity.
        fixed = {**sample, "prefill_num_gpu_blocks": 64}
        assert (
            kv_load._role_capacity_tokens(fixed, role="prefill", config=rank, backend_version="0.32.0") == 64 * _BLOCK
        )
    else:
        deployment = deploy.build_backend_deployment(
            sample, backend_version="0.32.0", forward_pass_estimators=estimators
        )
        assert deployment.prefill_engine_args["num_gpu_blocks"] > 0
        if recorded_limit:
            assert deployment.prefill_engine_args["num_gpu_blocks"] == _LIMITS["max_kv_tokens"] // _BLOCK
        assert deployment.prefill_engine_args["timing_model"]["config"]["backend_version"] == saved_version
        tokens = kv_load._role_capacity_tokens(sample, role="prefill", config=rank, backend_version="0.32.0")
        assert tokens == deployment.prefill_engine_args["num_gpu_blocks"] * _BLOCK
    assert handoffs and set(handoffs) == {"0.32.0"}
    assert releases == (["0.32.0"] if saved_version == "current" else [])
    assert _snapshot_config(prefill)["backend_version"] == saved_version


@pytest.mark.parametrize("role", ["agg", "prefill", "decode"])
@pytest.mark.parametrize("saved_system", ["unknown", _SYSTEM])
@pytest.mark.parametrize("capacity", ["default", "recorded", "fixed"])
def test_snapshot_kv_load_uses_deployed_hardware_for_unknown_system(
    tmp_path, monkeypatch, role, saved_system, capacity
):
    from aisim.sweeper import kv_load
    from aisim.sweeper.parallel_enum import DisaggParallelConfig, ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.sample import unroll_sample
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    model = _synthetic_alias_model(tmp_path)
    worker = "aggregated" if role == "agg" else role
    snapshot = _synthetic_alias_snapshot(
        tmp_path,
        model,
        worker,
        "current",
        backend="vllm",
        system=saved_system,
        deployment_limits=_LIMITS if capacity == "recorded" else {},
    )
    policy = tmp_path / "policy-only"
    policy.mkdir()
    (policy / "query_versions.yaml").write_text("defaults: {vllm: {current: '0.32.0'}}\n")
    hardware = _policy_root(tmp_path / "hardware", current="0.35.0")
    shutil.copy(PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml", hardware)
    saved = {**_snapshot_config(snapshot), "systems_paths": [str(policy), str(hardware)]}
    mode = "agg" if role == "agg" else "disagg"
    space = SearchSpace(
        model_name=model,
        hardware_sku=_SYSTEM,
        backend=["vllm"],
        deployment_mode=[mode],
        **{
            f"{role}_block_size": _BLOCK,
            f"{role}_timing_model": {"type": "external", "provider": "aic", "config": saved},
        },
        **({f"{role}_hardware_sku": "b200_sxm"} if role != "agg" else {}),
    )
    rank = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    roles = ["agg"] if mode == "agg" else ["prefill", "decode"]
    sample = unroll_sample(
        search_space=space,
        selection={
            "deployment_mode": mode,
            "backend": "vllm",
            **{f"{r}_max_num_batched_tokens": 8192 for r in roles},
            **{f"{r}_max_num_seqs": 256 for r in roles},
        },
        parallel_config=rank if mode == "agg" else DisaggParallelConfig(prefill=rank, decode=rank),
    )
    if capacity == "fixed":
        sample[f"{role}_num_gpu_blocks"] = 64
    seen = []
    estimate = kv_load.estimate_kv_tokens

    def record(*args, **kwargs):
        seen.append((kwargs["hardware_sku"], kwargs["backend_version"], kwargs["systems_paths"]))
        return estimate(*args, **kwargs)

    monkeypatch.setattr(kv_load, "estimate_kv_tokens", record)
    if saved_system == "unknown" and capacity == "default":
        from aisim.capacity import materialize_aic_num_gpu_blocks

        with pytest.raises(ValueError, match="cannot estimate KV-cache capacity.*unknown system"):
            kv_load._role_capacity_tokens(sample, role=role, config=rank, backend_version="current")
        with pytest.raises(ValueError, match="cannot estimate KV-cache capacity.*unknown system"):
            materialize_aic_num_gpu_blocks(
                {
                    "timing_model": {"type": "external", "provider": "aic", "config": saved},
                    "block_size": _BLOCK,
                }
            )
        assert seen == []
        return
    tokens = kv_load._role_capacity_tokens(sample, role=role, config=rank, backend_version="current")
    expected_system = "b200_sxm" if saved_system == "unknown" and role != "agg" else _SYSTEM
    assert tokens >= _BLOCK
    if capacity == "default":
        assert seen == [(expected_system, "0.32.0", [str(hardware)])]
    else:
        assert tokens == (_LIMITS["max_kv_tokens"] if capacity == "recorded" else 64 * _BLOCK)
        assert seen == []
    assert saved["system"] == saved_system
    assert saved["backend_version"] == "current"
    assert _snapshot_config(snapshot)["system"] == saved_system


@pytest.mark.parametrize("nested", [False, True])
def test_snapshot_recorded_capacity_replays_without_authored_hardware(tmp_path, nested):
    from aisim.runner import _materialize_engine_execution_spec

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "0.32.0", backend="vllm")
    raw = _planner_request(snapshot, mode="aggregated")
    missing = str(tmp_path / "hardware-on-another-machine")
    raw["engine"].update(model=model, backend_version="0.32.0", systems_paths=[missing])
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=False)
    rank = deepcopy(wire["spec"]["engine"]["rank"])
    assert rank["timing_model"]["config"]["deployment_limits"]["max_kv_tokens"] == 16384
    if nested:
        # Public ReplaySpecs may omit the block count and leave the native
        # runtime to derive it from the fitted snapshot's recorded limit.
        rank.pop("num_gpu_blocks", None)
        rank["timing_model"]["config"]["systems_paths"] = [missing]
        spec = replace(spec, backend_deployment=replace(spec.backend_deployment, agg_engine_args={"rank": rank}))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        report = runner.run(spec)
        assert report.metrics["completed_requests"] == 8
        # Every fitted pass has the independent one-leaf forest's 5 ms cost.
        assert report.metrics["mean_tpot_ms"] == pytest.approx(5.0)
    finally:
        runner.close()


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("recorded_limit", [False, True])
def test_saved_alias_recorded_capacity_replays_without_policy_root(tmp_path, monkeypatch, nested, recorded_limit):
    from aisim.sweeper import BackendDeploymentSpec, ReplaySpec
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(
        tmp_path, model, "aggregated", "current", backend="vllm", deployment_limits=_LIMITS if recorded_limit else {}
    )
    config = _snapshot_config(snapshot)
    config["systems_paths"] = [str(tmp_path / "old-host-policy")]
    if recorded_limit:
        assert config["deployment_limits"]["max_kv_tokens"] == 16384
    rank = {
        "block_size": _BLOCK,
        "timing_model": {"type": "external", "provider": "aic", "config": config},
    }
    spec = ReplaySpec(
        backend_deployment=BackendDeploymentSpec(
            deployment_mode="agg",
            backend="vllm",
            backend_version="",
            agg_engine_args={"rank": rank} if nested else rank,
            num_workers=1,
        ),
        workload={"isl": 128, "osl": 16, "concurrency": 4, "num_request_ratio": 2},
        goal={"target": "throughput"},
    )
    if recorded_limit:
        for resolver in (
            "aisim_core.sdk.version_policy.resolve_estimator_policy_alias",
            "aisim.sweeper.forward_pass_estimator.resolve_estimator_policy_alias",
        ):
            monkeypatch.setattr(
                resolver, lambda *_: pytest.fail("recorded KV capacity reopened the saved alias policy")
            )
    runner = EngineReplayRunnerFactory().create(0)
    try:
        if not recorded_limit:
            with pytest.raises(
                ValueError, match="cannot resolve engine.backend_version='current'|systems path.*old-host"
            ):
                runner.run(spec)
            return
        report = runner.run(spec)
        assert report.metrics["completed_requests"] == 8
        # The independent one-leaf forest fixes every fitted pass at 5 ms.
        assert report.metrics["mean_tpot_ms"] == pytest.approx(5.0)
    finally:
        runner.close()


@pytest.mark.parametrize("environment_path", ["relative", "absolute"])
def test_snapshot_alias_uses_literal_environment_default_directory(tmp_path, monkeypatch, environment_path):
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "0.30.0", backend="vllm")
    policy = _policy_root(tmp_path / "default", current="0.30.0")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", "default" if environment_path == "relative" else str(policy))
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_backend_version",
        lambda *_args, **_kwargs: pytest.fail("environment directory selected the default fleet policy"),
    )
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend_version="current")
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.backend_version == "0.30.0"
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()
    # No fallback to the fleet's previous slot when this directory omits it.
    raw["engine"]["backend_version"] = "previous"
    with pytest.raises(ValueError, match="previous"):
        prediction_to_replay_spec(_alias_prediction(raw))


@pytest.fixture
def learned_default_policy(tmp_path, monkeypatch):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    policy = tmp_path / "default-policy"
    policy.mkdir()
    shutil.copy(PACKAGED_SYSTEMS_DIR / f"{_SYSTEM}.yaml", policy)
    (policy / "query_versions.yaml").write_text(
        yaml.safe_dump({"defaults": {"vllm": {"current": "1.0", "previous": "0.9"}}})
    )
    # Only version-presence evidence for `next`; learned timings need no op tables.
    newer = policy / "data" / "other" / "gemm" / "vllm" / "2.0"
    newer.mkdir(parents=True)
    (newer / "gemm.parquet").touch()
    (policy / "other.yaml").write_text("data_dir: data/other\n")
    monkeypatch.setattr("aisim_core.data.default_systems.default_systems_path", lambda: str(policy))

    def policy_version(system, backend, alias):
        from aisim.sweeper.forward_pass_estimator import resolve_estimator_policy_alias

        config = {"system": system, "backend": backend, "backend_version": alias, "systems_paths": [str(policy)]}
        resolve_estimator_policy_alias(config, "decode")
        return config["backend_version"]

    # Both accessors expose the same synthetic fleet. Policy-only discovery
    # must not accidentally read the real default dataset instead of this one.
    monkeypatch.setattr("aisim_core.data.default_systems.default_backend_version", policy_version)

    other = tmp_path / "other-policy"
    shutil.copytree(policy, other)
    (other / "query_versions.yaml").write_text(yaml.safe_dump({"defaults": {"vllm": {"current": "9.0"}}}))
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", [str(other)])
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(other))
    return policy


def test_snapshot_inferred_capacity_uses_explicit_default_hardware(tmp_path, learned_default_policy, monkeypatch):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim_core.sdk import memory, perf_database

    capacity_roots = []
    estimate = memory.estimate_num_gpu_blocks

    def record_hardware(*args, **kwargs):
        capacity_roots.append(kwargs.get("systems_path"))
        return estimate(*args, **kwargs)

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record_hardware)

    # The ambient SDK root has half the selected fleet's memory. Timings are
    # self-contained; only inferred KV capacity should depend on this choice.
    ambient = Path(perf_database._SYSTEMS_PATHS[0])
    spec = yaml.safe_load((ambient / "h200_sxm.yaml").read_text())
    spec["gpu"]["mem_capacity"] //= 2
    (ambient / "h200_sxm.yaml").write_text(yaml.safe_dump(spec))
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "1.0", backend="vllm", deployment_limits={})
    saved = saved_snapshot_config({"state_snapshot": {"path": str(snapshot)}})

    def size(roots):
        config = {
            **saved,
            "systems_paths": roots,
            "estimator_config": {**saved["estimator_config"], "state_snapshot": {"path": str(snapshot)}},
        }
        args = materialize_aic_num_gpu_blocks(
            {"block_size": _BLOCK, "timing_model": {"type": "external", "provider": "aic", "config": config}}
        )
        assert args["timing_model"]["config"]["systems_paths"] == roots
        return args["num_gpu_blocks"]

    default = size(["default"])
    concrete = size([str(learned_default_policy)])
    half_memory = size([str(ambient)])
    assert default == concrete
    assert default > half_memory
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend_version="1.0", systems_paths=["default"])
    raw["engine"]["workers"]["aggregated"]["parallelism"] = deepcopy(_DECODE_SHAPE)
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert materialize_aic_num_gpu_blocks(spec.backend_deployment.agg_engine_args)["num_gpu_blocks"] == default
    assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8
    # The last call is Rust's repeated capacity estimate, after restoration.
    native_roots = capacity_roots[-1]
    assert (native_roots if isinstance(native_roots, list) else [native_roots]) == [str(PACKAGED_SYSTEMS_DIR)]


def test_unpacked_snapshot_inferred_capacity_keeps_its_saved_alias_policy(tmp_path, learned_default_policy):
    from aisim.capacity import materialize_aic_num_gpu_blocks

    root = Path(default_systems_path())
    version = resolve_query_version(_SYSTEM, "sglang", "current", systems_paths=[str(root)])
    shutil.rmtree(learned_default_policy / "data")
    (learned_default_policy / "data").symlink_to(root / "data", target_is_directory=True)
    (learned_default_policy / "query_versions.yaml").write_text(
        yaml.safe_dump({"defaults": {"sglang": {"current": version}}})
    )
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "current", deployment_limits={})
    saved = saved_snapshot_config({"state_snapshot": {"path": str(snapshot)}})

    def size(roots):
        config = {
            **saved,
            "systems_paths": roots,
            "estimator_config": {**saved["estimator_config"], "state_snapshot": {"path": str(snapshot)}},
        }
        return materialize_aic_num_gpu_blocks(
            {"block_size": _BLOCK, "timing_model": {"type": "external", "provider": "aic", "config": config}}
        )["num_gpu_blocks"]

    assert size(["default"]) == size([str(learned_default_policy)])
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend="sglang", backend_version="current", systems_paths=["default"])
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK, "capacity": {"type": "default"}}
    )
    aliased = _replay(_alias_prediction(raw).model_dump(mode="json"))
    raw["engine"]["systems_paths"] = [str(learned_default_policy)]
    concrete = _replay(_alias_prediction(raw).model_dump(mode="json"))
    assert aliased.metrics["completed_requests"] == concrete.metrics["completed_requests"] == 8
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert aliased.metrics[metric] == concrete.metrics[metric]


@pytest.mark.parametrize("alias,version", [("current", "1.0"), ("previous", "0.9"), ("next", "2.0")])
def test_learned_companion_default_policy_alias(tmp_path, learned_default_policy, alias, version):
    from aisim.sweeper.forward_pass_estimator import prepare_snapshot_companion

    config = {
        "model": _synthetic_alias_model(tmp_path),
        "system": _SYSTEM,
        "backend": "vllm",
        "backend_version": alias,
        "worker_type": "decode",
        "systems_paths": ["default"],
        "estimation_mode": "fpm_learned",
        "estimator_config": {
            "fpm_learned": {
                "artifact_path": str(_frozen_forest(tmp_path / "decode.json", "decode")),
                "adaptation": "frozen",
            }
        },
    }
    resolved = prepare_snapshot_companion(config, "decode")
    assert resolved["backend_version"] == version
    assert resolved["systems_paths"] == ["default"]
    assert config["backend_version"] == alias
    perf = RustForwardPassPerfModel.best_available(resolved)
    try:
        assert perf.diagnostics()["provenance"]["config"]["backend_version"] == version
    finally:
        perf.close()


def test_learned_companion_default_policy_rejects_missing_alias(tmp_path, learned_default_policy):
    from aisim.sweeper.forward_pass_estimator import prepare_snapshot_companion

    (learned_default_policy / "query_versions.yaml").write_text(
        yaml.safe_dump({"defaults": {"vllm": {"current": "1.0"}}})
    )
    with pytest.raises(ValueError, match="cannot resolve.*previous.*decode role on h200_sxm"):
        prepare_snapshot_companion(
            {
                "model": _synthetic_alias_model(tmp_path),
                "system": _SYSTEM,
                "backend": "vllm",
                "backend_version": "previous",
                "worker_type": "decode",
                "systems_paths": ["default"],
                "estimation_mode": "fpm_learned",
                "estimator_config": {
                    "fpm_learned": {
                        "artifact_path": str(_frozen_forest(tmp_path / "decode.json", "decode")),
                        "adaptation": "frozen",
                    }
                },
            },
            "decode",
        )


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_learned_companion_explicit_default_matches_literal(tmp_path, learned_default_policy, command):
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "prefill", "1.0", backend="vllm")
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version="current")
    for worker in raw["engine"]["workers"].values():
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    raw["engine"]["workers"]["prefill"]["timing"] = {
        "systems_paths": [str(learned_default_policy)],
        "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
    }
    raw["engine"]["workers"]["decode"]["timing"] = {
        "systems_paths": ["default"],
        "estimation_mode": "fpm_learned",
        "estimator_config": {
            "fpm_learned": {
                "artifact_path": str(_frozen_forest(tmp_path / "decode.json", "decode")),
                "adaptation": "frozen",
            }
        },
    }

    def run(request):
        if command == "predict":
            return _replay(_alias_prediction(request).model_dump(mode="json")).metrics
        from aisim.sweeper.search import Sweeper

        # Materialize in this process so the synthetic default-root override
        # applies; the native replay workers consume the resolved config.
        smart = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(request))
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(smart)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.config["forward_pass_estimators"]["decode"]["config"]["backend_version"] == "1.0"
        return candidate.metrics

    aliased = run(raw)
    raw["engine"]["backend_version"] = "1.0"
    literal = run(raw)
    assert aliased["completed_requests"] == literal["completed_requests"] == 8
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert aliased[metric] == literal[metric]


@pytest.mark.parametrize("timing_type", ["fixed", "polynomial"])
@pytest.mark.parametrize("saved_as_alias", [False, True])
def test_snapshot_alias_sizes_default_custom_timing_capacity(tmp_path, timing_type, saved_as_alias):
    model = _synthetic_alias_model(tmp_path)
    saved = "previous" if saved_as_alias else "0.5.23"
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "decode", saved)
    policy = _policy_root(tmp_path / "capacity-policy", current="unused")
    (policy / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.23', previous: '0.5.21'}}\n")
    (policy / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    # Capacity can use config-only memory estimation; the alias policy is
    # deliberately older than the snapshot's independently selected policy.
    snapshot_policy = _policy_root(tmp_path / "snapshot-policy", current="unused")
    (snapshot_policy / "query_versions.yaml").write_text(
        "defaults: {sglang: {current: '0.5.24', previous: '0.5.23'}}\n"
    )
    raw = _planner_request(snapshot)
    raw["engine"].update(
        model=model,
        backend="sglang",
        backend_version="previous",
        systems_paths=[str(policy)],
        kv_transfer={"bandwidth_gb_per_second": 50},
    )
    raw["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [str(snapshot_policy)]
    prefill = raw["engine"]["workers"]["prefill"]
    prefill["timing"] = {"type": timing_type}
    if timing_type == "fixed":
        prefill["timing"].update(prefill_ms=1.0, decode_ms=1.0)
    aliased = _compile_alias_request(raw, "predict")
    raw["engine"]["backend_version"] = "0.5.23"
    literal = _compile_alias_request(raw, "predict")
    # Two layers * 16 KV heads * width 128 * K/V * BF16 = 16 KiB/token.
    assert aliased.prefill_engine_args["kv_transfer_bytes_per_token"] == 16384
    assert aliased.prefill_engine_args["num_gpu_blocks"] == literal.prefill_engine_args["num_gpu_blocks"] > 0
    assert aliased.backend_version == "0.5.23"
    assert literal.backend_version == "0.5.23"
    assert aliased.decode_engine_args["timing_model"]["config"]["backend_version"] == saved
    assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8


def test_sdk_snapshot_alias_accepts_singular_systems_path(tmp_path, monkeypatch):
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "decode", "0.19.0", backend="vllm")
    policy = _policy_root(tmp_path / "policy", current="0.19.0")
    ambient = _policy_root(tmp_path / "ambient", current="0.32.0")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(ambient))
    request = dict(
        model_name=model,
        hardware_sku=_SYSTEM,
        backend_version="current",
        deployment_mode=["disagg"],
        prefill_timing_model={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        role_estimator_controls={"decode": {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}},
    )
    singular = SearchSpace(**request, systems_path=str(policy))
    plural = SearchSpace(**request, systems_paths=[str(policy)])
    assert singular.backend_version == plural.backend_version == "0.19.0"
    assert singular.systems_paths == plural.systems_paths == [str(policy)]
    assert SearchSpace(**request, systems_path=str(policy), systems_paths=(str(policy),)).backend_version == "0.19.0"
    with pytest.raises(ValueError, match="systems_path conflicts"):
        SearchSpace(**request, systems_path=str(policy), systems_paths=[str(ambient)])


@pytest.mark.parametrize("with_snapshot", [False, True])
def test_sdk_normalizes_both_systems_path_spellings_before_comparing(tmp_path, monkeypatch, with_snapshot):
    model = _synthetic_alias_model(tmp_path)
    policy = _policy_root(tmp_path / "policy", current="0.19.0")
    request = dict(model_name=model, hardware_sku=_SYSTEM, backend=["vllm"], backend_version="current")
    if with_snapshot:
        snapshot = _synthetic_alias_snapshot(tmp_path, model, "decode", "0.19.0", backend="vllm")
        request.update(
            deployment_mode=["disagg"],
            prefill_timing_model={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            role_estimator_controls={"decode": {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}},
        )
    monkeypatch.chdir(tmp_path)
    space = SearchSpace(**request, systems_path="./policy", systems_paths=[str(policy)])
    assert space.systems_path == str(policy)
    assert space.systems_paths == [str(policy)]


@pytest.mark.parametrize("command", ["predict", "recommend", "runner"])
@pytest.mark.parametrize("fitted", ["snapshot", "artifact"])
@pytest.mark.parametrize("matching", [False, True])
def test_fitted_roles_compare_concrete_releases_without_rewriting_aliases(tmp_path, command, fitted, matching):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version="current")
    policies = {}
    for role in ("prefill", "decode"):
        version = "0.5.23" if role == "decode" and not matching else "0.5.21"
        policy = _policy_root(tmp_path / f"{role}-policy", current="unused")
        (policy / "query_versions.yaml").write_text(f"defaults: {{sglang: {{current: '{version}'}}}}\n")
        policies[role] = str(policy)
        if fitted == "snapshot":
            path = _synthetic_alias_snapshot(tmp_path, model, role, "current")
            timing = {"estimator_config": {"state_snapshot": {"path": str(path)}}}
        else:
            path = _frozen_forest(tmp_path / f"{role}-forest.json", role)
            timing = {
                "estimation_mode": "fpm_learned",
                "estimator_config": {"fpm_learned": {"artifact_path": str(path), "adaptation": "frozen"}},
            }
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={**timing, "systems_paths": [str(policy)]},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )

    def run():
        if command != "runner":
            return _compile_alias_request(raw, command)
        # Exercise the public Runner boundary independently of compiler checks.
        same = deepcopy(raw)
        same["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [policies["prefill"]]
        spec = prediction_to_replay_spec(_alias_prediction(same))
        deployment = spec.backend_deployment
        decode = deepcopy(deployment.decode_engine_args)
        decode["timing_model"]["config"]["systems_paths"] = [policies["decode"]]
        spec = replace(spec, backend_deployment=replace(deployment, decode_engine_args=decode))
        runner = EngineReplayRunnerFactory().create(0)
        try:
            result = runner.run(spec)
            assert result.metrics["completed_requests"] == 8
        finally:
            runner.close()

    if not matching:
        message = (
            r"decode timing_model.config.backend_version='0\.5\.23'.*BackendDeploymentSpec backend_version='0\.5\.21'"
            if fitted == "snapshot" and command == "runner"
            else r"backend versions.*prefill.*0\.5\.21.*decode.*0\.5\.23"
        )
        with pytest.raises(ValueError, match=message):
            run()
    else:
        compiled = run()
        if command == "predict":
            for args in (compiled.prefill_engine_args, compiled.decode_engine_args):
                assert args["timing_model"]["config"]["backend_version"] == "current"


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_afd_snapshot_alias_uses_explicit_default_root_despite_environment(tmp_path, monkeypatch, command):
    model = _synthetic_alias_model(tmp_path, moe=True)
    saved = "0.5.21"
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "prefill", saved, block_size=1)
    composed = default_systems_path()
    assert resolve_query_version(_SYSTEM, "sglang", "current", systems_paths=[composed]) == "0.5.23"
    policy = _policy_root(tmp_path / "policy", current="unused")
    (policy / "query_versions.yaml").write_text(f"defaults: {{sglang: {{current: '{saved}'}}}}\n")
    (policy / "data").symlink_to(Path(composed) / "data", target_is_directory=True)
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(policy))
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version="current")
    raw["engine"]["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        kv_cache={"block_size": 1},
        timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
    )
    raw["engine"]["workers"]["decode"] = {
        "type": "afd",
        "afd": {"tp_a": 1, "a_batch_size": 12, "num_microbatches": 3},
        "timing": {"systems_paths": [composed]},
    }
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 32
    if command == "predict":
        raw["engine"]["workers"]["decode"]["afd"].update(n_a_nodes=1, n_f_nodes=1)
    with pytest.raises(ValueError, match="backend versions.*AFD/snapshot"):
        _compile_alias_request(raw, command)
    # The matching explicit root still constructs and replays natively.
    raw["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [str(policy)]
    _compile_alias_request(raw, command)
    # Unset roots still follow normal native discovery (the environment here).
    del raw["engine"]["workers"]["decode"]["timing"]["systems_paths"]
    _compile_alias_request(raw, command)
    if command == "predict":
        runner = EngineReplayRunnerFactory().create(0)
        try:
            assert runner.run(prediction_to_replay_spec(_alias_prediction(raw))).metrics["completed_requests"] == 8
        finally:
            runner.close()


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_afd_snapshot_alias_checks_the_constructible_pool_roots(tmp_path, command):
    model = _synthetic_alias_model(tmp_path, moe=True)
    saved, current = "0.5.21", "0.5.23"
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "prefill", saved, block_size=1)
    snapshot_policy = _policy_root(tmp_path / "snapshot-policy", current="unused")
    (snapshot_policy / "query_versions.yaml").write_text(f"defaults: {{sglang: {{current: '{saved}'}}}}\n")
    incomplete = _policy_root(tmp_path / "incomplete", current="unused")
    (incomplete / "query_versions.yaml").write_text(f"defaults: {{sglang: {{current: '{saved}'}}}}\n")
    gemm = incomplete / "data" / _SYSTEM / "gemm" / "sglang" / saved
    gemm.parent.mkdir(parents=True)
    gemm.symlink_to(
        Path(default_systems_path()) / "data" / _SYSTEM / "gemm" / "sglang" / saved, target_is_directory=True
    )
    complete = _policy_root(tmp_path / "complete", current="unused")
    (complete / "query_versions.yaml").write_text(
        f"defaults: {{sglang: {{current: '{current}', previous: '{saved}'}}}}\n"
    )
    (complete / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version="current")
    raw["engine"]["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        kv_cache={"block_size": 1},
        timing={
            "systems_paths": [str(snapshot_policy)],
            "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
        },
    )
    raw["engine"]["workers"]["decode"] = {
        "type": "afd",
        "afd": {"n_a_nodes": 1, "n_f_nodes": 1, "tp_a": 1, "a_batch_size": 12, "num_microbatches": 3},
        "timing": {"systems_paths": [str(incomplete), str(complete)]},
    }
    if command == "predict":
        with pytest.raises(ValueError, match="backend versions resolve differently across AFD/snapshot roles"):
            _compile_alias_request(raw, command)
        raw["engine"]["backend_version"] = saved
        spec = prediction_to_replay_spec(_alias_prediction(raw))
        runner = EngineReplayRunnerFactory().create(0)
        try:
            assert runner.run(spec).metrics["completed_requests"] == 8
        finally:
            runner.close()
    else:
        raw["optimization"]["constraints"]["max_candidate_gpus"] = 32
        del raw["engine"]["workers"]["decode"]["afd"]["n_a_nodes"]
        del raw["engine"]["workers"]["decode"]["afd"]["n_f_nodes"]
        result = _planner_run(raw)
        assert result.counts.feasible == 0
        assert any("resolve differently across AFD" in record.reason for record in result.candidates)


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("matching", [True, False])
@pytest.mark.parametrize("saved_as_alias", [False, True])
def test_synthetic_snapshot_companion_validates_literal_learned_identity(tmp_path, command, matching, saved_as_alias):
    model = _synthetic_alias_model(tmp_path)
    saved = "0.5.23"
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "prefill", "current" if saved_as_alias else saved)
    policy = _policy_root(tmp_path / "snapshot-policy", current="unused")
    (policy / "query_versions.yaml").write_text(f"defaults: {{sglang: {{current: '{saved}'}}}}\n")
    companion_policy = _policy_root(tmp_path / "companion-policy", current="unused")
    companion_version = saved if matching else "0.5.21"
    (companion_policy / "query_versions.yaml").write_text(f"defaults: {{sglang: {{current: '{companion_version}'}}}}\n")
    artifact = _frozen_forest(tmp_path / "companion.json", "decode")
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version=saved)
    raw["engine"]["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
    )
    raw["engine"]["workers"]["decode"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={
            "systems_paths": [str(companion_policy)],
            "estimation_mode": "fpm_learned",
            "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
        },
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 4096}},
    )
    literal = _compile_alias_request(raw, "predict")
    config = dict(literal.decode_engine_args["timing_model"]["config"])
    bound = json.loads(artifact.read_text())
    bound["metadata"] = {"identity": RustForwardPassPerfModel.learned_identity(config)}
    artifact.write_text(json.dumps(bound))
    raw["engine"]["backend_version"] = "current"
    if not matching:
        with pytest.raises(ValueError, match="metadata.identity"):
            _compile_alias_request(raw, command)
        return
    compiled = _compile_alias_request(raw, command)
    assert compiled.backend_version == saved
    if command == "predict":
        perf = RustForwardPassPerfModel.best_available(compiled.decode_engine_args["timing_model"]["config"])
        try:
            assert perf.estimate_forward_pass_time_ms([_rank(0, 2, 256)]) == 5.0
        finally:
            perf.close()
    else:
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]


@pytest.mark.parametrize("alias", ["current", "previous", "next"])
@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_compiled_standalone_learned_identity_keeps_its_alias(tmp_path, alias, command):
    model = _synthetic_alias_model(tmp_path)
    artifact = _frozen_forest(tmp_path / "decode.json", "decode")
    policy = _policy_root(tmp_path / "policy", current="unused")
    (policy / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.23', previous: '0.5.21'}}\n")
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version="0.5.23", systems_paths=[str(policy)])
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 4096}
    raw["engine"]["workers"]["prefill"]["timing"] = {"type": "fixed", "prefill_ms": 3.0, "decode_ms": 3.0}
    raw["engine"]["workers"]["decode"]["timing"] = {
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
    }
    literal = _compile_alias_request(raw, "predict")
    config = {**literal.decode_engine_args["timing_model"]["config"], "backend_version": alias}
    bound = json.loads(artifact.read_text())
    bound["metadata"] = {"identity": RustForwardPassPerfModel.learned_identity(config)}
    artifact.write_text(json.dumps(bound))
    raw["engine"]["backend_version"] = alias
    compiled = _compile_alias_request(raw, command)
    assert compiled.backend_version == alias
    if command == "predict":
        restored = compiled.decode_engine_args["timing_model"]["config"]
        assert restored["backend_version"] == alias
        perf = RustForwardPassPerfModel.best_available(restored)
        try:
            # The authored one-leaf forest has a constant 5 ms baseline.
            assert perf.estimate_forward_pass_time_ms([_rank(0, 2, 256)]) == 5.0
        finally:
            perf.close()
        runner = EngineReplayRunnerFactory().create(0)
        try:
            spec = prediction_to_replay_spec(_alias_prediction(raw))
            assert runner.run(spec).metrics["completed_requests"] == 8
            # Preserving artifact identity must still reject a deployment
            # whose literal disagrees with that alias's hardware policy.
            conflicting = "0.5.23" if alias == "previous" else "0.5.21"
            wrong = replace(spec.backend_deployment, backend_version=conflicting)
            with pytest.raises(ValueError, match="backend.*conflicts"):
                runner.run(replace(spec, backend_deployment=wrong))
        finally:
            runner.close()
    else:
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]


@pytest.mark.parametrize("alias", ["current", "previous", "next"])
@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_snapshot_policy_rejects_alias_values(tmp_path, alias, command):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="vllm", backend_version="current")
    for role, worker in raw["engine"]["workers"].items():
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, "current", backend="vllm")
        policy = _policy_root(tmp_path / f"{role}-policy", current=alias)
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    with pytest.raises(ValueError, match="reserved identity"):
        _compile_alias_request(raw, command)


@pytest.mark.parametrize("alias", ["current", "previous", "next"])
@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_compilation_preserves_a_snapshot_saved_with_an_alias(tmp_path, alias, command):
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "decode", alias)
    raw = _planner_request(snapshot)
    raw["engine"].update(model=model, backend="sglang", backend_version=alias)
    raw["engine"]["workers"]["prefill"].update(
        timing={"type": "fixed", "prefill_ms": 3.0, "decode_ms": 3.0},
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 4096}},
    )
    compiled = _compile_alias_request(raw, command)
    release = "0.5.21" if alias == "previous" else "0.5.23"
    assert compiled.backend_version == release
    if command == "predict":
        config = compiled.decode_engine_args["timing_model"]["config"]
        assert config["backend_version"] == alias
        # Memory controls belong to the replay/capacity wrapper, not the
        # canonical timing constructor. Use its performance configuration.
        timing_config = {
            name: value
            for name, value in config.items()
            if name
            not in {
                "gpu_memory_utilization",
                "mem_fraction_static",
                "free_gpu_memory_fraction",
                "cuda_graph_reserved_bytes",
            }
        }
        perf = RustForwardPassPerfModel.best_available(timing_config)
        try:
            assert perf.estimate_forward_pass_time_ms([_rank(0, 2, 256)]) == 5.0
        finally:
            perf.close()
        runner = EngineReplayRunnerFactory().create(0)
        try:
            assert runner.run(prediction_to_replay_spec(_alias_prediction(raw))).metrics["completed_requests"] == 8
        finally:
            runner.close()
    else:
        restored = SearchSpace.model_validate(compiled.model_dump(mode="json"))
        assert restored.backend_version == release
        assert restored.snapshot_version_alias == alias
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("discovered", [False, True])
def test_afd_snapshot_alias_rejects_a_literal_replay_root_switch(tmp_path, monkeypatch, command, discovered):
    model = _synthetic_alias_model(tmp_path, moe=True)
    saved = "0.5.21"
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "prefill", saved, block_size=1)
    roots = []
    for name, current in (("earlier", "0.0.0"), ("selected", saved)):
        root = _policy_root(tmp_path / name, current="unused")
        (root / "query_versions.yaml").write_text(
            f"defaults: {{sglang: {{current: '{current}', previous: '{saved}'}}}}\n"
        )
        (root / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
        roots.append(str(root))
    raw = _planner_request(None)
    # The unavailable current at A is older than every possible donor, so
    # default shared-layer reuse cannot make it constructible. Its explicit
    # previous=0.5.21 remains available there for literal replay.
    raw["engine"].update(model=model, backend="sglang", backend_version="current")
    raw["engine"]["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        kv_cache={"block_size": 1},
        timing={"systems_paths": [roots[1]], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
    )
    raw["engine"]["workers"]["decode"] = {
        "type": "afd",
        "afd": {"tp_a": 1, "a_batch_size": 12, "num_microbatches": 3},
        "timing": {"systems_paths": roots},
    }
    if discovered:
        from aisim_core.sdk import perf_database

        monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", perf_database.explicit_systems_paths())
        perf_database.set_systems_paths(roots)
        del raw["engine"]["workers"]["decode"]["timing"]["systems_paths"]
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 32
    if command == "predict":
        raw["engine"]["workers"]["decode"]["afd"].update(n_a_nodes=1, n_f_nodes=1)
    with pytest.raises(ValueError, match="AFD.*root"):
        _compile_alias_request(raw, command)
    # An explicit common root binds both alias validation and literal replay.
    raw["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [roots[1]]
    _compile_alias_request(raw, command)
    if command == "predict":
        runner = EngineReplayRunnerFactory().create(0)
        try:
            assert runner.run(prediction_to_replay_spec(_alias_prediction(raw))).metrics["completed_requests"] == 8
        finally:
            runner.close()
    else:
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("matching", [True, False])
def test_mixed_snapshot_version_spellings_restore_each_identity(tmp_path, command, matching):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version="current")
    policy = _policy_root(tmp_path / "policy", current="1.0")
    for role, version in (("prefill", "current"), ("decode", "1.0" if matching else "2.0")):
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, version, backend="vllm")
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
    if not matching:
        with pytest.raises(ValueError, match="records|backend versions|engine-wide settings"):
            _compile_alias_request(raw, command)
        return
    _compile_alias_request(raw, command)
    if command == "recommend":
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        payload = result.selected_candidates[0].prediction_config
    else:
        payload = _alias_prediction(raw).model_dump(mode="json")
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(payload)).backend_deployment
    assert deployment.prefill_engine_args["timing_model"]["config"]["backend_version"] == "current"
    assert deployment.decode_engine_args["timing_model"]["config"]["backend_version"] == "1.0"
    assert _replay(payload).metrics["completed_requests"] == 8


@pytest.mark.parametrize("matching", [False, True])
def test_recommend_checks_identical_saved_aliases_under_every_role_policy(tmp_path, matching):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version="current")
    for role in ("prefill", "decode"):
        policy = _policy_root(tmp_path / f"{role}-policy", current="1.0" if role == "prefill" or matching else "2.0")
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, "current", backend="vllm")
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
    if not matching:
        with pytest.raises(ValueError, match="backend versions.*prefill.*1.0.*decode.*2.0"):
            _space(raw)
        return
    space = _compile_alias_request(raw, "recommend")
    assert space.requested_backend_version("vllm") == "1.0"
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    deployment = prediction_to_replay_spec(
        CorePredictionConfig.model_validate(candidate.prediction_config)
    ).backend_deployment
    for args in (deployment.prefill_engine_args, deployment.decode_engine_args):
        assert args["timing_model"]["config"]["backend_version"] == "current"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("alias", ["current", "previous", "next"])
@pytest.mark.parametrize("changed_role", ["prefill", "decode"])
def test_reloaded_search_revalidates_the_saved_alias_on_every_snapshot(tmp_path, alias, changed_role):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version=alias)
    policies = {}
    for role in ("prefill", "decode"):
        policy = _policy_root(tmp_path / f"{role}-policy", current="1.0", previous="1.0")
        policies[role] = policy
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, "1.0", backend="vllm")
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
    space = _compile_alias_request(raw, "recommend")
    saved = space.model_dump(mode="json")
    assert saved["backend_version"] == "1.0"
    assert saved["snapshot_version_alias"] == alias
    assert SearchSpace.model_validate(deepcopy(saved)).model_dump(mode="json") == saved

    # Only a role's external policy changes after saving. Its literal fitted
    # identity still agrees with the deployment, but the retained alias does
    # not. Reload must reject the same conflict as a fresh alias request.
    slot = "previous" if alias == "previous" else "current"
    (policies[changed_role] / "query_versions.yaml").write_text(
        yaml.safe_dump({"defaults": {"vllm": {"current": "1.0", "previous": "1.0", slot: "2.0"}}})
    )
    for load in (lambda: _space(raw), lambda: SearchSpace.model_validate(deepcopy(saved))):
        with pytest.raises(ValueError, match=rf"{alias}.*2.0.*{changed_role} snapshot records '1.0'"):
            load()

    # A caller who explicitly selected the literal has no saved alias policy
    # to revalidate; sizing and the fitted restoration keep the literal.
    saved.pop("snapshot_version_alias")
    literal = SearchSpace.model_validate(deepcopy(saved))
    assert literal.backend_version == "1.0"
    assert literal.snapshot_version_alias is None


@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("explicit", ["previous", " current ", "1.0", ["current"]])
def test_reloaded_search_rejects_explicit_version_conflicting_with_retained_alias(tmp_path, mapped, explicit):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version="current")
    policy = _policy_root(tmp_path / "policy", current="1.0", previous="0.9")
    for role in ("prefill", "decode"):
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, "1.0", backend="vllm")
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
    saved = _compile_alias_request(raw, "recommend").model_dump(mode="json")
    assert saved["backend_version"] == "1.0" and saved["snapshot_version_alias"] == "current"
    saved["backend_version"] = {"vllm": explicit} if mapped else explicit
    if explicit == "previous" or isinstance(explicit, list):
        with pytest.raises(ValidationError, match="backend_version"):
            SearchSpace.model_validate(saved)
    else:
        restored = SearchSpace.model_validate(saved)
        assert restored.backend_version == "1.0" and restored.snapshot_version_alias == "current"


def test_shared_g2_pool_uses_concrete_snapshot_release(tmp_path):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version="current")
    policy = _policy_root(tmp_path / "policy", current="1.0")
    for role, version in (("prefill", "current"), ("decode", "1.0")):
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, version, backend="vllm")
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
            kv_cache={
                "block_size": _BLOCK,
                "bytes_per_token": 131072,
                "host_offload": {"scope": "cluster_shared", "num_host_blocks": 4096},
            },
        )
    assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("companion", ["snapshot", "learned"])
def test_original_alias_is_checked_on_every_snapshot_and_companion(tmp_path, command, companion):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version="next")
    for role in ("prefill", "decode"):
        policy = _policy_root(tmp_path / f"{role}-policy", current="1.0")
        # `next` is fleet-wide within each policy root, including hardware
        # other than the deployed SKU. Only decode has a newer release.
        if role == "decode":
            (policy / "other.yaml").write_text("data_dir: data/other\n")
            newer = policy / "data" / "other" / "gemm" / "vllm" / "2.0"
            newer.mkdir(parents=True)
            (newer / "gemm.parquet").touch()
        if role == "prefill" or companion == "snapshot":
            snapshot = _synthetic_alias_snapshot(tmp_path, model, role, "current", backend="vllm")
            timing = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
        else:
            artifact = _frozen_forest(tmp_path / "decode.json", role)
            timing = {
                "estimation_mode": "fpm_learned",
                "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
            }
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={**timing, "systems_paths": [str(policy)]},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    if command == "predict" or companion == "snapshot":
        with pytest.raises(ValueError, match="decode|inconsistent backend versions"):
            _compile_alias_request(raw, command)
    else:
        result = _planner_run(raw)
        assert result.counts.feasible == 0
        assert any("backend versions" in record.reason for record in result.candidates)

    # The same fitted identities remain compatible under the original current
    # release; rejecting next must not reject their shared current control.
    raw["engine"]["backend_version"] = "current"
    _compile_alias_request(raw, command)


@pytest.mark.parametrize("consumer", ["agreement", "compiler", "replay"])
@pytest.mark.parametrize(
    "decode_system,decode_version",
    [("h200_sxm", "1.0"), ("b200_sxm", "1.0"), ("b200_sxm", "2.0"), ("b200_sxm", None)],
)
def test_rootless_learned_roles_compare_hardware_policies_without_operation_tables(
    tmp_path, monkeypatch, consumer, decode_system, decode_version
):
    from aisim.compiler import _pin_estimator_version_aliases
    from aisim.sweeper.forward_pass_estimator import require_agreed_estimator_versions

    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version="current")
    raw["engine"]["workers"]["decode"]["hardware"] = decode_system
    for role, worker in raw["engine"]["workers"].items():
        artifact = _frozen_forest(tmp_path / f"{role}.json", role)
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={
                "estimation_mode": "fpm_learned",
                "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
            },
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )

    # Hardware preflight has already run when the compiler compares the
    # validated artifacts. Exercise the supported rootless Core configuration.
    prediction = _alias_prediction(raw)
    spec = prediction_to_replay_spec(prediction)
    deployment = spec.backend_deployment
    updates, metadata = {}, deepcopy(deployment.performance_model_metadata)
    for role in ("prefill", "decode"):
        field = f"{role}_engine_args"
        args = deepcopy(getattr(deployment, field))
        config = args["timing_model"]["config"]
        config["systems_paths"] = []
        perf = RustForwardPassPerfModel.best_available(config)
        try:
            diagnostics = perf.diagnostics()
        finally:
            perf.close()
        assert diagnostics["readiness"] == "ready"
        assert diagnostics["provenance"]["config"]["systems_paths"] == []
        updates[field] = args
        metadata[role] = {**metadata[role], "config": config, "selection": diagnostics}
    spec = replace(spec, backend_deployment=replace(deployment, **updates, performance_model_metadata=metadata))
    if decode_system == "h200_sxm":

        def default_root():
            pytest.fail("same-system frozen artifacts must not load the default operation dataset")
    else:
        # A real policy with hardware-specific overrides, and no operation
        # tables. Identical authored aliases need not mean the same release.
        policy = _policy_root(tmp_path / "policy", current="1.0")
        shutil.copy(Path(default_systems_path()) / f"{decode_system}.yaml", policy)
        (policy / "query_versions.yaml").write_text(
            yaml.safe_dump(
                {
                    "defaults": {"sglang": {"current": "1.0"}},
                    "overrides": {decode_system: {"sglang": {"current": decode_version}}},
                }
            )
        )

        def default_root():
            pytest.fail("policy lookup must not compose the default operation dataset")

    monkeypatch.setattr("aisim_core.sdk.rust_engine_step._default_systems_root", default_root)
    monkeypatch.setattr("aisim_core.data.default_systems.default_systems_path", default_root)
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
    if decode_system != "h200_sxm":
        # Supply the synthetic policy as an SDK root. Unset roots use the
        # selected default dataset, rather than the packaged-spec directory.
        monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", [str(policy)])
    configs = spec.backend_deployment.performance_model_metadata
    if decode_version is None or decode_version == "2.0":
        message = (
            "cannot resolve.*current.*decode role on b200_sxm"
            if decode_version is None
            else "inconsistent backend versions.*prefill.*1.0.*decode.*2.0"
        )
        with pytest.raises(ValueError, match=message):
            if consumer == "agreement":
                require_agreed_estimator_versions({role: value["config"] for role, value in configs.items()})
            elif consumer == "compiler":
                _pin_estimator_version_aliases(spec.backend_deployment, prediction.engine)
            else:
                runner = EngineReplayRunnerFactory().create(0)
                try:
                    runner.run(spec)
                finally:
                    runner.close()
        return
    if consumer == "agreement":
        assert require_agreed_estimator_versions({role: value["config"] for role, value in configs.items()}) == (
            "current" if decode_system == "h200_sxm" else "1.0"
        )
    elif consumer == "compiler":
        spec = replace(
            spec, backend_deployment=_pin_estimator_version_aliases(spec.backend_deployment, prediction.engine)
        )
    assert spec.backend_deployment.backend_version == "current"
    for args in (spec.backend_deployment.prefill_engine_args, spec.backend_deployment.decode_engine_args):
        assert args["timing_model"]["config"]["backend_version"] == "current"
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("decode_version", ["previous", "unknown"])
def test_recommendation_replays_the_agreed_release_with_saved_role_spellings(tmp_path, decode_version):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"]["model"] = model
    for role, version in (("prefill", "current"), ("decode", decode_version)):
        policy = _policy_root(
            tmp_path / f"{role}-policy", current="1.0" if role == "prefill" else "2.0", previous="1.0"
        )
        if version == "unknown":
            (policy / "query_versions.yaml").unlink()
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, version, backend="vllm")
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.prediction_config["engine"]["backend_version"] == "1.0"
    deployment = prediction_to_replay_spec(
        CorePredictionConfig.model_validate(candidate.prediction_config)
    ).backend_deployment
    assert deployment.prefill_engine_args["timing_model"]["config"]["backend_version"] == "current"
    assert deployment.decode_engine_args["timing_model"]["config"]["backend_version"] == decode_version
    replayed = _replay(candidate.prediction_config)
    assert replayed.metrics["completed_requests"] == 8
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert replayed.metrics[metric] == candidate.metrics[metric]


def test_aggregated_snapshot_candidate_pins_release_and_keeps_timing_alias(tmp_path):
    model = _synthetic_alias_model(tmp_path)
    policy = _policy_root(tmp_path / "policy", current="1.0")
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "current", backend="vllm")
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, systems_paths=[str(policy)])
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["backend_version"] == "1.0"
    assert candidate.config["forward_pass_estimators"]["agg"]["config"]["backend_version"] == "current"
    assert candidate.prediction_config["engine"]["backend_version"] == "1.0"
    deployment = prediction_to_replay_spec(
        CorePredictionConfig.model_validate(candidate.prediction_config)
    ).backend_deployment
    assert deployment.backend_version == "1.0"
    assert deployment.agg_engine_args["timing_model"]["config"]["backend_version"] == "current"
    replayed = _replay(candidate.prediction_config)
    assert replayed.metrics["completed_requests"] == 8
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert replayed.metrics[metric] == candidate.metrics[metric]


@pytest.mark.parametrize("requested", [None, "current"])
def test_compiled_snapshot_release_cannot_drift_after_kv_transfer_sizing(tmp_path, requested):
    import pickle
    import subprocess
    import sys

    model = _synthetic_alias_model(tmp_path)
    policy = _policy_root(tmp_path / "policy", current="0.5.23")
    # This synthetic Gemma checkpoint changes KV layout across these releases.
    (policy / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.23'}}\n")
    raw = _planner_request(None)
    raw["engine"].update(
        model=model,
        backend="sglang",
        backend_version=requested,
        systems_paths=[str(policy)],
        kv_transfer={"bandwidth_gb_per_second": 50},
    )
    for role, worker in raw["engine"]["workers"].items():
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, "current")
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.backend_version == "0.5.23"
    # SGLang 0.5.23 uses two layers, 16 per-layer KV heads, width 128,
    # K+V and bfloat16; the older global geometry has only two KV heads.
    assert spec.backend_deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 2 * 16 * 128 * 2 * 2
    for role in ("prefill", "decode"):
        assert (
            getattr(spec.backend_deployment, f"{role}_engine_args")["timing_model"]["config"]["backend_version"]
            == "current"
        )
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()
    (policy / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.21'}}\n")
    # Replay the serialized spec in a fresh worker, without the compiler's
    # cached policy document or configuration objects.
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import pickle, sys
from aisim.runner import EngineReplayRunnerFactory
runner = EngineReplayRunnerFactory().create(0)
try:
    runner.run(pickle.loads(sys.stdin.buffer.read()))
finally:
    runner.close()
""",
        ],
        input=pickle.dumps(spec),
        capture_output=True,
        timeout=60,
    )
    assert child.returncode != 0
    error = child.stderr.decode()
    assert "0.5.21" in error and "conflicts" in error and "0.5.23" in error, error


def test_shared_g2_pool_rejects_distinct_rank_versions_without_deployment_version(tmp_path):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"]["model"] = model
    for role, version in (("prefill", "1.0"), ("decode", "2.0")):
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, version, backend="vllm")
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
            kv_cache={
                "block_size": _BLOCK,
                "bytes_per_token": 131072,
                "host_offload": {"scope": "cluster_shared", "num_host_blocks": 4096},
            },
        )
    prediction = _alias_prediction(raw)
    # Release agreement is required before constructing either participant,
    # even when a later shared-pool compatibility check would also reject it.
    message = "inconsistent backend versions.*prefill.*1.0.*decode.*2.0"
    with pytest.raises(ValueError, match=message):
        prediction_to_replay_spec(prediction)
    with pytest.raises(ValueError, match=message):
        _replay(prediction.model_dump(mode="json"))


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("mode", ["aggregated", "disaggregated"])
def test_snapshot_alias_policy_uses_deployed_hardware_for_unknown_system(tmp_path, command, mode):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None, mode=mode)
    raw["engine"].update(model=model, backend_version="current")
    policy = _policy_root(tmp_path / "policy", current="1.0")
    for role, worker in raw["engine"]["workers"].items():
        snapshot = _synthetic_alias_snapshot(
            tmp_path, model, role, "current", backend="vllm", system=_SYSTEM if role == "prefill" else "unknown"
        )
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
    _compile_alias_request(raw, command)
    if command == "recommend":
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        payload = result.selected_candidates[0].prediction_config
    else:
        payload = _alias_prediction(raw).model_dump(mode="json")
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(payload)).backend_deployment
    args = deployment.agg_engine_args if mode == "aggregated" else deployment.decode_engine_args
    assert args["timing_model"]["config"]["system"] == "unknown"
    assert args["timing_model"]["config"]["backend_version"] == "current"
    assert _replay(payload).metrics["completed_requests"] == 8


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_afd_companion_agrees_with_alias_saved_snapshot(tmp_path, command):
    raw, version = _snapshot_with_afd_companion(tmp_path)
    model = raw["engine"]["model"]
    # Replace the literal snapshot with an equivalent authored alias.
    path = tmp_path / "prefill-snapshot"
    shutil.rmtree(path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "prefill", "current")
    raw["engine"]["workers"]["prefill"]["timing"]["estimator_config"]["state_snapshot"]["path"] = str(snapshot)
    if command == "recommend":
        raw["engine"]["workers"]["decode"]["afd"].pop("n_a_nodes")
        raw["engine"]["workers"]["decode"]["afd"].pop("n_f_nodes")
        raw["optimization"]["constraints"]["max_candidate_gpus"] = 17
    _compile_alias_request(raw, command)
    if command == "recommend":
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        payload = result.selected_candidates[0].prediction_config
    else:
        payload = _alias_prediction(raw).model_dump(mode="json")
    assert _replay(payload).metrics["completed_requests"] == 8
    assert resolve_query_version(_SYSTEM, "sglang", "current") == version


def test_mixed_op_level_and_learned_recommendation_preserves_artifact_alias(tmp_path):
    model = _synthetic_alias_model(tmp_path, moe=True)
    version = resolve_query_version(_SYSTEM, "sglang", "current")
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version=version)
    for worker in raw["engine"]["workers"].values():
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            kv_cache={"block_size": 1, "capacity": {"type": "fixed", "blocks": 4096}},
        )
    artifact = _frozen_forest(tmp_path / "decode.json", "decode")
    raw["engine"]["workers"]["decode"]["timing"] = {
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
    }
    literal = _compile_alias_request(raw, "predict")
    config = {**literal.decode_engine_args["timing_model"]["config"], "backend_version": "current"}
    artifact_data = json.loads(artifact.read_text())
    artifact_data["metadata"] = {"identity": RustForwardPassPerfModel.learned_identity(config)}
    artifact.write_text(json.dumps(artifact_data))
    raw["engine"]["backend_version"] = "current"
    original = _replay(_alias_prediction(raw).model_dump(mode="json"))
    assert original.metrics["completed_requests"] == 8
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.prediction_config["engine"]["backend_version"] == "current"
    assert candidate.config["forward_pass_estimators"]["decode"]["config"]["backend_version"] == "current"
    replayed = _replay(candidate.prediction_config)
    assert replayed.metrics["completed_requests"] == 8
    assert replayed.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]
    assert replayed.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_explicit_literal_checks_every_alias_saved_snapshot(tmp_path, command):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version="1.0")
    policies = {}
    for role in ("prefill", "decode"):
        policy = _policy_root(tmp_path / f"{role}-policy", current="1.0" if role == "prefill" else "2.0")
        policies[role] = str(policy)
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, "current", backend="vllm")
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
    # Both fitted identities use the same saved spelling, but decode's policy
    # disagrees with the caller's literal. Reject it before candidate search.
    message = (
        "backend versions.*prefill.*1.0.*decode.*2.0"
        if command == "recommend"
        else "1.0.*1.0.*decode snapshot records 'current'"
    )
    with pytest.raises(ValueError, match=message):
        if command == "recommend":
            _space(raw)
        else:
            _compile_alias_request(raw, command)

    # Sharing prefill's policy makes the literal valid for both roles. Keep
    # their authored aliases in the timing models and exercise native replay.
    raw["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [policies["prefill"]]
    _compile_alias_request(raw, command)
    if command == "recommend":
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        payload = result.selected_candidates[0].prediction_config
    else:
        payload = _alias_prediction(raw).model_dump(mode="json")
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(payload)).backend_deployment
    assert deployment.backend_version == "1.0"
    for args in (deployment.prefill_engine_args, deployment.decode_engine_args):
        assert args["timing_model"]["config"]["backend_version"] == "current"
    assert _replay(payload).metrics["completed_requests"] == 8


@pytest.mark.parametrize("snapshot_timing", [False, True])
@pytest.mark.parametrize("mode", ["aggregated", "disaggregated"])
def test_cold_offline_explicit_default_is_not_composed_for_snapshot_timing(
    tmp_path, monkeypatch, snapshot_timing, mode
):
    from aisim_core.data.ensure import MissingDataError

    model = _synthetic_alias_model(tmp_path)
    roles = ("aggregated",) if mode == "aggregated" else ("prefill", "decode")
    snapshots = {role: _synthetic_alias_snapshot(tmp_path, model, role, "0.32.0") for role in roles}
    if mode == "disaggregated":
        # The selected hardware root is available independently of the uncached pin. The composed root is keyed by
        # the cache and the offline setting changed below, so hold it here: the test must not depend on a local
        # operation dataset in the environment.
        root = default_systems_path()
        monkeypatch.setattr("aisim_core.data.default_systems.default_systems_path", lambda: root)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cold-cache"))
    monkeypatch.setenv("AISIM_DATASET", "test/cold@" + "a" * 40)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.delenv("AISIM_DATA_LOCAL", raising=False)
    if mode == "aggregated":
        monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    raw = _planner_request(None, mode=mode)
    raw["engine"].update(model=model, backend="sglang", backend_version="0.32.0", systems_paths=["default"])
    for role in roles:
        worker = raw["engine"]["workers"][role]
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
        if snapshot_timing:
            worker["timing"] = {"estimator_config": {"state_snapshot": {"path": str(snapshots[role])}}}
    if snapshot_timing:
        compiled = prediction_to_replay_spec(_alias_prediction(raw)).backend_deployment
        for role in roles:
            args = getattr(compiled, "agg_engine_args" if role == "aggregated" else f"{role}_engine_args")
            assert args["timing_model"]["config"]["systems_paths"] == ["default"]
        assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8
    else:
        # Operation timing still resolves the required default data and fails
        # loudly when its uncached pin cannot be loaded offline.
        with pytest.raises(MissingDataError, match="offline"):
            prediction_to_replay_spec(_alias_prediction(raw))


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("default_token", ["default", "DEFAULT"])
def test_cold_offline_snapshot_inferred_capacity_uses_only_hardware(tmp_path, monkeypatch, packed, default_token):
    from aisim_core.sdk import memory

    model = _synthetic_alias_model(tmp_path)
    if packed:
        # A small local checkpoint exercises native packed timing without a
        # private model config or downloaded model metadata.
        path = Path(model) / "config.json"
        config = json.loads(path.read_text())
        config.update(architectures=["LlamaForCausalLM"], model_type="llama")
        path.write_text(json.dumps(config))
        perf = _native("aggregated", model=model, deployment_limits={})
        try:
            _calibrate(perf, "aggregated")
            snapshot = tmp_path / "packed"
            perf.save_state_snapshot(snapshot, include_perf_db=True)
            version = perf.diagnostics()["provenance"]["config"]["backend_version"]
        finally:
            perf.close()
        hardware = str(snapshot / "perf_db" / "systems")
    else:
        version = "0.32.0"
        snapshot = _synthetic_alias_snapshot(
            tmp_path, model, "aggregated", version, backend="vllm", deployment_limits={}
        )
        hardware = str(PACKAGED_SYSTEMS_DIR)

    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version=version, systems_paths=[default_token])
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK, "capacity": {"type": "default"}}
    )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    args = spec.backend_deployment.agg_engine_args
    assert args["timing_model"]["config"]["systems_paths"] == ["default"]
    # Direct replay specifications also accept the case-insensitive token.
    args["timing_model"]["config"]["systems_paths"] = [default_token]
    assert (args["timing_model"]["config"].get("deployment_limits") or {}).get("max_kv_tokens", "unknown") == "unknown"

    control_args = deepcopy(args)
    control_args["timing_model"]["config"]["systems_paths"] = [hardware]
    control = replace(spec, backend_deployment=replace(spec.backend_deployment, agg_engine_args=control_args))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cold-cache"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_systems_path",
        lambda: pytest.fail("snapshot capacity composed the default operation fleet"),
    )
    capacity_roots = []
    estimate = memory.estimate_num_gpu_blocks

    def record_hardware(*args, **kwargs):
        capacity_roots.append(kwargs.get("systems_path"))
        return estimate(*args, **kwargs)

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record_hardware)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        expected = runner.run(control)
        result = runner.run(spec)
    finally:
        runner.close()
    assert expected.metrics["completed_requests"] == result.metrics["completed_requests"] == 8
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert result.metrics[metric] == expected.metrics[metric]
    assert capacity_roots
    for roots in capacity_roots:
        assert (roots if isinstance(roots, list) else [roots]) == [hardware]
    assert not (tmp_path / "cold-cache").exists()


@pytest.mark.parametrize("capacity", ["fixed", "default"])
@pytest.mark.parametrize("requested", ["current", "1.0"])
@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_snapshot_explicit_default_policy_survives_compilation_and_capacity(
    tmp_path, learned_default_policy, capacity, requested, command, monkeypatch
):
    version = "1.0"
    if command == "recommend":
        # Replay workers spawn with the real fleet, so use its release in both
        # processes. The ambient hardware policy still maps current to 9.0.
        root = default_systems_path()
        version = resolve_query_version(_SYSTEM, "vllm", "current", systems_paths=[root])
        monkeypatch.setattr("aisim_core.data.default_systems.default_systems_path", lambda: root)
        (learned_default_policy / "query_versions.yaml").write_text(
            yaml.safe_dump({"defaults": {"vllm": {"current": version}}})
        )
        if requested == "1.0":
            requested = version
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version=requested, systems_paths=["default"])
    for role, saved_version in (("prefill", "current"), ("decode", version)):
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, saved_version, backend="vllm")
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": capacity}},
        )
        if capacity == "fixed":
            raw["engine"]["workers"][role]["kv_cache"]["capacity"]["blocks"] = 1024

    prediction = _alias_prediction(raw)
    if command == "recommend":
        from aisim.recommend import _candidate_prediction
        from aisim.sweeper.search import Sweeper

        # Keep the ambient policy override in the materializer's process.
        recommendation = CoreRecommendationConfig.model_validate(raw)
        smart = recommendation_to_sweeper(recommendation)
        result = Sweeper(
            runner_factory=EngineReplayRunnerFactory(),
            show_progress=False,
            prediction_config_factory=lambda sample, spec: _candidate_prediction(
                recommendation, sample, spec, adapter_sections={}
            ),
        ).run(smart)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.config["backend_version"] == version
        for role in ("prefill", "decode"):
            assert candidate.config["forward_pass_estimators"][role]["config"]["systems_paths"] == ["default"]
        replayed = _replay(candidate.prediction_config)
        assert replayed.metrics["completed_requests"] == 8
        for metric in ("mean_ttft_ms", "mean_tpot_ms"):
            assert replayed.metrics[metric] == candidate.metrics[metric]
        return
    spec = prediction_to_replay_spec(prediction)
    assert spec.backend_deployment.backend_version == "1.0"
    # The environment/SDK fleet maps current to 9.0. The explicit default
    # maps it to 1.0, independently of the snapshot's self-contained timings.
    runner = EngineReplayRunnerFactory().create(0)
    try:
        result = runner.run(spec)
    finally:
        runner.close()
    assert result.metrics["completed_requests"] == 8

    # Concrete policy roots are the control for the complete native replay.
    raw["engine"]["systems_paths"] = [str(learned_default_policy)]
    literal = _replay(_alias_prediction(raw).model_dump(mode="json"))
    for args in (spec.backend_deployment.prefill_engine_args, spec.backend_deployment.decode_engine_args):
        assert args["timing_model"]["config"]["systems_paths"] == ["default"]
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert result.metrics[metric] == pytest.approx(literal.metrics[metric])


@pytest.mark.parametrize("command,inferred", [("predict", False), ("predict", True), ("recommend", False)])
@pytest.mark.parametrize("alias_binding", [False, True])
@pytest.mark.parametrize(
    "requested,snapshot_binding",
    [(requested, saved) for requested in (None, "current", "0.5.23") for saved in ("current", "0.5.23")]
    + [("0.5.23", "unknown")],
)
def test_snapshot_companion_keeps_bound_spelling_and_validated_literal(
    tmp_path, command, requested, alias_binding, snapshot_binding, inferred
):
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "prefill", snapshot_binding)
    policy = _policy_root(tmp_path / "snapshot-policy", current="unused")
    # A literal snapshot/request needs no alias slot in the snapshot policy.
    snapshot_slots = {} if snapshot_binding == requested == "0.5.23" else {"current": "0.5.23"}
    (policy / "query_versions.yaml").write_text(yaml.safe_dump({"defaults": {"sglang": snapshot_slots}}))
    companion_policy = _policy_root(tmp_path / "companion-policy", current="unused")
    # A literal deployment must stay literal even when the companion's alias
    # points elsewhere; the saved snapshot still restores with `current`.
    companion_release = "0.5.23" if requested == "current" or alias_binding else "0.5.21"
    (companion_policy / "query_versions.yaml").write_text(f"defaults: {{sglang: {{current: '{companion_release}'}}}}\n")
    artifact = _frozen_forest(tmp_path / "companion.json", "decode")
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version=requested)
    for role in ("prefill", "decode"):
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    raw["engine"]["workers"]["prefill"]["timing"] = {
        "systems_paths": [str(policy)],
        "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
    }
    raw["engine"]["workers"]["decode"]["timing"] = {
        "systems_paths": [str(companion_policy)],
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
    }
    compiled = _compile_alias_request(raw, "predict")
    config = {**compiled.decode_engine_args["timing_model"]["config"], "backend_version": requested}
    bound = json.loads(artifact.read_text())
    binding = "current" if alias_binding else "0.5.23"
    bound["metadata"] = {"identity": RustForwardPassPerfModel.learned_identity({**config, "backend_version": binding})}
    artifact.write_text(json.dumps(bound))
    if inferred:
        raw["engine"]["workers"]["decode"]["kv_cache"]["capacity"] = {"type": "default"}
    compiled = _compile_alias_request(raw, command)
    assert compiled.backend_version == "0.5.23"
    if command == "predict":
        assert compiled.decode_engine_args["timing_model"]["config"]["backend_version"] == binding
        assert compiled.prefill_engine_args["timing_model"]["config"]["backend_version"] == snapshot_binding
        assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8
    else:
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.config["forward_pass_estimators"]["decode"]["config"]["backend_version"] == binding
        assert candidate.config["backend_version"] == "0.5.23"
        assert candidate.prediction_config["engine"]["backend_version"] == "0.5.23"
        deployment = prediction_to_replay_spec(
            CorePredictionConfig.model_validate(candidate.prediction_config)
        ).backend_deployment
        assert deployment.backend_version == "0.5.23"
        assert deployment.decode_engine_args["timing_model"]["config"]["backend_version"] == binding
        assert deployment.prefill_engine_args["timing_model"]["config"]["backend_version"] == snapshot_binding
        saved = json.loads(json.dumps(candidate.prediction_config))
        replayed = _replay(saved)
        assert replayed.metrics["completed_requests"] == 8
        for metric in ("mean_ttft_ms", "mean_tpot_ms"):
            assert replayed.metrics[metric] == candidate.metrics[metric]
    if alias_binding and requested == "0.5.23":
        # The literal may restore an alias-bound artifact only when that
        # artifact's policy denotes the same concrete deployment release.
        mismatched = _policy_root(tmp_path / "mismatched-policy", current="unused")
        (mismatched / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.21'}}\n")
        raw["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [str(mismatched)]
        if command == "predict":
            with pytest.raises(ValueError, match="learned companion binding"):
                _compile_alias_request(raw, command)
        else:
            rejected = _planner_run(raw)
            assert rejected.counts.feasible == 0
            assert any("learned companion binding" in record.reason for record in rejected.candidates)


@pytest.mark.parametrize("saved", ["current", "0.32.0"])
def test_recommend_snapshot_automatic_kv_geometry_uses_deployment_release(tmp_path, saved):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    policy = _policy_root(tmp_path / "hardware", current="unused")
    (policy / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.32.0'}}\n")
    raw["engine"].update(
        model=model,
        backend="sglang",
        systems_paths=[str(policy)],
        kv_transfer={"bandwidth_gb_per_second": 50},
    )
    for role in ("prefill", "decode"):
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, saved)
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    deployment = prediction_to_replay_spec(
        CorePredictionConfig.model_validate(candidate.prediction_config)
    ).backend_deployment
    # Two layers * 16 KV heads * width 128 * K/V * BF16 = 16 KiB/token.
    assert deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 16384
    assert candidate.config["backend_version"] == "0.32.0"
    assert candidate.config["forward_pass_estimators"]["prefill"]["config"]["backend_version"] == saved
    replayed = _replay(candidate.prediction_config)
    assert replayed.metrics["completed_requests"] == 8
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert replayed.metrics[metric] == candidate.metrics[metric]


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("metadata", [None, ["trainer-run-123"], "trainer-run-123", 123, True])
def test_snapshot_companion_accepts_free_form_artifact_metadata(tmp_path, command, metadata):
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "prefill", "0.32.0")
    artifact = _frozen_forest(tmp_path / "legacy.json", "decode")
    document = json.loads(artifact.read_text())
    document["metadata"] = metadata
    artifact.write_text(json.dumps(document))
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version="0.32.0")
    for worker in raw["engine"]["workers"].values():
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    raw["engine"]["workers"]["prefill"]["timing"] = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
    raw["engine"]["workers"]["decode"]["timing"] = {
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
    }
    _compile_alias_request(raw, command)
    if command == "recommend":
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        raw = result.selected_candidates[0].prediction_config
    else:
        raw = _alias_prediction(raw).model_dump(mode="json")
    assert _replay(raw).metrics["completed_requests"] == 8


def test_predict_replays_unknown_snapshot_at_the_known_roles_release(tmp_path):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="vllm", backend_version="previous")
    for role, version in (("prefill", "previous"), ("decode", "unknown")):
        policy = _policy_root(tmp_path / f"{role}-policy", current="0.32.0", previous="0.30.0")
        if role == "decode":
            (policy / "query_versions.yaml").unlink()
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, version, backend="vllm")
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.backend_version == "0.30.0"
    assert spec.backend_deployment.decode_engine_args["timing_model"]["config"]["backend_version"] == "unknown"
    replayed = _replay(_alias_prediction(raw).model_dump(mode="json"))
    assert replayed.metrics["completed_requests"] == 8
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    raw["engine"]["backend_version"] = "0.30.0"
    literal = _replay(_alias_prediction(raw).model_dump(mode="json"))
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert replayed.metrics[metric] == literal.metrics[metric]


@pytest.mark.parametrize("versions", [("0.30.0", "0.32.0"), ("0.30.0", "0.30.0"), ("current", "0.30.0")])
def test_omitted_deployment_version_checks_snapshot_releases(tmp_path, monkeypatch, versions):
    model = _synthetic_alias_model(tmp_path)
    policy = _policy_root(tmp_path / "policy", current="0.30.0")
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", [str(policy)])
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="vllm")
    assert "backend_version" not in raw["engine"]
    for role, version in zip(("prefill", "decode"), versions, strict=True):
        snapshot = _synthetic_alias_snapshot(tmp_path, model, role, version, backend="vllm")
        raw["engine"]["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    raw["engine"]["kv_transfer"] = {
        "bytes_per_token": 131072,
        "bandwidth_gb_per_second": 50,
    }
    if versions[1] == "0.32.0":
        with pytest.raises(ValueError, match="inconsistent backend versions.*prefill.*0.30.0.*decode.*0.32.0"):
            prediction_to_replay_spec(_alias_prediction(raw))
        return
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.backend_version == "0.30.0"
    for role, version in zip(("prefill", "decode"), versions, strict=True):
        assert (
            getattr(spec.backend_deployment, f"{role}_engine_args")["timing_model"]["config"]["backend_version"]
            == version
        )
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
        conflicting = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version="0.32.0"))
        with pytest.raises(ValueError, match="backend_version=.*conflicts with.*backend_version='0.32.0'"):
            runner.run(conflicting)
    finally:
        runner.close()


@pytest.mark.parametrize("unknown_role", ["prefill", "decode"])
@pytest.mark.parametrize("automatic_transfer", [False, True])
@pytest.mark.parametrize("host_cache", [False, True])
def test_unknown_snapshot_replays_with_an_alias_bound_learned_role(
    tmp_path, unknown_role, automatic_transfer, host_cache
):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="vllm", backend_version="current")
    for role, worker in raw["engine"]["workers"].items():
        policy = _policy_root(tmp_path / f"{role}-policy", current="1.0")
        if role == unknown_role:
            (policy / "query_versions.yaml").unlink()
            snapshot = _synthetic_alias_snapshot(tmp_path, model, role, "unknown", backend="vllm")
            timing = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
        else:
            timing = {
                "estimation_mode": "fpm_learned",
                "estimator_config": {
                    "fpm_learned": {
                        "artifact_path": str(_frozen_forest(tmp_path / f"{role}.json", role)),
                        "adaptation": "frozen",
                    }
                },
            }
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={**timing, "systems_paths": [str(policy)]},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    if host_cache:
        raw["engine"]["workers"][unknown_role]["kv_cache"].update(
            bytes_per_token="auto", host_offload={"scope": "dp_rank_local", "num_host_blocks": 4096}
        )
    if automatic_transfer:
        raw["engine"]["kv_transfer"] = {"bandwidth_gb_per_second": 50, "bytes_per_token": "auto"}
    expected = {role: "unknown" if role == unknown_role else "current" for role in ("prefill", "decode")}
    known_role = "decode" if unknown_role == "prefill" else "prefill"
    compiled = prediction_to_replay_spec(_alias_prediction(raw)).backend_deployment
    config = compiled.performance_model_metadata[known_role]["config"]
    artifact = tmp_path / f"{known_role}.json"
    bound = json.loads(artifact.read_text())
    bound["metadata"] = {"identity": RustForwardPassPerfModel.learned_identity(config)}
    artifact.write_text(json.dumps(bound))
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["backend_version"] == "1.0"
    assert candidate.prediction_config["engine"]["backend_version"] == "1.0"
    assert {
        role: estimator["config"]["backend_version"]
        for role, estimator in candidate.config["forward_pass_estimators"].items()
    } == expected
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.backend_version == "1.0"
    literal_spec = spec
    # Public ReplaySpecs may still carry the authored deployment alias. Resolve
    # it through the known role even when the unknown role materializes first.
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version="current"))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        literal = runner.run(literal_spec)
        replayed = runner.run(spec)
    finally:
        runner.close()
    assert replayed.metrics["completed_requests"] == 8
    for role, version in expected.items():
        assert (
            getattr(spec.backend_deployment, f"{role}_engine_args")["timing_model"]["config"]["backend_version"]
            == version
        )
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert replayed.metrics[metric] == literal.metrics[metric]


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_afd_default_token_uses_the_same_root_for_pool_probes_and_replay(tmp_path, monkeypatch, command):
    from aisim.runner import _materialize_engine_execution_spec

    raw, version = _snapshot_with_afd_companion(tmp_path)
    composed = default_systems_path()
    other = _policy_root(tmp_path / "environment", current="unrelated")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(other))
    raw["engine"]["workers"]["decode"]["timing"] = {"systems_paths": ["default"]}
    if command == "recommend":
        raw["optimization"]["constraints"]["max_candidate_gpus"] = 32
        raw["engine"]["workers"]["decode"]["afd"].pop("n_a_nodes")
        raw["engine"]["workers"]["decode"]["afd"].pop("n_f_nodes")
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        prediction = CorePredictionConfig.model_validate(candidate.prediction_config)
    else:
        prediction = _alias_prediction(raw)
    spec = prediction_to_replay_spec(prediction)
    assert spec.backend_deployment.backend_version == version
    wire = _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=False)
    assert wire["spec"]["engine"]["decode"]["rank"]["timing_model"]["config"]["estimator"]["systems_paths"] == [
        composed
    ]
    runner = EngineReplayRunnerFactory().create(0)
    try:
        replayed = runner.run(spec)
    finally:
        runner.close()
    assert replayed.metrics["completed_requests"] == 8
    literal = prediction.model_dump(mode="json")
    literal["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [composed]
    reference = _replay(literal)
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert replayed.metrics[metric] == reference.metrics[metric]


@pytest.mark.parametrize("saved_alias", [False, True])
def test_omitted_afd_version_uses_snapshot_release_instead_of_pool_default(tmp_path, saved_alias):
    raw, version = _snapshot_with_afd_companion(tmp_path, snapshot_version="current" if saved_alias else None)
    del raw["engine"]["backend_version"]
    pool = Path(raw["engine"]["systems_paths"][0])
    (pool / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.0.1'}}\n")
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.backend_version == version
    assert spec.backend_deployment.prefill_engine_args["timing_model"]["config"]["backend_version"] == (
        "current" if saved_alias else version
    )
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


def test_omitted_afd_version_rejects_unavailable_snapshot_release(tmp_path):
    raw, _ = _snapshot_with_afd_companion(tmp_path, snapshot_version="0.0.1")
    del raw["engine"]["backend_version"]
    # The pools can construct their current release, but cannot substitute it
    # for the known release of the snapshot that times prefill.
    with pytest.raises(ValueError, match="0.0.1"):
        prediction_to_replay_spec(_alias_prediction(raw))


def test_literal_afd_version_rejects_a_different_snapshot_release(tmp_path):
    raw, version = _snapshot_with_afd_companion(tmp_path, snapshot_version="0.5.21")
    raw["engine"]["backend_version"] = version
    with pytest.raises(ValueError, match="0.5.23.*prefill snapshot records '0.5.21'"):
        prediction_to_replay_spec(_alias_prediction(raw))


@pytest.mark.parametrize("flat_role", ["prefill", "decode"])
def test_replay_rootless_learned_alias_checks_a_flat_role_systems_path(tmp_path, monkeypatch, flat_role):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version="current")
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={
                "estimation_mode": "fpm_learned",
                "estimator_config": {
                    "fpm_learned": {
                        "artifact_path": str(_frozen_forest(tmp_path / f"{role}.json", role)),
                        "adaptation": "frozen",
                    }
                },
            },
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    deployment = spec.backend_deployment
    updates = {}
    for role in ("prefill", "decode"):
        args = deepcopy(getattr(deployment, f"{role}_engine_args"))
        args["timing_model"]["config"].pop("systems_paths", None)
        updates[f"{role}_engine_args"] = args
    policy = _policy_root(tmp_path / "flat-policy", current="unused")
    (policy / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.21'}}\n")
    updates[f"{flat_role}_engine_args"]["systems_path"] = str(policy)
    spec = replace(spec, backend_deployment=replace(deployment, **updates))
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        with pytest.raises(ValueError, match="inconsistent backend versions.*0.5.(21|23).*(21|23)"):
            runner.run(spec)
        # Matching policies preserve the immutable `current` artifact spelling
        # and reach the native replay consumer successfully.
        matching = _policy_root(tmp_path / "matching-policy", current="unused")
        (matching / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.23'}}\n")
        updates[f"{flat_role}_engine_args"]["systems_path"] = str(matching)
        spec = replace(spec, backend_deployment=replace(deployment, **updates))
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("unknown_role", ["prefill", "decode"])
@pytest.mark.parametrize("list_root", [False, True])
def test_replay_unknown_snapshot_uses_learned_companions_flat_release_policy(
    tmp_path, monkeypatch, unknown_role, list_root
):
    from aisim.runner import _materialize_engine_execution_spec

    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="vllm", backend_version="current")
    policy = _policy_root(tmp_path / "policy", current="1.0")
    known_role = "decode" if unknown_role == "prefill" else "prefill"
    for role, worker in raw["engine"]["workers"].items():
        if role == unknown_role:
            snapshot = _synthetic_alias_snapshot(tmp_path, model, role, "unknown", backend="vllm")
            timing = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
        else:
            timing = {
                "systems_paths": [str(policy)],
                "estimation_mode": "fpm_learned",
                "estimator_config": {
                    "fpm_learned": {
                        "artifact_path": str(_frozen_forest(tmp_path / f"{role}.json", role)),
                        "adaptation": "frozen",
                    }
                },
            }
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing=timing,
            kv_cache={
                "block_size": _BLOCK,
                "capacity": {"type": "fixed", "blocks": 1024},
                "bytes_per_token": 131072,
                "host_offload": {"scope": "cluster_shared", "num_host_blocks": 4096},
            },
        )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    deployment = spec.backend_deployment
    args = deepcopy(getattr(deployment, f"{known_role}_engine_args"))
    args["timing_model"]["config"].pop("systems_paths", None)
    empty = tmp_path / "empty"
    empty.mkdir()
    args["systems_path"] = [str(empty), str(policy)] if list_root else str(policy)
    # A public ReplaySpec can retain the deployment alias and put the learned
    # role's policy on the flat rank rather than in its immutable identity.
    spec = replace(
        spec,
        backend_deployment=replace(deployment, backend_version="current", **{f"{known_role}_engine_args": args}),
    )
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    before = deepcopy(spec.backend_deployment)
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    for role in ("prefill", "decode"):
        rank = wire["spec"]["engine"][role]["rank"]
        layout = json.loads(rank["native_host_offload"]["kv_layout_id"])
        assert layout["backend_version"] == "1.0"
        assert rank["timing_model"]["config"]["backend_version"] == ("unknown" if role == unknown_role else "current")
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()
    assert spec.backend_deployment == before


@pytest.mark.parametrize("default_root", [False, True])
def test_alias_snapshot_inferred_capacity_keeps_literal_release_in_both_estimators(
    tmp_path, monkeypatch, learned_default_policy, default_root
):
    from aisim_core.sdk import memory

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "current", backend="vllm", deployment_limits={})
    raw = _planner_request(snapshot, mode="aggregated")
    roots = ["default"] if default_root else [str(learned_default_policy)]
    raw["engine"].update(model=model, backend="vllm", backend_version="current", systems_paths=roots)
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK, "capacity": {"type": "default"}}
    )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cold"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_systems_path",
        lambda: pytest.fail("snapshot sizing composed operation tables"),
    )
    calls = []
    estimate = memory.estimate_num_gpu_blocks

    def record(*args, **kwargs):
        calls.append((kwargs["backend_version"], kwargs["systems_path"]))
        return estimate(*args, **kwargs)

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        result = runner.run(spec)
        control_dir = tmp_path / "literal-control"
        control_dir.mkdir()
        literal = _synthetic_alias_snapshot(
            control_dir, model, "aggregated", "1.0", backend="vllm", deployment_limits={}
        )
        control = deepcopy(raw)
        control["engine"]["workers"]["aggregated"]["timing"]["estimator_config"]["state_snapshot"]["path"] = str(
            literal
        )
        expected = runner.run(prediction_to_replay_spec(_alias_prediction(control)))
    finally:
        runner.close()
    assert result.metrics["completed_requests"] == expected.metrics["completed_requests"] == 8
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert result.metrics[metric] == expected.metrics[metric]
    assert len(calls) >= 2  # Python preflight and the native repeated estimate
    assert all(version == "1.0" for version, _ in calls)
    hardware = str(PACKAGED_SYSTEMS_DIR) if default_root else str(learned_default_policy)
    assert all((root if isinstance(root, list) else [root]) == [hardware] for _, root in calls)
    assert spec.backend_deployment.agg_engine_args["timing_model"]["config"]["backend_version"] == "current"
    assert not (tmp_path / "cold").exists()


@pytest.mark.parametrize("list_root", [False, True])
def test_snapshot_capacity_retains_flat_hardware_root(tmp_path, monkeypatch, list_root):
    from aisim.runner import _materialize_engine_execution_spec
    from aisim_core.sdk import memory

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "1.0", backend="vllm", deployment_limits={})
    policy = _policy_root(tmp_path / "small-hardware", current="1.0")
    hardware = yaml.safe_load((policy / "h200_sxm.yaml").read_text())
    hardware["gpu"]["mem_capacity"] //= 2
    (policy / "h200_sxm.yaml").write_text(yaml.safe_dump(hardware))
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version="1.0")
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK, "capacity": {"type": "default"}}
    )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    args = deepcopy(spec.backend_deployment.agg_engine_args)
    args["timing_model"]["config"].pop("systems_paths", None)
    empty = tmp_path / "empty"
    empty.mkdir()
    roots = [str(empty), str(policy)] if list_root else str(policy)
    args["systems_path"] = roots
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, agg_engine_args=args))
    calls = []
    estimate = memory.estimate_num_gpu_blocks

    def record(*args, **kwargs):
        calls.append(kwargs["systems_path"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    assert wire["spec"]["engine"]["rank"]["timing_model"]["config"]["systems_paths"] == [str(policy)]
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()
    assert calls and all((root if isinstance(root, list) else [root]) == [str(policy)] for root in calls)
    assert spec.backend_deployment.agg_engine_args["systems_path"] == roots


@pytest.mark.parametrize("tensor", [1, {"choices": [1, 2]}], ids=["requested-tp1", "missing-tp2"])
def test_multi_root_sweep_sizes_roles_with_external_fpm_files(tmp_path, monkeypatch, tensor):
    import hashlib

    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.sdk import models
    from aisim_core.sdk.config import ModelConfig
    from aisim_core.sdk.operations.fpm_forward import _CELL_MATCH_COLUMNS

    model_path = _synthetic_alias_model(tmp_path)
    config_path = Path(model_path) / "config.json"
    config = json.loads(config_path.read_text())
    config.update(architectures=["LlamaForCausalLM"], model_type="llama")
    config_path.write_text(json.dumps(config))
    model = models.get_model(model_path, ModelConfig(forward_model="fpm"), "vllm", backend_version="1.0")
    identity = dict(zip(_CELL_MATCH_COLUMNS, model.context_ops[0]._match_identity, strict=True))
    for name in ("tp", "pp", "dp", "moe_tp", "moe_ep", "cp"):
        identity[name] = int(identity[name])
    for name in ("enable_wideep", "enable_eplb"):
        identity[name] = identity[name] == "True"
    raw = _planner_request(None)
    raw["engine"].update(model=model_path, backend_version="current")
    if tensor != 1:
        # Sizing skips a shape that no peer can share the GPU budget with. Leave
        # room for a one-GPU peer so that the TP=2 shape without data is probed.
        raw["optimization"]["constraints"]["max_candidate_gpus"] = 3
    paths = {}
    for role, latency in (("prefill", 3.0), ("decode", 5.0)):
        policy = _policy_root(tmp_path / role, current="1.0")
        # Alias resolution requires a data-backed release, even though the
        # explicit FPM mode reads its timings from the external file below.
        gemm = policy / "data" / _SYSTEM / "gemm" / "vllm" / "1.0"
        gemm.mkdir(parents=True)
        pq.write_table(
            pa.Table.from_pylist([{"gemm_dtype": "bfloat16", "m": 1, "n": 8, "k": 8, "latency": 1.0}]),
            gemm / "gemm_perf.parquet",
        )
        empty = tmp_path / f"{role}-empty"
        empty.mkdir()
        parquet = tmp_path / f"{role}-external.parquet"
        rows = [
            identity
            | {
                "cell_id": role,
                "model_path": model_path,
                "system": _SYSTEM,
                "backend": "vllm",
                "backend_version": "1.0",
                "weight_quantization": identity["gemm_quant_mode"],
                "workload_kind": role,
                "batch_size": 1,
                "total_prefill_tokens": 128 if role == "prefill" else 0,
                "total_kv_read_tokens": 0 if role == "prefill" else 128,
                "partition_policy": "balanced_v1",
                "latency_ms": latency,
            }
        ]
        # Only TP=1 has data. Cover the four-lane replay's batches and
        # contexts; all synthetic cells retain the stated constant cost.
        rows = [
            {
                **rows[0],
                "cell_id": f"{role}-{tp}-{batch}-{kv}",
                "tp": tp,
                "batch_size": batch,
                "total_prefill_tokens": 128 * batch if role == "prefill" else 0,
                "total_kv_read_tokens": kv,
            }
            for tp in (1,)
            for batch in (1, 2, 3, 4)
            for kv in ((0,) if role == "prefill" else (0, 256 * batch))
        ]
        pq.write_table(pa.Table.from_pylist(rows), parquet)
        parquet.with_suffix(".metadata.json").write_text(
            json.dumps(
                {
                    "schema_name": "aic_fpm_forward_perf",
                    "schema_version": 6,
                    "coordinate_system": "iteration_totals_balanced_v1",
                    "measurement_policy": "dynamo_native_single_sample_v1",
                    "row_count": len(rows),
                    "parquet_sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(),
                    "system": _SYSTEM,
                    "backend": "vllm",
                    "backend_version": "1.0",
                }
            )
        )
        paths[role] = str(parquet)
        raw["engine"]["workers"][role].update(
            parallelism={**deepcopy(_DECODE_SHAPE), "tensor": tensor},
            timing={
                "systems_paths": [str(empty), str(policy)],
                "forward_model": "fpm",
                "estimation_mode": "fpm_interpolation",
                "fpm_parquet_path": str(parquet),
            },
        )
    probed = []
    resolve_shape = ForwardPassEstimatorResolver.resolve_shape

    def record_shape(self, backend, role, shape, block_size=None):
        probed.append(shape.tp)
        return resolve_shape(self, backend, role, shape, block_size)

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_shape", record_shape)
    [branch] = enumerate_branches(recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw)))
    assert all(config.prefill.shape.tp == config.decode.shape.tp == 1 for config in branch.parallel_configs)
    assert set(probed) == ({1} if tensor == 1 else {1, 2})
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    for role, path in paths.items():
        config = candidate.config["forward_pass_estimators"][role]["config"]
        assert config["estimator_config"]["fpm_interpolation"]["fpm_parquet_path"] == path
        assert config["backend_version"] == "1.0"
        perf = RustForwardPassPerfModel.best_available(config)
        try:
            # The authored TP=1 cells are 3 ms prefill and 5 ms decode.
            rank = _rank(128, 0, 0) if role == "prefill" else _rank(0, 1, 128)
            assert perf.estimate_forward_pass_time_ms([rank]) == (3.0 if role == "prefill" else 5.0)
        finally:
            perf.close()
    replayed = _replay(candidate.prediction_config)
    assert replayed.metrics["completed_requests"] == candidate.metrics["completed_requests"] == 8
    if tensor == 1:
        # Exercise legacy Runner inputs directly, before compiler migration.
        # Both ordered roots and a redundant singular root are supported by
        # AIC lowering. The alias must replay like its concrete release even
        # when the external parquet path is authored on the rank.
        spec = prediction_to_replay_spec(_alias_prediction(raw))
        runner = EngineReplayRunnerFactory().create(0)
        try:
            for singular_root in (False, True):
                overrides = {}
                for role in ("prefill", "decode"):
                    args = deepcopy(getattr(spec.backend_deployment, f"{role}_engine_args"))
                    config = args["timing_model"]["config"]
                    for field in (
                        "backend_version",
                        "estimation_mode",
                        "estimator_config",
                        "gpu_memory_utilization",
                        "cuda_graph_reserved_bytes",
                    ):
                        config.pop(field, None)
                    config["forward_model"] = "fpm"
                    config["systems_paths"] = [str(tmp_path / f"{role}-empty"), str(tmp_path / role)]
                    if singular_root:
                        config["systems_path"] = "default"
                    args["aic_fpm_parquet_path"] = paths[role]
                    overrides[f"{role}_engine_args"] = args
                original = deepcopy(overrides)
                reports = []
                for version in ("1.0", "current"):
                    report = runner.run(
                        replace(
                            spec,
                            backend_deployment=replace(spec.backend_deployment, backend_version=version, **overrides),
                        )
                    )
                    assert report.metrics["completed_requests"] == 8
                    reports.append(report)
                for metric in ("mean_ttft_ms", "mean_tpot_ms"):
                    assert reports[1].metrics[metric] == reports[0].metrics[metric]
                assert overrides == original
        finally:
            runner.close()
        raw["engine"]["backend_version"] = "1.0"
        [literal] = _planner_run(raw).selected_candidates
        assert literal.metrics["completed_requests"] == 8
        for metric in ("mean_ttft_ms", "mean_tpot_ms"):
            assert candidate.metrics[metric] == replayed.metrics[metric] == literal.metrics[metric]


@pytest.mark.parametrize("roots", [None, ["default"], "unpacked"])
@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_literal_disagg_snapshots_ignore_uncached_operation_pin(tmp_path, monkeypatch, roots, command):
    model = _synthetic_alias_model(tmp_path)
    native = roots == "unpacked"
    version = "1.0"
    if native:
        config_path = Path(model) / "config.json"
        config = json.loads(config_path.read_text())
        config.update(architectures=["LlamaForCausalLM"], model_type="llama")
        config_path.write_text(json.dumps(config))
        roots = [default_systems_path()]
        version = resolve_query_version(_SYSTEM, "vllm", "current", systems_paths=roots)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="vllm", backend_version=version, systems_paths=roots)
    for role, worker in raw["engine"]["workers"].items():
        if native:
            perf = _native(role, model=model, systems_paths=tuple(roots), backend_version=version)
            snapshot = tmp_path / f"{role}-unpacked"
            try:
                _calibrate(perf, role)
                perf.save_state_snapshot(snapshot, include_perf_db=False)
            finally:
                perf.close()
        else:
            snapshot = _synthetic_alias_snapshot(tmp_path, model, role, version, backend="vllm")
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    monkeypatch.setenv("AISIM_DATASET", "test/uncached@" + "a" * 40)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cold"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.delenv("AISIM_DATA_LOCAL", raising=False)
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_systems_path",
        lambda: pytest.fail("literal snapshot preflight composed operation tables"),
    )
    if command == "recommend":
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        payload = result.selected_candidates[0].prediction_config
    else:
        payload = _alias_prediction(raw).model_dump(mode="json")
    assert _replay(payload).metrics["completed_requests"] == 8
    assert not (tmp_path / "cold").exists()


@pytest.mark.parametrize("default_first", [False, True])
def test_mixed_snapshot_policy_roots_do_not_compose_default_tables(
    tmp_path, monkeypatch, learned_default_policy, default_first
):
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "current", backend="vllm")
    custom = _policy_root(tmp_path / "custom-policy", current="2.0")
    roots = ["default", str(custom)] if default_first else [str(custom), "default"]
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version="current", systems_paths=roots)
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
    )
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_systems_path",
        lambda: pytest.fail("mixed snapshot policy composed operation tables"),
    )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.backend_version == ("1.0" if default_first else "2.0")
    assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8


@pytest.mark.parametrize("packed", [False, True])
def test_snapshot_capacity_searches_ordered_hardware_roots(tmp_path, packed):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    model = _synthetic_alias_model(tmp_path)
    if packed:
        path = Path(model) / "config.json"
        config = json.loads(path.read_text())
        config.update(architectures=["LlamaForCausalLM"], model_type="llama")
        path.write_text(json.dumps(config))
        perf = _native("aggregated", model=model, deployment_limits={})
        try:
            snapshot = tmp_path / "packed"
            perf.save_state_snapshot(snapshot, include_perf_db=True)
        finally:
            perf.close()
    else:
        snapshot = _synthetic_alias_snapshot(
            tmp_path, model, "aggregated", "0.32.0", backend="vllm", deployment_limits={}
        )
    saved = _snapshot_config(snapshot)
    policy = tmp_path / "policy-only"
    policy.mkdir()
    shutil.copy(PACKAGED_SYSTEMS_DIR / "query_versions.yaml", policy)
    hardware = tmp_path / "hardware"
    hardware.mkdir()
    shutil.copy(PACKAGED_SYSTEMS_DIR / f"{_SYSTEM}.yaml", hardware)

    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version=saved["backend_version"])
    worker = raw["engine"]["workers"]["aggregated"]
    worker.update(parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK})
    capacities, results = [], []
    for roots in ([str(hardware)], [str(policy), str(hardware)]):
        raw["engine"]["systems_paths"] = roots
        spec = prediction_to_replay_spec(_alias_prediction(raw))
        capacities.append(materialize_aic_num_gpu_blocks(spec.backend_deployment.agg_engine_args)["num_gpu_blocks"])
        runner = EngineReplayRunnerFactory().create(0)
        try:
            results.append(runner.run(spec).metrics)
        finally:
            runner.close()
    assert capacities[0] == capacities[1] > 0
    assert [result["completed_requests"] for result in results] == [8, 8]
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert results[0][metric] == results[1][metric]


def test_snapshot_capacity_unset_roots_use_first_sdk_hardware(tmp_path, monkeypatch):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim_core.sdk import perf_database

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "0.32.0", backend="vllm", deployment_limits={})
    first = _policy_root(tmp_path / "first", current="0.32.0")
    later = _policy_root(tmp_path / "later", current="0.32.0")
    hardware_path = first / f"{_SYSTEM}.yaml"
    hardware = yaml.safe_load(hardware_path.read_text())
    hardware["gpu"]["mem_capacity"] //= 2
    hardware_path.write_text(yaml.safe_dump(hardware))
    # Only the later root has real timing tables. Memory's database discovery
    # would otherwise select it even though the first hardware definition wins.
    (later / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    perf_database.set_systems_paths([str(first), str(later)])
    monkeypatch.setattr(perf_database, "_default_systems_path", lambda: pytest.fail("opened operation dataset"))
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version="0.32.0", systems_paths=[str(first)])
    raw["engine"]["workers"]["aggregated"].update(parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK})
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    capacities = []
    for roots in ([str(first)], None, [str(first), str(later)], [str(later)]):
        # The external timing API accepts a complete Core request with unset
        # roots. Core normalization in materialize_aic_num_gpu_blocks validates
        # this request before sizing; the unified compiler can pin roots earlier.
        args = deepcopy(spec.backend_deployment.agg_engine_args)
        args.pop("systems_path", None)
        if roots is None:
            args["timing_model"]["config"].pop("systems_paths", None)
        else:
            args["timing_model"]["config"]["systems_paths"] = roots
        capacities.append(materialize_aic_num_gpu_blocks(args)["num_gpu_blocks"])
    assert capacities[0] == capacities[1] == capacities[2] > 0
    assert capacities[3] > capacities[0]


def test_unknown_saved_snapshot_identity_does_not_resolve_policy(tmp_path):
    from aisim.sweeper.state_snapshot import resolve_snapshot_version

    (tmp_path / "query_versions.yaml").write_text("defaults: {vllm: {current: unknown}}\n")
    assert (
        resolve_snapshot_version(
            "current", "unknown", system=_SYSTEM, backend="vllm", roots=[str(tmp_path)], role="decode"
        )
        == "current"
    )


def test_heterogeneous_fixed_recommendation_keeps_the_authored_alias(tmp_path):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(
        model=model, backend="vllm", backend_version="current", systems_paths=[str(PACKAGED_SYSTEMS_DIR)]
    )
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            hardware=_SYSTEM if role == "prefill" else "b200_sxm",
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    aliased = _planner_run(raw)
    raw["engine"]["backend_version"] = "0.32.0"
    literal = _planner_run(raw)
    assert aliased.counts.feasible == literal.counts.feasible == 1
    [candidate], [reference] = aliased.selected_candidates, literal.selected_candidates
    assert candidate.prediction_config["engine"]["backend_version"] == "current"
    assert candidate.metrics["completed_requests"] == reference.metrics["completed_requests"] == 8
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert candidate.metrics[metric] == reference.metrics[metric]


@pytest.mark.parametrize("retained_policy", [False, True])
def test_rootless_heterogeneous_learned_replay_needs_no_raw_catalog(tmp_path, monkeypatch, retained_policy):
    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version="current")
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            hardware=_SYSTEM if role == "prefill" else "b200_sxm",
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={
                "estimation_mode": "fpm_learned",
                "estimator_config": {
                    "fpm_learned": {
                        "artifact_path": str(_frozen_forest(tmp_path / f"{role}.json", role)),
                        "adaptation": "frozen",
                    }
                },
            },
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    updates = {}
    for role in ("prefill", "decode"):
        args = deepcopy(getattr(spec.backend_deployment, f"{role}_engine_args"))
        args["timing_model"]["config"]["systems_paths"] = []
        updates[f"{role}_engine_args"] = args
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, **updates))
    monkeypatch.setattr("aisim_core.sdk.perf_database._SYSTEMS_PATHS", None)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    if not retained_policy:
        monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
        monkeypatch.delenv("AISIM_OP_LATENCY_DATASET", raising=False)
        monkeypatch.setattr("aisim_core.data.default_systems._resolved", {})
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_backend_version",
        lambda *a, **k: pytest.fail("rootless learned replay read the raw dataset catalog"),
    )
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_systems_path",
        lambda: pytest.fail("rootless learned replay composed operation tables"),
    )
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("plural", [False, True])
def test_nested_snapshot_hardware_preserves_singular_root(tmp_path, plural):
    from aisim.runner import _materialize_engine_execution_spec

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "0.32.0", backend="vllm", deployment_limits={})
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version="0.32.0")
    raw["engine"]["workers"]["aggregated"].update(parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK})
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    original = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=False)
    rank = deepcopy(original["spec"]["engine"]["rank"])
    rank["timing_model"]["config"].pop("systems_paths", None)
    rank.pop("num_gpu_blocks", None)
    hardware = tmp_path / "hardware"
    hardware.mkdir()
    shutil.copy(PACKAGED_SYSTEMS_DIR / f"{_SYSTEM}.yaml", hardware)
    rank["systems_path"] = str(hardware)
    if plural:
        rank["timing_model"]["config"]["systems_paths"] = [str(PACKAGED_SYSTEMS_DIR)]
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, agg_engine_args={"rank": rank}))
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=False)
    assert wire["spec"]["engine"]["rank"]["timing_model"]["config"]["systems_paths"] == [
        str(PACKAGED_SYSTEMS_DIR if plural else hardware)
    ]
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


def test_replay_packed_role_uses_hardware_only_alias_policy(tmp_path):
    model = _synthetic_alias_model(tmp_path)
    path = Path(model) / "config.json"
    config = json.loads(path.read_text())
    config.update(architectures=["LlamaForCausalLM"], model_type="llama")
    path.write_text(json.dumps(config))
    perf = _native("decode", model=model, deployment_limits={})
    try:
        packed = tmp_path / "packed"
        perf.save_state_snapshot(packed, include_perf_db=True)
        version = perf.diagnostics()["provenance"]["config"]["backend_version"]
    finally:
        perf.close()
    unknown = _synthetic_alias_snapshot(tmp_path, model, "prefill", "unknown", backend="vllm")
    policy = _policy_root(tmp_path / "hardware-only", current=version)
    raw = _planner_request(packed)
    raw["engine"].update(model=model, backend="vllm", backend_version="current", systems_paths=[str(policy)])
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"estimator_config": {"state_snapshot": {"path": str(unknown if role == "prefill" else packed)}}},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8


@pytest.mark.parametrize("alias", [False, True])
@pytest.mark.parametrize("include_default", [False, True])
def test_packed_snapshot_capacity_uses_requested_memory(tmp_path, monkeypatch, alias, include_default):
    from aisim.runner import _materialize_engine_execution_spec
    from aisim_core.sdk import memory

    model = _synthetic_alias_model(tmp_path)
    path = Path(model) / "config.json"
    config = json.loads(path.read_text())
    config.update(architectures=["LlamaForCausalLM"], model_type="llama")
    path.write_text(json.dumps(config))
    perf = _native("aggregated", model=model, deployment_limits={})
    snapshot = tmp_path / "packed"
    try:
        observations = []
        for index in range(1, 13):
            for args in ((1, 128 * index, 0, 0), (0, 0, index, 256 * index), (1, 128, index, 256 * index)):
                rank = _scheduled(*args)
                rank["wall_time"] = perf.estimate_forward_pass_time_ms([rank]) * _SLOWER / 1000
                observations.append([rank])
        perf.tune_with_fpms(observations)
        perf.save_state_snapshot(snapshot, include_perf_db=True)
        version = perf.diagnostics()["provenance"]["config"]["backend_version"]
    finally:
        perf.close()
    hardware = _policy_root(tmp_path / "half-memory", current=version)
    spec_path = hardware / f"{_SYSTEM}.yaml"
    system = yaml.safe_load(spec_path.read_text())
    system["gpu"]["mem_capacity"] //= 2
    spec_path.write_text(yaml.safe_dump(system))
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(
        model=model,
        backend="vllm",
        backend_version="current" if alias else version,
        systems_paths=[str(hardware), *(["default"] if include_default else [])],
    )
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK, "capacity": {"type": "default"}}
    )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    capacities = []
    estimate = memory.estimate_num_gpu_blocks

    def record(*args, **kwargs):
        blocks = estimate(*args, **kwargs)
        capacities.append((kwargs.get("systems_path"), blocks))
        return blocks

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    expected = wire["spec"]["engine"]["rank"]["num_gpu_blocks"]
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()
    recommended = _planner_run(raw)
    assert recommended.counts.feasible == 1
    [candidate] = recommended.selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    assert (
        candidate.config["forward_pass_estimators"]["agg"]["config"]["systems_paths"] == raw["engine"]["systems_paths"]
    )
    exported = prediction_to_replay_spec(_alias_prediction(candidate.prediction_config))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(exported).metrics["completed_requests"] == 8
    finally:
        runner.close()
    assert len(capacities) >= 3  # Python lowering and native reconstruction both sized the rank.
    assert all(blocks == expected for _, blocks in capacities)
    # The explicit default can still supply runtime metadata from the packed
    # root. Every sizing path must keep the hardware override first.
    expected_roots = [str(hardware), *([str(snapshot / "perf_db" / "systems")] if include_default else [])]
    assert all((root if isinstance(root, list) else [root]) == expected_roots for root, _ in capacities), capacities


def test_rootless_snapshot_capacity_does_not_author_hardware_policy(tmp_path, monkeypatch, learned_default_policy):
    from aisim.capacity import materialize_aic_num_gpu_blocks

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "current", backend="vllm", deployment_limits={})
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version="current", systems_paths=["default"])
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK, "capacity": {"type": "default"}}
    )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    args = deepcopy(spec.backend_deployment.agg_engine_args)
    args["timing_model"]["config"].pop("systems_paths", None)
    hardware = _policy_root(tmp_path / "hardware-policy", current="2.0")
    monkeypatch.setattr("aisim_core.sdk.rust_engine_step._snapshot_hardware_systems_paths", lambda _: [str(hardware)])
    lowered = materialize_aic_num_gpu_blocks(args, deployment_backend_version="1.0")
    assert lowered["num_gpu_blocks"] > 0
    assert lowered["timing_model"]["config"]["systems_paths"] == []
    assert lowered["timing_model"]["config"]["backend_version"] == "current"


@pytest.mark.parametrize("inferred", [False, True])
def test_ordinary_disagg_capacity_uses_canonical_selected_policy(tmp_path, inferred):
    model = _synthetic_alias_model(tmp_path)
    path = Path(model) / "config.json"
    config = json.loads(path.read_text())
    config.update(architectures=["LlamaForCausalLM"], model_type="llama")
    path.write_text(json.dumps(config))
    incomplete = _policy_root(tmp_path / "incomplete", current="0.30.0")
    complete = _policy_root(tmp_path / "complete", current="0.32.0")
    data = Path(default_systems_path()) / "data"
    gemm = incomplete / "data" / _SYSTEM / "gemm" / "vllm" / "0.30.0"
    gemm.parent.mkdir(parents=True)
    gemm.symlink_to(data / _SYSTEM / "gemm" / "vllm" / "0.30.0", target_is_directory=True)
    (complete / "data").symlink_to(data, target_is_directory=True)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="vllm", backend_version="current")
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(incomplete), str(complete)] if role == "prefill" else [str(complete)]},
            kv_cache={
                "block_size": _BLOCK,
                "capacity": {"type": "default"} if inferred else {"type": "fixed", "blocks": 1024},
            },
        )
    aliased = _planner_run(raw)
    raw["engine"]["backend_version"] = "0.32.0"
    literal = _planner_run(raw)
    assert aliased.counts.feasible == literal.counts.feasible == 1, [record.reason for record in aliased.candidates]
    [candidate], [control] = aliased.selected_candidates, literal.selected_candidates
    assert candidate.metrics["completed_requests"] == control.metrics["completed_requests"] == 8
    for estimator in candidate.config["forward_pass_estimators"].values():
        assert estimator["config"]["backend_version"] == "0.32.0"
        assert estimator["config"]["systems_paths"] == [str(complete)]


@pytest.mark.parametrize("explicit", [False, True])
def test_unknown_snapshot_inherits_release_from_ordinary_companion(tmp_path, explicit):
    model = _synthetic_alias_model(tmp_path)
    path = Path(model) / "config.json"
    config = json.loads(path.read_text())
    config.update(architectures=["LlamaForCausalLM"], model_type="llama")
    path.write_text(json.dumps(config))
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "prefill", "unknown", backend="vllm")
    snapshot_policy = _policy_root(tmp_path / "snapshot-policy", current="0.32.0")
    ordinary_policy = _policy_root(tmp_path / "ordinary-policy", current="0.32.0", previous="0.30.0")
    (ordinary_policy / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    raw = _planner_request(snapshot)
    raw["engine"].update(model=model, backend="vllm", backend_version="previous")
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(snapshot_policy if role == "prefill" else ordinary_policy)]},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    raw["engine"]["workers"]["prefill"]["timing"]["estimator_config"] = {"state_snapshot": {"path": str(snapshot)}}
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    args = deepcopy(spec.backend_deployment.decode_engine_args)
    identity = args["timing_model"]["config"]
    if explicit:
        identity.pop("backend_version", None)
    else:
        args.pop("timing_model")
        args.update(aic_model_path=model, aic_system=_SYSTEM, systems_path=str(ordinary_policy))
    deployment = replace(spec.backend_deployment, backend_version="previous", decode_engine_args=args)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(replace(spec, backend_deployment=deployment)).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("unknown_role", ["prefill", "decode"])
@pytest.mark.parametrize("requested", ["previous", "current"])
@pytest.mark.parametrize("capacity_form", ["flat", "nested", "inferred"])
def test_replay_unknown_snapshot_uses_companions_canonical_root(
    tmp_path, monkeypatch, unknown_role, requested, capacity_form
):
    model = _synthetic_alias_model(tmp_path)
    path = Path(model) / "config.json"
    config = json.loads(path.read_text())
    config.update(architectures=["LlamaForCausalLM"], model_type="llama")
    path.write_text(json.dumps(config))
    snapshot = _synthetic_alias_snapshot(tmp_path, model, unknown_role, "unknown", backend="vllm")
    incomplete = _policy_root(tmp_path / "incomplete", current="0.30.0")
    complete = _policy_root(tmp_path / "complete", current="0.32.0", previous="0.30.0")
    data = Path(default_systems_path()) / "data"
    gemm = incomplete / "data" / _SYSTEM / "gemm" / "vllm" / "0.30.0"
    gemm.parent.mkdir(parents=True)
    gemm.symlink_to(data / _SYSTEM / "gemm" / "vllm" / "0.30.0", target_is_directory=True)
    (complete / "data").symlink_to(data, target_is_directory=True)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="vllm", backend_version="0.30.0" if requested == "previous" else "0.32.0")
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [str(complete)]},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    raw["engine"]["workers"][unknown_role]["timing"]["estimator_config"] = {"state_snapshot": {"path": str(snapshot)}}
    control = prediction_to_replay_spec(_alias_prediction(raw))
    companion = "decode" if unknown_role == "prefill" else "prefill"
    args = deepcopy(getattr(control.backend_deployment, f"{companion}_engine_args"))
    if capacity_form == "nested":
        from aisim.runner import _materialize_engine_execution_spec

        wire = _materialize_engine_execution_spec(control, trace_block_size=_BLOCK, record_per_request=True)
        args = {"rank": wire["spec"]["engine"][companion]["rank"]}
    rank = args.get("rank", args)
    rank["timing_model"]["config"].update(backend_version=requested, systems_paths=[str(incomplete), str(complete)])
    releases = []
    if capacity_form == "inferred":
        from aisim_core.sdk import memory

        rank.pop("num_gpu_blocks", None)
        rank["timing_model"]["config"].pop("estimation_mode", None)
        rank["timing_model"]["config"].pop("estimator_config", None)
        estimate = memory.estimate_num_gpu_blocks

        def record(*args, **kwargs):
            releases.append(kwargs["backend_version"])
            return estimate(*args, **kwargs)

        monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    # Public ReplaySpec inputs can retain an alias and multiple candidate roots.
    spec = replace(
        control,
        backend_deployment=replace(
            control.backend_deployment, backend_version=requested, **{f"{companion}_engine_args": args}
        ),
    )
    runner = EngineReplayRunnerFactory().create(0)
    try:
        expected = runner.run(control)
        result = runner.run(spec)
    finally:
        runner.close()
    if capacity_form == "inferred":
        assert releases and set(releases) == {"0.30.0" if requested == "previous" else "0.32.0"}
    assert result.metrics["completed_requests"] == expected.metrics["completed_requests"] == 8
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert result.metrics[metric] == expected.metrics[metric]


@pytest.mark.parametrize("saved_version", ["0.5.23", "unknown"])
def test_snapshot_learned_companion_kv_load_uses_agreed_release(tmp_path, saved_version):
    model = _synthetic_alias_model(tmp_path)
    path = Path(model) / "config.json"
    config = json.loads(path.read_text())
    config.update(architectures=["LlamaForCausalLM"], model_type="llama")
    path.write_text(json.dumps(config))
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "prefill", saved_version)
    policy = _policy_root(tmp_path / "hardware-only", current="unused")
    (policy / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.23'}}\n")
    artifact = _frozen_forest(tmp_path / "companion.json", "decode")
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend="sglang", backend_version="current")
    for worker in raw["engine"]["workers"].values():
        worker.update(
            parallelism={**_DECODE_SHAPE, "moe_tensor": 1, "moe_expert": 1},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    raw["engine"]["workers"]["prefill"]["timing"] = {
        "systems_paths": [str(policy)],
        "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
    }
    raw["engine"]["workers"]["decode"]["timing"] = {
        "systems_paths": [str(policy)],
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
    }
    compiled = _compile_alias_request(raw, "predict")
    config = {**compiled.decode_engine_args["timing_model"]["config"], "backend_version": "current"}
    bound = json.loads(artifact.read_text())
    bound["metadata"] = {"identity": RustForwardPassPerfModel.learned_identity(config)}
    artifact.write_text(json.dumps(bound))
    raw["engine"]["workers"]["decode"]["kv_cache"]["capacity"] = {"type": "default"}
    concurrency = _planner_run(raw)
    assert concurrency.counts.feasible == 1, [record.reason for record in concurrency.candidates]
    raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.0001}
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["backend_version"] == "0.5.23"
    assert candidate.config["forward_pass_estimators"]["decode"]["config"]["backend_version"] == "current"
    replayed = _replay(json.loads(json.dumps(candidate.prediction_config)))
    assert replayed.metrics["completed_requests"] == 8
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert replayed.metrics[metric] == candidate.metrics[metric]
    assert json.loads(artifact.read_text()) == bound
    from aisim.sweeper.replay import BackendDeploymentSpec, ForwardPassEstimatorSpec, ReplaySpec, canonical_json

    spec = prediction_to_replay_spec(_alias_prediction(candidate.prediction_config))
    payload = json.loads(canonical_json(spec))
    deployment = payload.pop("backend_deployment")
    deployment["forward_pass_estimators"] = {
        role: ForwardPassEstimatorSpec(**value) for role, value in deployment["forward_pass_estimators"].items()
    }
    saved = ReplaySpec(backend_deployment=BackendDeploymentSpec(**deployment), **payload)
    (policy / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.25'}}\n")
    runner = EngineReplayRunnerFactory().create(0)
    try:
        with pytest.raises(ValueError, match="conflict|inconsistent"):
            runner.run(saved)
    finally:
        runner.close()
    (policy / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.23'}}\n")
    # A separately bound literal artifact supplies the capacity and timing control.
    literal_artifact = tmp_path / "literal.json"
    literal_artifact.write_text(json.dumps(bound))
    literal_config = deepcopy(config)
    literal_config["backend_version"] = "0.5.23"
    source = literal_config["estimator_config"]["fpm_learned"]
    source["artifact_path"] = str(literal_artifact)
    source.pop("source_sha256", None)
    literal_bound = deepcopy(bound)
    literal_bound["metadata"]["identity"] = RustForwardPassPerfModel.learned_identity(literal_config)
    literal_artifact.write_text(json.dumps(literal_bound))
    raw["engine"]["workers"]["decode"]["timing"]["estimator_config"]["fpm_learned"]["artifact_path"] = str(
        literal_artifact
    )
    raw["engine"]["backend_version"] = "0.5.23"
    literal = _planner_run(raw)
    assert literal.counts.feasible == 1, [record.reason for record in literal.candidates]
    [control] = literal.selected_candidates
    assert candidate.config["concurrency"] == control.config["concurrency"]
    assert candidate.config["decode_kv_capacity_tokens"] == control.config["decode_kv_capacity_tokens"] > 0
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert candidate.metrics[metric] == control.metrics[metric]


@pytest.mark.parametrize("timing_type", ["fixed", "polynomial"])
def test_multiroot_custom_timing_capacity_needs_no_ready_estimator(tmp_path, timing_type):
    model = _synthetic_alias_model(tmp_path)
    path = Path(model) / "config.json"
    config = json.loads(path.read_text())
    config.update(architectures=["LlamaForCausalLM"], model_type="llama")
    path.write_text(json.dumps(config))
    roots = [_policy_root(tmp_path / name, current="0.30.0") for name in ("first", "second", "decode")]
    data = Path(default_systems_path()) / "data"
    # Prefill has hardware/version evidence and GEMM data, but no attention
    # timing tables. Its custom timing supplies latency independently.
    for root in roots[:2]:
        gemm = root / "data" / _SYSTEM / "gemm" / "vllm" / "0.30.0"
        gemm.parent.mkdir(parents=True)
        gemm.symlink_to(data / _SYSTEM / "gemm" / "vllm" / "0.30.0", target_is_directory=True)
    (roots[2] / "data").symlink_to(data, target_is_directory=True)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version="current", systems_paths=[str(root) for root in roots[:2]])
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"type": timing_type} if role == "prefill" else {"systems_paths": [str(roots[2])]},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "default"}},
        )
    if timing_type == "fixed":
        raw["engine"]["workers"]["prefill"]["timing"].update(prefill_ms=1.0, decode_ms=1.0)
    aliased = _planner_run(raw)
    raw["engine"]["backend_version"] = "0.30.0"
    literal = _planner_run(raw)
    assert aliased.counts.feasible == literal.counts.feasible == 1, [record.reason for record in aliased.candidates]
    [candidate], [control] = aliased.selected_candidates, literal.selected_candidates
    assert candidate.metrics["completed_requests"] == control.metrics["completed_requests"] == 8
    assert set(candidate.config["forward_pass_estimators"]) == {"decode"}
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert candidate.metrics[metric] == control.metrics[metric]


@pytest.fixture(scope="module")
def packed_capacity_request(tmp_path_factory):
    root = tmp_path_factory.mktemp("packed-capacity")
    model = _synthetic_alias_model(root)
    path = Path(model) / "config.json"
    config = json.loads(path.read_text())
    config.update(architectures=["LlamaForCausalLM"], model_type="llama")
    path.write_text(json.dumps(config))
    hardware = _policy_root(root / "half-memory", current="0.32.0")
    spec = hardware / f"{_SYSTEM}.yaml"
    system = yaml.safe_load(spec.read_text())
    system["gpu"]["mem_capacity"] //= 2
    spec.write_text(yaml.safe_dump(system))
    (hardware / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    perf = _native(
        "aggregated", model=model, systems_paths=(str(hardware),), backend_version="0.32.0", deployment_limits={}
    )
    snapshot = root / "packed"
    try:
        _calibrate(perf, "aggregated")
        perf.save_state_snapshot(snapshot, include_perf_db=True)
    finally:
        perf.close()
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend_version="0.32.0")
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK, "capacity": {"type": "default"}}
    )
    return raw, str(snapshot / "perf_db" / "systems")


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("roots", ["packed", "packed-first", "packed-last", "symlink", "policy-only"])
@pytest.mark.parametrize("ambient", ["environment", "sdk"])
def test_packed_timing_root_cannot_redefine_fleet_next(
    packed_capacity_request, tmp_path, monkeypatch, command, roots, ambient
):
    from aisim_core.sdk import perf_database

    raw, packed = packed_capacity_request
    raw = deepcopy(raw)
    fleet = _policy_root(tmp_path / "fleet", current="0.30.0")
    shutil.copy(PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml", fleet)
    measured = fleet / "data/b200_sxm/gemm/vllm/0.33.0"
    measured.mkdir(parents=True)
    (measured / "gemm_perf.parquet").touch()  # fleet presence evidence, never priced
    if ambient == "environment":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(fleet))
    else:
        monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
        perf_database.set_systems_paths([str(fleet)])
    if roots == "symlink":
        link = tmp_path / "timing-link"
        link.symlink_to(packed, target_is_directory=True)
        configured = [str(link)]
    elif roots == "packed-first":
        configured = [packed, str(fleet)]
    elif roots in {"packed-last", "policy-only"}:
        configured = [str(fleet), packed]
        if roots == "policy-only":
            (fleet / f"{_SYSTEM}.yaml").unlink()
    else:
        configured = [packed]
    raw["engine"]["systems_paths"] = configured
    # The literal snapshot release remains valid. Its copied policy and
    # H200-only measurements must not hide B200's newer fleet release.
    _compile_alias_request(raw, command)
    raw["engine"]["backend_version"] = "next"
    with pytest.raises(ValueError, match="next.*0.33.0.*0.32.0"):
        _compile_alias_request(raw, command)
    raw["engine"]["backend_version"] = "current"
    with pytest.raises(ValueError, match="current.*0.30.0.*0.32.0"):
        _compile_alias_request(raw, command)


@pytest.mark.parametrize("ambient", [None, "environment", "sdk"])
@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_packed_omitted_roots_use_saved_hardware(packed_capacity_request, tmp_path, monkeypatch, ambient, command):
    from aisim.runner import _materialize_engine_execution_spec
    from aisim.sweeper.forward_pass_estimator import resolve_estimator_preflight
    from aisim_core.sdk import memory, perf_database

    raw, hardware = packed_capacity_request
    control = deepcopy(raw)
    control["engine"]["systems_paths"] = [hardware]
    control_spec = prediction_to_replay_spec(_alias_prediction(control))
    expected = _materialize_engine_execution_spec(control_spec, trace_block_size=_BLOCK, record_per_request=True)
    expected_blocks = expected["spec"]["engine"]["rank"]["num_gpu_blocks"]
    if ambient is not None:
        other_hardware = tmp_path / "b200-only"
        other_hardware.mkdir()
        shutil.copy(PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml", other_hardware)
        if ambient == "environment":
            monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(other_hardware))
        else:
            perf_database.set_systems_paths([str(other_hardware)])
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_systems_path", lambda: pytest.fail("expanded omitted snapshot roots")
    )
    if command == "recommend":
        from aisim.recommend import _candidate_prediction
        from aisim.sweeper.search import Sweeper

        # Stay in the SDK process so its configured roots reach construction.
        config = CoreRecommendationConfig.model_validate(raw)
        result = Sweeper(
            runner_factory=EngineReplayRunnerFactory(),
            show_progress=False,
            prediction_config_factory=lambda sample, spec: _candidate_prediction(
                config, sample, spec, adapter_sections={}
            ),
        ).run(recommendation_to_sweeper(config))
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.metrics["completed_requests"] == 8
        spec = prediction_to_replay_spec(_alias_prediction(candidate.prediction_config))
    else:
        spec = prediction_to_replay_spec(_alias_prediction(raw))
    config = spec.backend_deployment.agg_engine_args["timing_model"]["config"]
    assert config["systems_paths"] == []
    assert resolve_estimator_preflight(None, dataset_config=config)["systems_paths"] == [hardware]
    capacities = []
    estimate = memory.estimate_num_gpu_blocks

    def record(*args, **kwargs):
        blocks = estimate(*args, **kwargs)
        capacities.append(blocks)
        assert kwargs["systems_path"] == [hardware]
        return blocks

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    assert wire["spec"]["engine"]["rank"]["num_gpu_blocks"] == expected_blocks > 0
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()
    assert len(capacities) >= 2 and set(capacities) == {expected_blocks}


def test_kv_fraction_sweeps_refresh_edited_snapshot_hardware(packed_capacity_request, tmp_path, record_property):
    from aisim.runner import _materialize_engine_execution_spec
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    raw, _ = packed_capacity_request
    raw = deepcopy(raw)
    hardware = _policy_root(tmp_path / "hardware", current="0.32.0")
    raw["engine"]["systems_paths"] = [str(hardware)]
    snapshot = raw["engine"]["workers"]["aggregated"]["timing"]["estimator_config"]["state_snapshot"]["path"]
    saved = {**_snapshot_config(snapshot), "systems_paths": [str(hardware)]}
    config = SmartSearchConfig(
        search_space={
            "model_name": raw["engine"]["model"],
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            "backend_version": "0.32.0",
            "deployment_mode": ["agg"],
            "gpu_budget": 1,
            "systems_paths": [str(hardware)],
            "agg_block_size": _BLOCK,
            "agg_timing_model": {"type": "external", "provider": "aic", "config": saved},
            "agg_max_num_batched_tokens": [8192],
            "agg_max_num_seqs": [512],
        },
        workload={"isl": 128, "osl": 16, "kv_load_ratio": 0.0001, "request_count": 8},
        sweep={"max_rounds": 1, "max_trials": 1, "algorithm": "random", "candidates_per_round": 1, "parallel_evals": 1},
        goal={"target": "throughput"},
    )
    config = SmartSearchConfig.model_validate(config.model_dump(mode="json"))
    sweeper = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False)

    def sweep():
        spec = prediction_to_replay_spec(_alias_prediction(raw))
        wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
        expected_tokens = wire["spec"]["engine"]["rank"]["num_gpu_blocks"] * _BLOCK
        result = sweeper.run(config)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.metrics["completed_requests"] == 8
        assert candidate.config["kv_load_capacity_tokens"] == expected_tokens
        assert candidate.config["concurrency"] == max(1, int(0.0001 * (expected_tokens // 136)))
        return expected_tokens

    before = sweep()
    path = hardware / f"{_SYSTEM}.yaml"
    definition = yaml.safe_load(path.read_text())
    definition["gpu"]["mem_capacity"] //= 2
    path.write_text(yaml.safe_dump(definition))
    after = sweep()
    record_property("capacity_tokens", {"before": before, "after": after})
    # Halving physical memory halves the gross budget, while weights and
    # runtime reservations stay fixed, so the remaining KV pool falls further.
    assert 0 < after < before / 2


@pytest.mark.parametrize("invalid", ["gpu: {}", "node: {}", "gpu: []\nnode: {}", "{}", "- not-a-spec"])
def test_snapshot_capacity_rejects_present_partial_hardware(tmp_path, invalid):
    from aisim_core.sdk.rust_engine_step import _snapshot_capacity_inputs, _snapshot_hardware_systems_paths

    first = tmp_path / "first"
    first.mkdir()
    # Policy and other non-spec YAML are expected in a systems root. They do
    # not shadow the requested hardware; a same-named partial file does.
    (first / "query_versions.yaml").write_text("defaults: {}")
    config = {
        "system": _SYSTEM,
        "backend": "vllm",
        "backend_version": "0.32.0",
        "systems_paths": [str(first), str(PACKAGED_SYSTEMS_DIR)],
    }
    assert _snapshot_hardware_systems_paths(config) == [str(PACKAGED_SYSTEMS_DIR)]
    path = first / f"{_SYSTEM}.yaml"
    path.write_text(invalid)
    for resolve in (_snapshot_hardware_systems_paths, _snapshot_capacity_inputs):
        with pytest.raises(ValueError, match=str(path)):
            resolve(config)


def test_packed_kv_fraction_uses_saved_hardware_offline(packed_capacity_request, tmp_path, monkeypatch):
    from aisim.runner import _materialize_engine_execution_spec

    raw, hardware = packed_capacity_request
    raw = deepcopy(raw)
    control = deepcopy(raw)
    control["engine"]["systems_paths"] = [hardware]
    spec = prediction_to_replay_spec(_alias_prediction(control))
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    native_tokens = wire["spec"]["engine"]["rank"]["num_gpu_blocks"] * _BLOCK
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cold"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.0001}
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    assert candidate.config["kv_load_capacity_tokens"] == native_tokens
    # Each in-flight request occupies 128 prompt + 16/2 output tokens on average.
    assert candidate.config["concurrency"] == max(1, int(0.0001 * (native_tokens // 136)))
    assert candidate.config["forward_pass_estimators"]["agg"]["config"]["systems_paths"] == []
    assert not (tmp_path / "cold").exists()


def test_packed_capacity_diagnostics_honor_flat_hardware_override(packed_capacity_request, tmp_path):
    from aisim.capacity import materialize_aic_num_gpu_blocks

    raw, _ = packed_capacity_request
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    hardware = _policy_root(tmp_path / "full-memory", current="0.32.0")
    args = deepcopy(spec.backend_deployment.agg_engine_args)
    args["timing_model"]["config"]["systems_paths"] = [str(hardware)]
    expected = materialize_aic_num_gpu_blocks(args)["num_gpu_blocks"]
    args["timing_model"]["config"].pop("systems_paths")
    args["systems_path"] = str(hardware)
    actual = materialize_aic_num_gpu_blocks(args)
    assert actual["num_gpu_blocks"] == expected > 0
    assert actual["timing_model"]["config"]["systems_paths"] == [str(hardware)]
    # The native replay path must accept the same authored flat override.
    deployment = replace(spec.backend_deployment, agg_engine_args=args)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(replace(spec, backend_deployment=deployment)).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("hardware_current", ["0.32.0", "0.35.0"])
@pytest.mark.parametrize("separate_capacity_roots", [False, True])
def test_packed_capacity_keeps_policy_separate_from_hardware(
    packed_capacity_request, tmp_path, monkeypatch, hardware_current, separate_capacity_roots
):
    from aisim import _runtime
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim.runner import _materialize_engine_execution_spec
    from aisim_core.sdk import memory

    raw, packed = packed_capacity_request
    policy = tmp_path / "policy"
    policy.mkdir()
    (policy / "query_versions.yaml").write_text("defaults: {vllm: {current: '0.32.0'}}\n")
    hardware = _policy_root(tmp_path / "hardware", current=hardware_current)
    (hardware / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    roots = [str(policy), str(hardware)]
    raw = deepcopy(raw)
    raw["engine"]["systems_paths"] = roots
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    expected = materialize_aic_num_gpu_blocks(deepcopy(spec.backend_deployment.agg_engine_args))["num_gpu_blocks"]
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    rank = wire["spec"]["engine"]["rank"]
    rank.pop("num_gpu_blocks", None)
    config = rank["timing_model"]["config"]
    if separate_capacity_roots:
        # Native callers may restore the packed half-memory timing root and
        # separately request full-memory hardware for inferred block counts.
        config["systems_paths"] = [packed]
        config["capacity_systems_paths"] = roots
    else:
        config["systems_paths"] = roots
    blocks = []
    estimate = memory.estimate_num_gpu_blocks

    def record(*args, **kwargs):
        actual = estimate(*args, **kwargs)
        blocks.append(actual)
        return actual

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    report = json.loads(_runtime.run_replay_json(json.dumps(wire)))
    assert report["completed_requests"] == 8
    assert blocks and set(blocks) == {expected}


def test_packed_capacity_falls_back_to_saved_hardware_for_policy_only_roots(packed_capacity_request, tmp_path):
    from aisim import _runtime
    from aisim.runner import _materialize_engine_execution_spec

    raw, hardware = packed_capacity_request
    policy = tmp_path / "policy-only"
    policy.mkdir()
    shutil.copy(Path(hardware) / "query_versions.yaml", policy)
    capacities, reports = [], []
    for roots in ([hardware], [str(policy)]):
        request = deepcopy(raw)
        request["engine"]["systems_paths"] = roots
        spec = prediction_to_replay_spec(_alias_prediction(request))
        wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
        rank = wire["spec"]["engine"]["rank"]
        capacities.append(rank["num_gpu_blocks"])
        assert rank["timing_model"]["config"]["systems_paths"] == [hardware]
        # Serialized native callers can still carry the policy-only roots;
        # exercise their capacity callback independently of Python lowering.
        rank.pop("num_gpu_blocks", None)
        rank["timing_model"]["config"]["systems_paths"] = roots
        assert json.loads(_runtime.run_replay_json(json.dumps(wire)))["completed_requests"] == 8
        runner = EngineReplayRunnerFactory().create(0)
        try:
            reports.append(runner.run(spec).metrics)
        finally:
            runner.close()
    assert capacities[0] == capacities[1] > 0
    assert [report["completed_requests"] for report in reports] == [8, 8]
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert reports[0][metric] == reports[1][metric]


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("newer_fleet", [False, True])
def test_packed_snapshot_alias_with_policy_only_roots(packed_capacity_request, tmp_path, command, newer_fleet):
    raw, _ = packed_capacity_request
    policy = tmp_path / "policy-only-alias"
    policy.mkdir()
    (policy / "query_versions.yaml").write_text("defaults: {vllm: {current: '0.32.0', previous: '0.30.0'}}\n")
    # A newer B200 fleet release must win over the snapshot's H200-only
    # measurements. The packed root supplies hardware, never fleet policy.
    if newer_fleet:
        shutil.copy(PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml", policy)
        measured = policy / "data/b200_sxm/gemm/vllm/0.33.0"
        measured.mkdir(parents=True)
        (measured / "gemm_perf.parquet").touch()  # presence evidence, never priced
    request = deepcopy(raw)
    request["engine"]["systems_paths"] = [str(policy)]
    assert not (policy / f"{_SYSTEM}.yaml").exists()
    reports = []
    for version in ("0.32.0", "current") if newer_fleet else ("0.32.0", "current", "next"):
        request["engine"]["backend_version"] = version
        assert _compile_alias_request(request, command).backend_version == "0.32.0"
        if command == "predict":
            reports.append(_replay(_alias_prediction(request).model_dump(mode="json")).metrics)
    rejected = [("previous", "0.30.0")]
    if newer_fleet:
        rejected.append(("next", "0.33.0"))
    for alias, resolved in rejected:
        request["engine"]["backend_version"] = alias
        with pytest.raises(ValueError, match=rf"{alias}.*{resolved}.*snapshot records.*0.32.0"):
            _compile_alias_request(request, command)
    if reports:
        assert all(report["completed_requests"] == 8 for report in reports)
        for metric in ("mean_ttft_ms", "mean_tpot_ms"):
            assert all(report[metric] == reports[0][metric] for report in reports)


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_snapshot_policy_keeps_sdk_default_symbolic(packed_capacity_request, tmp_path, monkeypatch, command):
    from aisim.recommend import _candidate_prediction
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk import perf_database

    raw, _ = packed_capacity_request
    raw = deepcopy(raw)
    policy = _policy_root(tmp_path / "custom", current="0.32.0")
    raw["engine"]["backend_version"] = "current"
    # SDK registration validates the default directory once. Subsequent policy
    # lookup must retain the token and stop at the complete first root.
    with monkeypatch.context() as setup:
        setup.setattr(perf_database, "_default_systems_path", lambda: str(PACKAGED_SYSTEMS_DIR))
        perf_database.set_systems_paths([str(policy), "default"])
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_systems_path", lambda: pytest.fail("composed default operation fleet")
    )
    if command == "recommend":
        config = CoreRecommendationConfig.model_validate(raw)
        result = Sweeper(
            runner_factory=EngineReplayRunnerFactory(),
            show_progress=False,
            prediction_config_factory=lambda sample, spec: _candidate_prediction(
                config, sample, spec, adapter_sections={}
            ),
        ).run(recommendation_to_sweeper(config))
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.metrics["completed_requests"] == 8
        raw = candidate.prediction_config
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("command", ["predict", "recommend"])
def test_fixed_capacity_packed_snapshot_ignores_old_host_roots(packed_capacity_request, tmp_path, command):
    raw, _ = packed_capacity_request
    raw = deepcopy(raw)
    raw["engine"]["systems_paths"] = [str(tmp_path / "old-host-systems")]
    raw["engine"]["workers"]["aggregated"]["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 1024}
    if command == "recommend":
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.metrics["completed_requests"] == 8
        spec = prediction_to_replay_spec(_alias_prediction(candidate.prediction_config))
    else:
        spec = prediction_to_replay_spec(_alias_prediction(raw))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("version", ["0.32.0", "current"])
@pytest.mark.parametrize("authored_roots", [False, True])
@pytest.mark.parametrize("root_suffix", ["", "/"])
def test_replay_relocated_packed_timing_config(
    packed_capacity_request, tmp_path, monkeypatch, fixed, override, version, authored_roots, root_suffix
):
    from aisim.runner import _materialize_engine_execution_spec
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    raw, hardware = packed_capacity_request
    perf = _native(
        "aggregated",
        model=raw["engine"]["model"],
        systems_paths=(hardware,),
        backend_version="0.32.0",
        deployment_limits={},
    )
    original, moved = tmp_path / "original", tmp_path / "moved"
    try:
        _calibrate(perf, "aggregated")
        perf.save_state_snapshot(original, include_perf_db=True)
    finally:
        perf.close()
    original.rename(moved)
    saved = _snapshot_config(moved)
    assert saved["systems_paths"] == [str(original / "perf_db" / "systems")]
    saved["systems_paths"] = [root + root_suffix for root in saved["systems_paths"]]
    policy = _policy_root(tmp_path / "ambient-policy", current="0.32.0")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(policy))
    raw = deepcopy(raw)
    raw["engine"]["backend_version"] = version
    if authored_roots:
        raw["engine"]["systems_paths"] = saved["systems_paths"]
    raw["engine"]["workers"]["aggregated"]["timing"] = {"estimator_config": {"state_snapshot": {"path": str(moved)}}}
    if fixed:
        raw["engine"]["workers"]["aggregated"]["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 1024}
    if override:
        roots = [str(_policy_root(tmp_path / "override", current="0.32.0"))]
        configured = [*roots, *saved["systems_paths"]] if authored_roots else roots
        raw["engine"]["systems_paths"] = configured
        saved["systems_paths"] = configured
    if not fixed:
        from aisim.sweeper.forward_pass_estimator import resolve_estimator_preflight

        preflight = resolve_estimator_preflight(saved["systems_paths"], dataset_config=saved)
        packed_root = str(moved / "perf_db" / "systems")
        expected_roots = [*roots, *([packed_root] if authored_roots else [])] if override else [packed_root]
        assert preflight["systems_paths"] == expected_roots

    control = prediction_to_replay_spec(_alias_prediction(raw))
    expected = _materialize_engine_execution_spec(control, trace_block_size=_BLOCK, record_per_request=True)
    args = deepcopy(control.backend_deployment.agg_engine_args)
    args["timing_model"]["config"] = saved
    spec = replace(
        control, backend_deployment=replace(control.backend_deployment, backend_version=version, agg_engine_args=args)
    )
    if fixed:
        monkeypatch.setattr(
            "aisim_core.sdk.rust_engine_step._snapshot_hardware_systems_paths",
            lambda _: pytest.fail("fixed capacity resolved hardware roots"),
        )
    actual = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    assert (
        actual["spec"]["engine"]["rank"]["num_gpu_blocks"] == expected["spec"]["engine"]["rank"]["num_gpu_blocks"] > 0
    )
    # Exercise the public native wire without Python's hardware rebasing or
    # precomputed capacity. Only the snapshot reference has been relocated.
    from aisim import _runtime

    direct = deepcopy(expected)
    rank = direct["spec"]["engine"]["rank"]
    rank["timing_model"]["config"] = saved
    native_blocks = []
    if not fixed:
        from aisim_core.sdk import memory

        estimate = memory.estimate_num_gpu_blocks

        def record(*args, **kwargs):
            blocks = estimate(*args, **kwargs)
            native_blocks.append(blocks)
            return blocks

        monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
        rank.pop("num_gpu_blocks", None)
    report = json.loads(_runtime.run_replay_json(json.dumps(direct)))
    assert report["completed_requests"] == 8
    if not fixed:
        assert native_blocks and set(native_blocks) == {expected["spec"]["engine"]["rank"]["num_gpu_blocks"]}
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("capacity", ["default", "fixed"])
def test_learned_replay_capacity_keeps_later_runtime_metadata(tmp_path, capacity):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim.runner import _materialize_engine_execution_spec

    model = _synthetic_alias_model(tmp_path)
    artifact = _frozen_forest(tmp_path / "forest.json", "aggregated")
    hardware = _policy_root(tmp_path / "hardware", current="0.30.0")
    path = hardware / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["gpu"]["mem_capacity"] //= 2
    path.write_text(yaml.safe_dump(spec))
    metadata = Path(default_systems_path())
    raw = _planner_request(None, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version="0.30.0")
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={
            "estimation_mode": "fpm_learned",
            "systems_paths": [str(hardware), str(metadata)],
            "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
        },
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "default"}},
    )
    replay = prediction_to_replay_spec(_alias_prediction(raw))
    # Independent reference: ordinary metadata lookup with the same explicit
    # hardware capacity override must produce the identical block count.
    from aisim_core.sdk import memory

    expected = memory.estimate_num_gpu_blocks(
        model,
        _SYSTEM,
        "vllm",
        "0.30.0",
        scheduler_block_size=_BLOCK,
        max_num_tokens=8192,
        max_batch_size=1,
        memory_fraction_kind="of_total",
        memory_fraction_value=0.9,
        systems_path=[str(metadata)],
        gpu_memory_capacity_bytes_override=spec["gpu"]["mem_capacity"],
    )
    assert materialize_aic_num_gpu_blocks(replay.backend_deployment.agg_engine_args)["num_gpu_blocks"] == expected > 0
    if capacity == "fixed":
        args = {**replay.backend_deployment.agg_engine_args, "num_gpu_blocks": expected}
        replay = replace(replay, backend_deployment=replace(replay.backend_deployment, agg_engine_args=args))
    wire = _materialize_engine_execution_spec(replay, trace_block_size=_BLOCK, record_per_request=True)
    assert wire["spec"]["engine"]["rank"]["num_gpu_blocks"] == expected
    from aisim import _runtime

    if capacity == "default":
        # The native public wire must also size from both roots, without
        # relying on the scalar capacity Python just materialized.
        wire["spec"]["engine"]["rank"].pop("num_gpu_blocks")
    assert json.loads(_runtime.run_replay_json(json.dumps(wire)))["completed_requests"] == 8
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(replay).metrics["completed_requests"] == 8
    finally:
        runner.close()

    if capacity == "default":
        raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.001}
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        # Every request retains 128 input tokens and half its 16 output tokens.
        # The reference above explicitly overrides GPU bytes independently of
        # database root selection, so a later full-memory root cannot pass.
        assert candidate.config["agg_kv_capacity_tokens"] == expected * _BLOCK
        assert candidate.config["concurrency"] == max(1, int(expected * _BLOCK / 136 * 0.001))
        assert candidate.metrics["completed_requests"] == 8


@pytest.mark.parametrize("requested", ["0.32.0", "current"])
@pytest.mark.parametrize("hardware_current", ["0.31.0", "0.35.0"])
def test_snapshot_kv_fraction_uses_deployment_release_with_later_hardware(
    tmp_path, monkeypatch, requested, hardware_current
):
    from aisim.sweeper import kv_estimate
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk import memory
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "current", backend="vllm", deployment_limits={})
    policy = tmp_path / "policy-only"
    policy.mkdir()
    (policy / "query_versions.yaml").write_text("defaults: {vllm: {current: '0.32.0'}}\n")
    hardware = _policy_root(tmp_path / "hardware", current=hardware_current)
    (hardware / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend_version="0.32.0", systems_paths=[str(policy), str(hardware)])
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK, "capacity": {"type": "default"}}
    )
    saved = {**_snapshot_config(snapshot), "systems_paths": [str(policy), str(hardware)]}
    # The Sweeper's external timing API restores a complete Core config.
    # Unlike a fitted snapshot role, it permits inferred capacity. Validate a
    # serialized search normally so the regression exercises a reachable input.
    config = SmartSearchConfig(
        search_space={
            "model_name": model,
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            "backend_version": requested,
            "deployment_mode": ["agg"],
            "gpu_budget": 1,
            "systems_paths": saved["systems_paths"],
            "agg_block_size": _BLOCK,
            "agg_timing_model": {"type": "external", "provider": "aic", "config": saved},
            "agg_max_num_batched_tokens": [8192],
            "agg_max_num_seqs": [256],
        },
        workload={"isl": 128, "osl": 16, "kv_load_ratio": 0.0001, "request_count": 8},
        sweep={"max_rounds": 1, "max_trials": 1, "algorithm": "random", "candidates_per_round": 1, "parallel_evals": 1},
        goal={"target": "throughput"},
    )
    config = SmartSearchConfig.model_validate(config.model_dump(mode="json"))
    releases, sizing_releases = [], []
    estimate, size = memory.estimate_num_gpu_blocks, kv_estimate.estimate_kv_cache

    def record(*args, **kwargs):
        releases.append(kwargs["backend_version"])
        return estimate(*args, **kwargs)

    def record_sizing(*args, **kwargs):
        # Enumeration can resolve an alias using the full authored root list.
        # The later hardware-only sizing call must carry the agreed literal.
        if kwargs.get("systems_path") == [str(hardware)]:
            sizing_releases.append(kwargs["backend_version"])
        return size(*args, **kwargs)

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    monkeypatch.setattr(kv_estimate, "estimate_kv_cache", record_sizing)
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert sizing_releases and set(sizing_releases) == {"0.32.0"}
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    # Record the agreed deployment release before KV-load sizing; the timing
    # identity below retains the snapshot's authored alias.
    assert candidate.config["backend_version"] == "0.32.0"
    assert candidate.config["agg_timing_model"]["config"]["backend_version"] == "current"
    assert candidate.metrics["completed_requests"] == 8
    assert releases and set(releases) == {"0.32.0"}
    wire = prediction_to_replay_spec(_alias_prediction(raw))
    from aisim.runner import _materialize_engine_execution_spec

    native = _materialize_engine_execution_spec(wire, trace_block_size=_BLOCK, record_per_request=True)
    assert candidate.config["kv_load_capacity_tokens"] == native["spec"]["engine"]["rank"]["num_gpu_blocks"] * _BLOCK
    prediction = _alias_prediction(raw).model_dump(mode="json")
    assert _replay(prediction).metrics["completed_requests"] == 8

    # Capacity does not grant ordinary operation queries an unlisted release.
    if hardware_current == "0.35.0":
        from aisim_core.sdk.perf_database import UnlistedQueryVersionError, get_database

        with pytest.raises(UnlistedQueryVersionError):
            get_database(_SYSTEM, "vllm", "0.32.0", systems_paths=[str(hardware)], allow_missing_data=True)

    # A literal deployment cannot reinterpret a saved alias under a different policy.
    mismatch = deepcopy(raw)
    mismatch["engine"]["systems_paths"] = [str(hardware)]
    with pytest.raises(ValueError, match="snapshot|version"):
        _compile_alias_request(mismatch, "predict")


def test_snapshot_capacity_observes_new_first_hardware_without_resetting_sdk(tmp_path):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim_core.sdk import perf_database

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "0.32.0", backend="vllm", deployment_limits={})
    first = _policy_root(tmp_path / "first", current="0.32.0")
    later = _policy_root(tmp_path / "later", current="0.32.0")
    first_hardware = first / f"{_SYSTEM}.yaml"
    first_hardware.unlink()
    perf_database.set_systems_paths([str(first), str(later)])
    assert perf_database.load_system_spec(_SYSTEM, [str(first)]) == {}

    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version="0.32.0", systems_paths=[str(later)])
    raw["engine"]["workers"]["aggregated"].update(parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK})
    args = deepcopy(prediction_to_replay_spec(_alias_prediction(raw)).backend_deployment.agg_engine_args)
    args.pop("systems_path", None)
    args["timing_model"]["config"]["systems_paths"] = [str(first), str(later)]
    before = materialize_aic_num_gpu_blocks(deepcopy(args))["num_gpu_blocks"]
    # Emulate an operator installing the earlier root between independent
    # requests, while both SDK roots and the warmed prediction cache survive.
    hardware = yaml.safe_load((later / f"{_SYSTEM}.yaml").read_text())
    hardware["gpu"]["mem_capacity"] //= 2
    first_hardware.write_text(yaml.safe_dump(hardware))
    after = materialize_aic_num_gpu_blocks(deepcopy(args))["num_gpu_blocks"]
    args["timing_model"]["config"]["systems_paths"] = [str(first)]
    expected = materialize_aic_num_gpu_blocks(args)["num_gpu_blocks"]
    assert 0 < after == expected < before
    # Capacity's fresh definition must not mutate a prediction's cached view.
    assert perf_database.load_system_spec(_SYSTEM, [str(first)]) == {}


def test_snapshot_capacity_observes_edited_hardware_without_resetting_sdk(tmp_path, monkeypatch, record_property):
    from aisim import _runtime
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim.runner import _materialize_engine_execution_spec
    from aisim_core.sdk import memory, perf_database

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "0.32.0", backend="vllm", deployment_limits={})
    hardware = _policy_root(tmp_path / "hardware", current="0.32.0")
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version="0.32.0", systems_paths=[str(hardware)])
    raw["engine"]["workers"]["aggregated"].update(parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK})
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    args = deepcopy(spec.backend_deployment.agg_engine_args)
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    wire["spec"]["engine"]["rank"].pop("num_gpu_blocks", None)
    cached = perf_database.get_database(
        _SYSTEM, "vllm", "0.32.0", systems_paths=[str(hardware)], allow_missing_data=True
    )
    original_memory = cached.system_spec["gpu"]["mem_capacity"]
    native_blocks = []
    estimate = memory.estimate_num_gpu_blocks

    def record(*args, **kwargs):
        blocks = estimate(*args, **kwargs)
        native_blocks.append(blocks)
        return blocks

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)

    def size():
        python_blocks = materialize_aic_num_gpu_blocks(deepcopy(args))["num_gpu_blocks"]
        native_blocks.clear()
        report = json.loads(_runtime.run_replay_json(json.dumps(wire)))
        assert report["completed_requests"] == 8
        assert native_blocks and set(native_blocks) == {python_blocks}
        return python_blocks

    before = size()
    path = hardware / f"{_SYSTEM}.yaml"
    definition = yaml.safe_load(path.read_text())
    definition["gpu"]["mem_capacity"] //= 2
    path.write_text(yaml.safe_dump(definition))
    after = size()
    control = _policy_root(tmp_path / "control", current="0.32.0")
    (control / path.name).write_text(path.read_text())
    args["timing_model"]["config"]["systems_paths"] = [str(control)]
    wire["spec"]["engine"]["rank"]["timing_model"]["config"]["systems_paths"] = [str(control)]
    expected = size()
    # Only physical memory changed. vLLM's 90% total-memory budget shrinks,
    # while weights, activations, and runtime reservations stay fixed, so the
    # remaining KV blocks fall to less than half. The independent root checks
    # the answer without relying on the previously cached hardware definition.
    record_property("capacity_blocks", {"before": before, "after": after, "fresh_root": expected})
    record_property("gpu_memory_bytes", {"before": original_memory, "after": definition["gpu"]["mem_capacity"]})
    assert 0 < after == expected < before
    assert (
        perf_database.get_database(_SYSTEM, "vllm", "0.32.0", systems_paths=[str(hardware)], allow_missing_data=True)
        is cached
    )
    assert cached.system_spec["gpu"]["mem_capacity"] == original_memory


def test_mixed_mode_search_keeps_snapshot_release_for_aggregate_learned_branch(tmp_path):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.parallel_enum import ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.sample import unroll_sample
    from aisim.sweeper.search import _materialize_one

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "decode", "1.0", backend="vllm")
    policy = _policy_root(tmp_path / "policy", current="1.0")
    artifact = _frozen_forest(tmp_path / "aggregate.json", "aggregated")
    raw = _planner_request(snapshot)
    raw["engine"].update(model=model, backend_version="current", systems_paths=[str(policy)])
    raw["engine"]["workers"]["prefill"].update(
        timing={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 4096}},
    )
    data = _space(raw).model_dump(mode="json")
    data.update(deployment_mode=["agg", "disagg"], agg_block_size=_BLOCK, agg_num_gpu_blocks=4096)
    data["role_estimator_controls"]["agg"] = {
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
    }
    config = SmartSearchConfig(
        search_space=data, workload={"isl": 128, "osl": 16, "concurrency": 4, "request_count": 8}
    )
    assert config.search_space.snapshot_version_alias == "current"
    selection = {
        "deployment_mode": "agg",
        "backend": "vllm",
        "agg_block_size": _BLOCK,
        "agg_max_num_batched_tokens": 8192,
        "agg_max_num_seqs": 256,
    }
    parallel = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    sample = unroll_sample(search_space=config.search_space, selection=selection, parallel_config=parallel)
    request = (
        ForwardPassEstimatorResolver(config.search_space)._request(sample, "agg").to_dict(resolve_systems_paths=False)
    )
    assert request["backend_version"] == "current"
    document = json.loads(artifact.read_text())
    document["metadata"] = {"identity": RustForwardPassPerfModel.learned_identity(request)}
    artifact.write_text(json.dumps(document))
    prepared, failure = _materialize_one(
        selection,
        parallel,
        config=config,
        goal=config.goal,
        providers={},
        provider_plans={},
        runner_factory=EngineReplayRunnerFactory(),
    )
    assert failure is None, failure
    assert prepared is not None
    assert prepared.replay_spec.backend_deployment.backend_version == "1.0"
    assert (
        prepared.replay_spec.backend_deployment.agg_engine_args["timing_model"]["config"]["backend_version"]
        == "current"
    )
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(prepared.replay_spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("requested", ["current", "0.32.0"])
def test_recommend_snapshot_topology_keeps_policy_separate_from_hardware(tmp_path, requested):
    model = _synthetic_alias_model(tmp_path)
    snapshots = {
        role: _synthetic_alias_snapshot(tmp_path, model, role, "0.32.0", backend="vllm")
        for role in ("prefill", "decode")
    }
    policy = tmp_path / "policy-only"
    policy.mkdir()
    (policy / "query_versions.yaml").write_text("defaults: {vllm: {current: '0.32.0'}}\n")
    hardware = _policy_root(tmp_path / "hardware", current="0.35.0")
    (hardware / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    raw = _planner_request(snapshots["decode"])
    raw["engine"].update(model=model, backend_version=requested, systems_paths=[str(policy), str(hardware)])
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"estimator_config": {"state_snapshot": {"path": str(snapshots[role])}}},
        )
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    assert result.selected_candidates[0].metrics["completed_requests"] == 8


def test_rootless_fitted_snapshot_compiles_on_cold_offline_cache(tmp_path, monkeypatch):
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "0.32.0", backend="vllm")
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend_version="0.32.0")
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
    )
    for name in ("AISIM_DATASET", "AISIM_DATA_LOCAL", "AISIM_OP_LATENCY_LOCAL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cold"))
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_systems_path",
        lambda: pytest.fail("fitted snapshot composed default operation data"),
    )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert not spec.backend_deployment.agg_engine_args["timing_model"]["config"]["systems_paths"]
    assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8


@pytest.mark.parametrize("capacity_version", ["0.30.0", "previous", "0.32.0"])
@pytest.mark.parametrize("standalone", [False, True])
def test_native_snapshot_checks_capacity_release(tmp_path, capacity_version, standalone):
    from aisim import _runtime
    from aisim.runner import _materialize_engine_execution_spec

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "0.32.0", backend="vllm", deployment_limits={})
    hardware = _policy_root(tmp_path / "hardware", current="0.32.0", previous="0.30.0")
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend_version="0.32.0", systems_paths=[str(hardware)])
    raw["engine"]["workers"]["aggregated"].update(parallelism=deepcopy(_DECODE_SHAPE))
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    rank = wire["spec"]["engine"]["rank"]
    rank.pop("num_gpu_blocks", None)
    if standalone:
        rank["timing_model"]["config"]["estimator_config"].pop("state_snapshot")
    rank["timing_model"]["config"]["capacity_backend_version"] = capacity_version
    if capacity_version == "0.32.0":
        assert json.loads(_runtime.run_replay_json(json.dumps(wire)))["completed_requests"] == 8
    else:
        with pytest.raises(RuntimeError, match="capacity_backend_version.*conflicts"):
            _runtime.run_replay_json(json.dumps(wire))


def test_native_snapshot_next_uses_default_policy_before_hardware(tmp_path, monkeypatch):
    from aisim import _runtime
    from aisim.runner import _materialize_engine_execution_spec
    from aisim_core.sdk import memory

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "next", backend="vllm", deployment_limits={})
    policy = _policy_root(tmp_path / "default-policy", current="0.30.0")
    for release in ("0.32.0", "0.35.0"):
        path = policy / "data" / _SYSTEM / "gemm" / "vllm" / release
        path.mkdir(parents=True)
        (path / "gemm_perf.parquet").touch()
    # Make symbolic default point at this local systems policy without
    # claiming the systems directory is a published dataset layout.
    from aisim_core.sdk.perf_database import get_version_slots

    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_backend_version",
        lambda system, backend, requested, **kwargs: get_version_slots(
            system, backend, systems_paths=[str(policy)], snapshot_backed=True
        )[requested],
    )
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend_version="next", systems_paths=["default"])
    raw["engine"]["workers"]["aggregated"].update(parallelism=deepcopy(_DECODE_SHAPE))
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    rank = wire["spec"]["engine"]["rank"]
    rank.pop("num_gpu_blocks", None)
    config = rank["timing_model"]["config"]
    config.pop("capacity_backend_version", None)
    config["systems_paths"] = ["default"]
    releases = []
    estimate = memory.estimate_num_gpu_blocks

    def record(*args, **kwargs):
        releases.append(kwargs["backend_version"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    assert json.loads(_runtime.run_replay_json(json.dumps(wire)))["completed_requests"] == 8
    # The authored policy's greatest measured release is 0.35.0; packaged
    # hardware policy must not replace it with its own current release.
    assert releases and set(releases) == {"0.35.0"}


def test_unknown_snapshots_with_fixed_capacity_need_no_previous_slot(tmp_path):
    from aisim.runner import _materialize_engine_execution_spec

    model = _synthetic_alias_model(tmp_path)
    snapshots = {
        role: _synthetic_alias_snapshot(tmp_path, model, role, "unknown", backend="vllm")
        for role in ("prefill", "decode")
    }
    hardware = _policy_root(tmp_path / "hardware", current="0.32.0")
    raw = _planner_request(snapshots["decode"])
    raw["engine"].update(model=model, systems_paths=[str(hardware)])
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"estimator_config": {"state_snapshot": {"path": str(snapshots[role])}}},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version="previous"))
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    for role in ("prefill", "decode"):
        assert wire["spec"]["engine"][role]["rank"]["timing_model"]["config"]["backend_version"] == "unknown"
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("transfer", [None, "auto", 16384])
@pytest.mark.parametrize("timing_type", ["fixed", "polynomial"])
def test_fixed_prefill_sizes_at_snapshot_release_without_operation_catalog(
    tmp_path, monkeypatch, command, transfer, timing_type
):
    from aisim_core.sdk import memory

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "decode", "0.32.0", backend="vllm")
    policy = _policy_root(tmp_path / "snapshot-policy", current="0.32.0")
    hardware = _policy_root(tmp_path / "prefill-hardware", current="0.35.0")
    raw = _planner_request(snapshot)
    raw["engine"].update(model=model, backend_version="current", systems_paths=[str(hardware)])
    if transfer is not None:
        raw["engine"]["kv_transfer"] = {"bytes_per_token": transfer, "bandwidth_gb_per_second": 50}
    raw["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [str(policy)]
    raw["engine"]["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing=(
            {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0} if timing_type == "fixed" else {"type": "polynomial"}
        ),
    )
    releases = []
    estimate = memory.estimate_num_gpu_blocks

    def record(*args, **kwargs):
        releases.append(kwargs["backend_version"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    monkeypatch.setattr(
        "aisim_core.sdk.perf_database.get_database",
        lambda *args, **kwargs: pytest.fail("custom timing opened an operation catalog"),
    )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.prefill_engine_args["num_gpu_blocks"] > 0
    assert releases and set(releases) == {"0.32.0"}
    if command == "predict":
        assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8
    else:
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.metrics["completed_requests"] == 8
        assert set(releases) == {"0.32.0"}
        expected_blocks = spec.backend_deployment.prefill_engine_args["num_gpu_blocks"]
        raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.0001}
        relative = _planner_run(raw)
        assert relative.counts.feasible == 1, [record.reason for record in relative.candidates]
        [candidate] = relative.selected_candidates
        assert candidate.config["prefill_kv_capacity_tokens"] == expected_blocks * _BLOCK
        assert candidate.metrics["completed_requests"] == 8
        replayed = _replay(candidate.prediction_config)
        for metric in ("mean_ttft_ms", "mean_tpot_ms"):
            assert replayed.metrics[metric] == candidate.metrics[metric]
        assert set(releases) == {"0.32.0"}


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("symlink", [False, True])
@pytest.mark.parametrize("manifest_kind", ["vendor", "fitted-snapshot"])
def test_snapshot_policy_keeps_roots_beside_unrelated_manifests(tmp_path, command, symlink, manifest_kind):
    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "0.32.0", backend="vllm")
    directory = tmp_path / "vendor" if manifest_kind == "vendor" else snapshot
    (directory / "perf_db").mkdir(parents=True)
    root = _policy_root(directory / "perf_db" / "systems", current="0.32.0")
    if manifest_kind == "vendor":
        (directory / "manifest.json").write_text(json.dumps({"schema": "vendor-bundle"}))
    # A fitted snapshot's nearby hardware root is independently configured;
    # the snapshot identity never owned or packed it.
    if symlink:
        link = tmp_path / "linked-systems"
        link.symlink_to(root, target_is_directory=True)
        root = link
    later = _policy_root(tmp_path / "later-policy", current="0.35.0")
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend_version="current", systems_paths=[str(root), str(later)])
    if command == "predict":
        assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8
    else:
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        assert result.selected_candidates[0].metrics["completed_requests"] == 8


def test_packed_policy_filter_recognizes_symlinks_and_preserves_other_roots(packed_capacity_request, tmp_path):
    from aisim_core.sdk.version_policy import _alias_policy_roots

    raw, _ = packed_capacity_request
    snapshot = raw["engine"]["workers"]["aggregated"]["timing"]["estimator_config"]["state_snapshot"]["path"]
    link = tmp_path / "linked-packed-hardware"
    link.symlink_to(Path(snapshot) / "perf_db" / "systems", target_is_directory=True)
    roots = [str(tmp_path / "first-policy"), str(link), str(tmp_path / "second-policy")]
    assert _alias_policy_roots(roots) == (roots[0], roots[2])


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("timing_type", ["fixed", "polynomial"])
@pytest.mark.parametrize("roots", [None, "default", "custom-default"])
def test_default_custom_companion_uses_hardware_without_composition(tmp_path, monkeypatch, command, timing_type, roots):
    from aisim_core.sdk import memory

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "prefill", "0.32.0", backend="vllm")
    policy = _policy_root(tmp_path / "prefill-policy", current="0.32.0")
    custom = _policy_root(tmp_path / "decode-hardware", current="0.35.0")
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version="current")
    raw["engine"]["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={"systems_paths": [str(policy)], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
    )
    timing = (
        {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0} if timing_type == "fixed" else {"type": "polynomial"}
    )
    raw["engine"]["workers"]["decode"].update(parallelism=deepcopy(_DECODE_SHAPE), timing=timing)
    if roots is not None:
        raw["engine"]["systems_paths"] = ["default"] if roots == "default" else [str(custom), "default"]
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cold-cache"))
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_systems_path",
        lambda: pytest.fail("snapshot companion composed operation tables"),
    )
    seen = []
    estimate = memory.estimate_num_gpu_blocks

    def record(*args, **kwargs):
        seen.append((kwargs["backend_version"], kwargs["systems_path"]))
        return estimate(*args, **kwargs)

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    expected_roots = (
        [str(custom), str(PACKAGED_SYSTEMS_DIR)] if roots == "custom-default" else [str(PACKAGED_SYSTEMS_DIR)]
    )
    # Recommend executes in a supervised child, so observe the real sizing
    # call in the parent as well as checking the child's cold offline replay.
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.decode_engine_args["num_gpu_blocks"] > 0
    if command == "predict":
        assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8
    else:
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        assert result.selected_candidates[0].metrics["completed_requests"] == 8
    assert seen and all(version == "0.32.0" and paths == expected_roots for version, paths in seen)


@pytest.mark.parametrize("backend_version", ["1.0", "current"])
@pytest.mark.parametrize("flat_root", [False, True])
def test_direct_standalone_fitted_replay_resolves_default_roots(
    tmp_path, learned_default_policy, backend_version, flat_root
):
    from aisim.runner import _materialize_engine_execution_spec

    model = _synthetic_alias_model(tmp_path)
    artifact = _frozen_forest(tmp_path / "forest.json", "aggregated")
    raw = _planner_request(None, mode="aggregated")
    raw["engine"].update(model=model, backend_version=backend_version, systems_paths=[str(learned_default_policy)])
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        kv_cache={"block_size": _BLOCK},
        timing={
            "estimation_mode": "fpm_learned",
            "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
        },
    )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        control = runner.run(spec)
        args = deepcopy(spec.backend_deployment.agg_engine_args)
        # Direct SDK clients may hand replay the symbolic default without
        # passing it through prediction compilation first.
        args["timing_model"]["config"]["systems_paths"] = ["default"]
        if flat_root:
            args["timing_model"]["config"].pop("systems_paths")
            args["systems_path"] = "default"
        direct = replace(spec, backend_deployment=replace(spec.backend_deployment, agg_engine_args=args))
        wire = _materialize_engine_execution_spec(direct, trace_block_size=_BLOCK, record_per_request=True)
        timing = wire["spec"]["engine"]["rank"]["timing_model"]["config"]
        actual = runner.run(direct)
        if flat_root:
            assert timing["systems_paths"] == []
            assert timing["capacity_systems_paths"] == ["default"]
        else:
            assert timing["systems_paths"] == [str(learned_default_policy)]
        assert timing["capacity_backend_version"] == "1.0"
    finally:
        runner.close()
    assert actual.metrics["completed_requests"] == control.metrics["completed_requests"] == 8
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert actual.metrics[metric] == control.metrics[metric]


def test_standalone_fitted_capacity_preserves_flat_hardware_root(tmp_path, monkeypatch):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim_core.sdk import memory

    model = _synthetic_alias_model(tmp_path)
    artifact = _frozen_forest(tmp_path / "forest.json", "aggregated")
    hardware = _policy_root(tmp_path / "hardware", current="0.32.0")
    config = {
        "model": model,
        "system": _SYSTEM,
        "backend": "vllm",
        "backend_version": "0.32.0",
        "worker_type": "aggregated",
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
    }
    raw = {
        "timing_model": {"type": "external", "provider": "aic", "config": config},
        "systems_path": str(hardware),
        "block_size": _BLOCK,
        "max_model_len": 256,
    }
    roots = []
    estimate = memory.estimate_num_gpu_blocks

    def record(*args, **kwargs):
        roots.append(kwargs["systems_path"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    monkeypatch.setattr(
        "aisim.sweeper.forward_pass_estimator.resolve_estimator_preflight",
        lambda *a, **k: pytest.fail("explicit flat hardware triggered ambient preflight"),
    )
    assert materialize_aic_num_gpu_blocks(raw)["num_gpu_blocks"] > 0
    assert roots == [[str(hardware)]]


def test_nested_learned_capacity_resolves_singular_timing_policy(tmp_path):
    from aisim.runner import _materialize_engine_execution_spec

    model = _synthetic_alias_model(tmp_path)
    artifact = _frozen_forest(tmp_path / "forest.json", "aggregated")
    hardware = _policy_root(tmp_path / "hardware", current="0.32.0")
    raw = _planner_request(None, mode="aggregated")
    raw["engine"].update(model=model, backend_version="0.32.0")
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={
            "estimation_mode": "fpm_learned",
            "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
        },
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
    )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    rank = wire["spec"]["engine"]["rank"]
    rank.pop("num_gpu_blocks")
    timing = rank["timing_model"]["config"]
    timing.update(backend_version="current", systems_path=str(hardware))
    timing.pop("systems_paths", None)
    timing.pop("capacity_backend_version", None)
    spec = replace(
        spec, backend_deployment=replace(spec.backend_deployment, backend_version=None, agg_engine_args={"rank": rank})
    )
    actual = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    config = actual["spec"]["engine"]["rank"]["timing_model"]["config"]
    assert config["backend_version"] == "current"
    assert config["capacity_backend_version"] == "0.32.0"


@pytest.mark.parametrize("root_field", ["systems_path", "systems_paths"])
@pytest.mark.parametrize("disagree", [False, True])
def test_nested_learned_replay_compares_effective_policy_roots(tmp_path, root_field, disagree):
    from aisim.runner import _materialize_engine_execution_spec

    model = _synthetic_alias_model(tmp_path)
    raw = _planner_request(None)
    raw["engine"].update(model=model, backend_version="0.32.0")
    for role, worker in raw["engine"]["workers"].items():
        artifact = _frozen_forest(tmp_path / f"{role}.json", role)
        worker.update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={
                "estimation_mode": "fpm_learned",
                "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
            },
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    overrides = {}
    for role in ("prefill", "decode"):
        policy = _policy_root(tmp_path / role, current="0.30.0" if role == "prefill" and disagree else "0.32.0")
        rank = wire["spec"]["engine"][role]["rank"]
        timing = rank["timing_model"]["config"]
        timing.pop("systems_paths", None)
        timing.update(
            backend_version="current", **{root_field: str(policy) if root_field == "systems_path" else [str(policy)]}
        )
        overrides[f"{role}_engine_args"] = {"rank": rank}
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version="current", **overrides))
    original = deepcopy(spec)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        if disagree:
            with pytest.raises(ForwardPassEstimatorResolutionError, match="inconsistent backend versions across roles"):
                runner.run(spec)
        else:
            assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()
    assert spec == original


@pytest.mark.parametrize("snapshot_role", ["prefill", "decode"])
@pytest.mark.parametrize("fixed_snapshot_capacity", [False, True])
@pytest.mark.parametrize("root_field", ["singular", "plural", "both"])
def test_external_snapshot_enumeration_sizes_both_orientations(
    tmp_path, monkeypatch, snapshot_role, fixed_snapshot_capacity, root_field
):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.sdk.memory import KVCacheEstimator
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, snapshot_role, "0.32.0", backend="vllm")
    policy = _policy_root(tmp_path / "policy", current="0.32.0")
    common = _policy_root(tmp_path / "common", current="0.35.0")
    timing = _snapshot_config(snapshot)
    if root_field == "singular":
        timing.pop("systems_paths", None)
        timing["systems_path"] = str(policy)
    else:
        timing["systems_paths"] = [str(policy)]
        if root_field == "both":
            timing["systems_path"] = str(common)
    versions = []
    build = KVCacheEstimator.from_request

    def record(cls, model, system, backend, backend_version=None, **kwargs):
        versions.append(backend_version)
        return build(model, system, backend, backend_version=backend_version, **kwargs)

    monkeypatch.setattr(KVCacheEstimator, "from_request", classmethod(record))
    companion = "decode" if snapshot_role == "prefill" else "prefill"
    config = SmartSearchConfig(
        search_space={
            "model_name": model,
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            "backend_version": "current",
            "deployment_mode": ["disagg"],
            "gpu_budget": 2,
            "systems_paths": [str(common)],
            **({f"{snapshot_role}_num_gpu_blocks": 1024} if fixed_snapshot_capacity else {}),
            f"{snapshot_role}_timing_model": {
                "type": "external",
                "provider": "aic",
                "config": timing,
            },
            f"{companion}_timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            "prefill_block_size": _BLOCK,
            "decode_block_size": _BLOCK,
            "parallel_independent_by_mode": {
                "disagg": {
                    f"{role}_{field}": [1]
                    for role in ("prefill", "decode")
                    for field in ("tp", "attention_dp", "moe_tp", "moe_ep", "replicas")
                }
            },
        },
        workload={"isl": 128, "osl": 16, "request_count": 8, "concurrency": 1},
    )
    [branch] = enumerate_branches(config)
    [pair] = branch.parallel_configs
    assert pair.prefill.shape.tp == pair.decode.shape.tp == 1
    assert pair.prefill.replicas == pair.decode.replicas == 1
    assert versions and set(versions) == {"0.32.0"}


@pytest.mark.parametrize("disagree", [False, True])
@pytest.mark.parametrize("omitted_defaults", [False, True])
def test_unknown_snapshot_inherits_previous_from_afd_pools(tmp_path, disagree, omitted_defaults):
    from aisim.runner import _materialize_engine_execution_spec

    raw, version = _snapshot_with_afd_companion(tmp_path, known_version=False)
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    pool = Path(raw["engine"]["systems_paths"][0])
    # Prefill's policy deliberately has no previous slot. Both AFD pools
    # advertise a distinct current and agree on their measured previous.
    doc = {"defaults": {"sglang": {"current": "unused-current", "previous": version}}}
    if disagree:
        doc["overrides"] = {_SYSTEM: {"sglang": {"current": "unused-current", "previous": "0.5.21"}}}
        decode = deepcopy(spec.backend_deployment.decode_engine_args)
        decode["afd"]["f_system"] = "b200_sxm"
        shutil.copy(PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml", pool)
    else:
        decode = spec.backend_deployment.decode_engine_args
    if omitted_defaults:
        decode = deepcopy(decode)
        decode["afd"].pop("routing_location", None)
        decode["afd"].pop("f_moe_ep_size", None)
        decode["afd"]["f_gpus_per_node"] = None
        metadata = deepcopy(spec.backend_deployment.performance_model_metadata)
        metadata["decode"].pop("hardware", None)
        metadata["decode"].pop("nextn", None)
        decode["aic_nextn"] = 0
        spec = replace(spec, backend_deployment=replace(spec.backend_deployment, performance_model_metadata=metadata))
    (pool / "query_versions.yaml").write_text(yaml.safe_dump(doc))
    spec = replace(
        spec, backend_deployment=replace(spec.backend_deployment, backend_version="previous", decode_engine_args=decode)
    )
    if disagree:
        with pytest.raises(ValueError, match="backend versions resolve differently across AFD pools"):
            _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    else:
        actual = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
        assert actual["spec"]["engine"]["prefill"]["rank"]["timing_model"]["config"]["backend_version"] == "unknown"
        runner = EngineReplayRunnerFactory().create(0)
        try:
            assert runner.run(spec).metrics["completed_requests"] == 8
        finally:
            runner.close()


@pytest.mark.parametrize("fixed", [False, True])
def test_replay_packed_snapshot_retains_authored_alias_policy(packed_capacity_request, tmp_path, fixed):
    raw, _ = packed_capacity_request
    raw = deepcopy(raw)
    policy = _policy_root(tmp_path / "replay-policy", current="0.32.0")
    raw["engine"].update(backend_version="current", systems_paths=[str(policy)])
    if fixed:
        raw["engine"]["workers"]["aggregated"]["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 1024}
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    args = deepcopy(spec.backend_deployment.agg_engine_args)
    # Keep the authored alias in a public ReplaySpec, as SDK callers can do.
    if not fixed:
        args.pop("num_gpu_blocks", None)
    spec = replace(
        spec,
        backend_deployment=replace(spec.backend_deployment, backend_version="current", agg_engine_args=args),
    )
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
        (policy / "query_versions.yaml").write_text("defaults: {vllm: {current: '0.30.0'}}\n")
        with pytest.raises(ValueError, match="conflict|resolve differently"):
            runner.run(spec)
    finally:
        runner.close()


@pytest.mark.parametrize("version", ["current", "next"])
def test_packed_policy_only_kv_relative_sdk_sweep(packed_capacity_request, tmp_path, version):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    raw, _ = packed_capacity_request
    policy = tmp_path / "kv-policy"
    policy.mkdir()
    (policy / "query_versions.yaml").write_text("defaults: {vllm: {current: '0.32.0'}}\n")
    path = raw["engine"]["workers"]["aggregated"]["timing"]["estimator_config"]["state_snapshot"]["path"]
    saved = {**_snapshot_config(path), "systems_paths": [str(policy)]}
    config = SmartSearchConfig(
        search_space={
            "model_name": raw["engine"]["model"],
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            "backend_version": version,
            "deployment_mode": ["agg"],
            "gpu_budget": 1,
            "systems_paths": [str(Path(path) / "perf_db" / "systems")],
            "agg_block_size": _BLOCK,
            "agg_timing_model": {"type": "external", "provider": "aic", "config": saved},
            "agg_max_num_batched_tokens": [8192],
            "agg_max_num_seqs": [256],
        },
        workload={"isl": 128, "osl": 16, "kv_load_ratio": 0.0001, "request_count": 8},
        sweep={"max_rounds": 1, "max_trials": 1, "algorithm": "random", "candidates_per_round": 1, "parallel_evals": 1},
        goal={"target": "throughput"},
    )
    config = SmartSearchConfig.model_validate(config.model_dump(mode="json"))
    sweeper = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False)
    control = config.model_copy(
        update={"search_space": config.search_space.model_copy(update={"backend_version": "0.32.0"})}
    )
    expected = sweeper.run(control)
    result = sweeper.run(config)
    assert result.counts.feasible == expected.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate], [reference] = result.selected_candidates, expected.selected_candidates
    assert candidate.metrics["completed_requests"] == reference.metrics["completed_requests"] == 8
    assert candidate.config["kv_load_capacity_tokens"] == reference.config["kv_load_capacity_tokens"] > 0
    for metric in ("mean_ttft_ms", "mean_tpot_ms"):
        assert candidate.metrics[metric] == reference.metrics[metric]


@pytest.mark.parametrize("capacity_version", ["0.32.0", "0.30.0", "current", None])
def test_native_standalone_learned_capacity_checks_authored_alias(tmp_path, monkeypatch, capacity_version):
    import hashlib

    from aisim import _runtime
    from aisim.runner import _materialize_engine_execution_spec
    from aisim_core.sdk import memory

    model = _synthetic_alias_model(tmp_path)
    artifact = _frozen_forest(tmp_path / "forest.json", "aggregated")
    hardware = _policy_root(tmp_path / "hardware", current="0.32.0")
    raw = _planner_request(None, mode="aggregated")
    raw["engine"].update(model=model, backend="vllm", backend_version="0.32.0", systems_paths=[str(hardware)])
    raw["engine"]["workers"]["aggregated"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={
            "estimation_mode": "fpm_learned",
            "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
        },
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
    )
    replay = prediction_to_replay_spec(_alias_prediction(raw))
    wire = _materialize_engine_execution_spec(replay, trace_block_size=_BLOCK, record_per_request=True)
    rank = wire["spec"]["engine"]["rank"]
    rank.pop("num_gpu_blocks")
    config = rank["timing_model"]["config"]
    config.update(backend_version="current", capacity_backend_version=capacity_version)
    wire["spec"]["engine"]["num_gpu_blocks_is_explicit"] = False
    # A real standalone artifact can bind this alias under a named policy.
    bound = json.loads(artifact.read_text())
    identity_config = {
        key: value for key, value in config.items() if key in ForwardPassPerfModelConfig.__dataclass_fields__
    }
    bound["metadata"] = {"identity": RustForwardPassPerfModel.learned_identity(identity_config)}
    artifact.write_text(json.dumps(bound))
    config["estimator_config"]["fpm_learned"]["source_sha256"] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    seen = []
    estimate = memory.estimate_num_gpu_blocks

    def record(*args, **kwargs):
        seen.append(kwargs["backend_version"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", record)
    if capacity_version == "0.30.0":
        with pytest.raises((ValueError, RuntimeError), match="capacity_backend_version.*conflicts"):
            _runtime.run_replay_json(json.dumps(wire))
        assert seen == []  # Reject before the native capacity callback.
    else:
        assert json.loads(_runtime.run_replay_json(json.dumps(wire)))["completed_requests"] == 8
        assert seen == ["0.32.0"]
    assert json.loads(artifact.read_text()) == bound


@pytest.mark.parametrize("timing_type", ["fixed", "polynomial"])
@pytest.mark.parametrize("requested", ["0.32.0", "current"])
def test_external_snapshot_companion_uses_first_hardware(tmp_path, monkeypatch, timing_type, requested):
    from aisim.sweeper import search as search_module
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk import memory
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "decode", "0.32.0", backend="vllm")
    policy = _policy_root(tmp_path / "policy", current="0.32.0")
    hardware_path = policy / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(hardware_path.read_text())
    spec["gpu"]["mem_capacity"] //= 2
    hardware_path.write_text(yaml.safe_dump(spec))
    metadata = default_systems_path()
    roots = [str(policy)]
    saved = {**_snapshot_config(snapshot), "systems_paths": roots}
    expected = memory.estimate_num_gpu_blocks(
        model,
        _SYSTEM,
        "vllm",
        "0.32.0",
        scheduler_block_size=_BLOCK,
        max_num_tokens=8192,
        max_batch_size=1,
        memory_fraction_kind="of_total",
        memory_fraction_value=0.9,
        systems_path=[metadata],
        gpu_memory_capacity_bytes_override=spec["gpu"]["mem_capacity"],
    )
    timing = {"type": timing_type}
    if timing_type == "fixed":
        timing.update(prefill_ms=1.0, decode_ms=1.0)
    prefill = _policy_root(tmp_path / "prefill-policy", current="0.35.0")
    (prefill / f"{_SYSTEM}.yaml").write_text(hardware_path.read_text())
    sizing_releases = []
    estimate = memory.estimate_num_gpu_blocks

    def estimate_capacity(*args, **kwargs):
        sizing_releases.append(kwargs["backend_version"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(memory, "estimate_num_gpu_blocks", estimate_capacity)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setattr(
        "aisim_core.data.default_systems.default_systems_path",
        lambda: pytest.fail("external snapshot companion composed operation data"),
    )
    config = SmartSearchConfig(
        search_space={
            "model_name": model,
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            "backend_version": requested,
            "deployment_mode": ["disagg"],
            "gpu_budget": 2,
            "systems_paths": [str(prefill)],
            "prefill_block_size": _BLOCK,
            "decode_block_size": _BLOCK,
            "prefill_timing_model": timing,
            "decode_timing_model": {"type": "external", "provider": "aic", "config": saved},
            "prefill_max_num_batched_tokens": [8192],
            "prefill_max_num_seqs": [1],
            "decode_max_num_batched_tokens": [8192],
            "decode_max_num_seqs": [256],
            "parallel_configs_by_mode": {
                "disagg": [
                    {
                        "prefill": {"tp": 1, "attention_dp": 1, "moe_tp": 1, "moe_ep": 1},
                        "decode": {"tp": 1, "attention_dp": 1, "moe_tp": 1, "moe_ep": 1},
                    }
                ]
            },
        },
        workload={"isl": 128, "osl": 16, "kv_load_ratio": 0.0001, "request_count": 8},
        sweep={"max_rounds": 1, "max_trials": 1, "algorithm": "random", "candidates_per_round": 1, "parallel_evals": 1},
        goal={"target": "throughput"},
    )
    config = SmartSearchConfig.model_validate(config.model_dump(mode="json"))
    deployments = []
    build = search_module.build_backend_deployment

    def record(*args, **kwargs):
        deployment = build(*args, **kwargs)
        deployments.append(deployment)
        return deployment

    monkeypatch.setattr(search_module, "build_backend_deployment", record)
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["prefill_kv_capacity_tokens"] == expected * _BLOCK
    assert deployments and all(item.prefill_engine_args["num_gpu_blocks"] == expected for item in deployments)
    assert candidate.metrics["completed_requests"] == 8
    assert sizing_releases and set(sizing_releases) == {"0.32.0"}


@pytest.mark.parametrize("disagree", [False, True])
@pytest.mark.parametrize("decode_version", ["current", "0.32.0"])
def test_op_level_snapshot_agreement_resolves_each_roles_saved_alias(tmp_path, disagree, decode_version):
    from aisim.sweeper.forward_pass_estimator import require_agreed_estimator_versions

    configs = {}
    for role, version in (("prefill", "current"), ("decode", decode_version)):
        policy = _policy_root(tmp_path / role, current="0.34.0" if disagree and role == "prefill" else "0.32.0")
        configs[role] = {
            "system": _SYSTEM,
            "backend": "vllm",
            "backend_version": version,
            "estimation_mode": "op_level",
            "systems_paths": [str(policy)],
        }
    saved = deepcopy(configs)
    if disagree:
        with pytest.raises(ForwardPassEstimatorResolutionError, match="inconsistent backend versions"):
            require_agreed_estimator_versions(configs)
    else:
        assert require_agreed_estimator_versions(configs) == "0.32.0"
    assert configs == saved


def test_snapshot_literal_search_pin_cannot_drift_before_candidate_build(tmp_path):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search import Sweeper

    model = _synthetic_alias_model(tmp_path)
    policy = _policy_root(tmp_path / "policy", current="0.32.0")
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "current", backend="vllm")
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"].update(model=model, backend_version="0.32.0", systems_paths=[str(policy)])
    config = SmartSearchConfig(
        search_space=_space(raw),
        workload={"isl": 128, "osl": 16, "concurrency": 1, "request_count": 8},
        goal={"target": "throughput"},
        sweep={"max_rounds": 1, "max_trials": 1, "algorithm": "random", "candidates_per_round": 1, "parallel_evals": 1},
    )
    assert config.search_space.backend_version == "0.32.0"
    (policy / "query_versions.yaml").write_text('defaults: {vllm: {current: "0.34.0"}}\n')
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 0
    assert any("inconsistent backend versions" in row.reason for row in result.candidates)


@pytest.mark.parametrize("capacity", ["recorded", "inferred"])
def test_rootless_recorded_capacity_needs_no_version_slot(tmp_path, monkeypatch, capacity):
    from aisim.sweeper import deploy, kv_load
    from aisim.sweeper.parallel_enum import ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.replay import ForwardPassEstimatorSpec, ReplaySpec
    from aisim.sweeper.sample import unroll_sample
    from aisim_core.sdk.perf_database import NoQueryableVersionsError

    model = _synthetic_alias_model(tmp_path)
    artifact = _frozen_forest(tmp_path / "forest.json", "aggregated")
    config = {
        "model": model,
        "system": "a100_sxm",
        "backend": "vllm",
        "backend_version": "previous",
        "worker_type": "aggregated",
        "kv_block_size": _BLOCK,
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
        "deployment_limits": {"max_kv_tokens": 4096} if capacity == "recorded" else {},
    }
    perf = RustForwardPassPerfModel.best_available(config)
    try:
        resolved = perf.diagnostics()["provenance"]["config"]
    finally:
        perf.close()
    space = SearchSpace(
        model_name=model, hardware_sku="a100_sxm", backend=["vllm"], deployment_mode=["agg"], agg_block_size=_BLOCK
    )
    shape = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    sample = unroll_sample(
        search_space=space,
        selection={
            "deployment_mode": "agg",
            "backend": "vllm",
            "agg_max_num_batched_tokens": 8192,
            "agg_max_num_seqs": 256,
        },
        parallel_config=shape,
    )
    estimator = ForwardPassEstimatorSpec(config=resolved, diagnostics={"readiness": "ready"})
    sample["forward_pass_estimators"] = {"agg": {"config": resolved}}
    monkeypatch.setattr(
        "aisim_core.sdk.version_policy.resolve_estimator_policy_alias",
        lambda *a, **k: pytest.fail("recorded capacity looked up a slot"),
    )

    # The imported Sweeper alias is the sizing boundary; inferred capacity must
    # still reach it and fail for the packaged A100 policy's absent previous.
    def no_slot(*args, **kwargs):
        raise NoQueryableVersionsError("no previous version")

    if capacity == "inferred":
        monkeypatch.setattr("aisim.sweeper.forward_pass_estimator.resolve_estimator_policy_alias", no_slot)
        with pytest.raises(NoQueryableVersionsError, match="previous"):
            kv_load._role_capacity_tokens(sample, role="agg", config=shape, backend_version="previous")
        with pytest.raises(NoQueryableVersionsError, match="previous"):
            deploy.build_backend_deployment(
                sample, backend_version="previous", forward_pass_estimators={"agg": estimator}
            )
    else:
        monkeypatch.setattr(
            "aisim.sweeper.forward_pass_estimator.resolve_estimator_policy_alias",
            lambda *a, **k: pytest.fail("recorded capacity looked up a slot"),
        )
        assert kv_load._role_capacity_tokens(sample, role="agg", config=shape, backend_version="previous") == 4096
        deployment = deploy.build_backend_deployment(
            sample, backend_version="previous", forward_pass_estimators={"agg": estimator}
        )
        runner = EngineReplayRunnerFactory().create(0)
        try:
            spec = ReplaySpec(
                backend_deployment=deployment,
                workload={"isl": 128, "osl": 16, "request_count": 8},
                goal={"target": "throughput"},
                concurrency=1,
            )
            result = runner.run(spec)
            assert result.metrics["completed_requests"] == 8
        finally:
            runner.close()


@pytest.mark.parametrize("nested", [False, True, None])
@pytest.mark.parametrize("inferred_capacity", [False, True])
def test_multi_root_replay_applies_rank_options_once(tmp_path, nested, inferred_capacity):
    from aisim.runner import _materialize_engine_execution_spec
    from aisim.sweeper.replay import BackendDeploymentSpec, ReplaySpec

    model = _synthetic_alias_model(tmp_path, moe=True)
    incomplete = _policy_root(tmp_path / "incomplete", current="0.35.0")
    complete = default_systems_path()
    args = {
        "aic_model_path": model,
        "aic_system": _SYSTEM,
        "aic_tp_size": 1,
        "max_model_len": 256,
        "max_num_batched_tokens": 8192,
        "max_num_seqs": 256,
        "block_size": _BLOCK,
        "aic_database_mode": "SILICON",
        "gpu_memory_utilization": 0.8,
        **({} if inferred_capacity else {"num_gpu_blocks": 1024}),
        "timing_model": {
            "type": "external",
            "provider": "aic",
            "config": {
                "model": model,
                "system": _SYSTEM,
                "backend": "vllm",
                "tp": 1,
                "attention_dp": 1,
                "worker_type": "aggregated",
                "kv_block_size": _BLOCK,
                "systems_paths": [str(incomplete), complete],
            },
        },
    }
    if nested:
        identity = {key: args.pop(key) for key in ("aic_model_path", "aic_system", "aic_tp_size")}
        args = {**identity, "rank": args}
    elif nested is None:
        args["rank"] = None
    deployment = BackendDeploymentSpec(
        deployment_mode="agg", backend="vllm", backend_version="current", agg_engine_args=args, num_workers=1
    )
    spec = ReplaySpec(
        backend_deployment=deployment,
        workload={"isl": 128, "osl": 16, "request_count": 8},
        goal={"target": "throughput"},
        concurrency=1,
    )
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    timing = wire.get("spec", wire)["engine"]["rank"]["timing_model"]["config"]
    assert timing["database_mode"] == "SILICON"
    assert timing["backend_version"] == "0.32.0"
    assert timing["systems_paths"] == [complete]
    runner = EngineReplayRunnerFactory().create(0)
    try:
        actual = runner.run(spec)
        control = runner.run(replace(spec, backend_deployment=replace(deployment, backend_version="0.32.0")))
        assert actual.metrics["completed_requests"] == control.metrics["completed_requests"] == 8
        for metric in ("mean_ttft_ms", "mean_tpot_ms"):
            assert actual.metrics[metric] == control.metrics[metric]
    finally:
        runner.close()


@pytest.mark.parametrize("root_field", ["systems_path", "systems_paths"])
def test_external_snapshot_policy_accepts_singular_root_at_preflight(tmp_path, root_field):
    from aisim.sweeper.search_space import _estimator_preflight_kwargs
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "decode", "0.32.0", backend="vllm")
    policy = _policy_root(tmp_path / "policy", current="0.32.0")
    saved = {**_snapshot_config(snapshot), root_field: str(policy) if root_field == "systems_path" else [str(policy)]}
    original = deepcopy(saved)
    space = SearchSpace(
        model_name=model,
        hardware_sku=_SYSTEM,
        backend=["vllm"],
        backend_version="current",
        deployment_mode=["disagg"],
        systems_paths=[str(policy)],
        prefill_timing_model={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        decode_timing_model={"type": "external", "provider": "aic", "config": saved},
    )
    assert _estimator_preflight_kwargs(space, "prefill", "vllm")["backend_version"] == "0.32.0"
    assert space.decode_timing_model["config"] == original


@pytest.mark.parametrize("explicit_version", [False, True])
def test_external_aic_deployment_version_reaches_native_capacity_and_replay(tmp_path, explicit_version):
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.parallel_enum import ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.replay import ReplaySpec
    from aisim.sweeper.sample import unroll_sample

    model = _synthetic_alias_model(tmp_path, moe=True)
    config = {
        "model": model,
        "system": _SYSTEM,
        "backend": "vllm",
        "systems_paths": [default_systems_path()],
        **({"backend_version": "0.32.0"} if explicit_version else {}),
    }
    original = deepcopy(config)
    space = SearchSpace(
        model_name=model,
        hardware_sku=_SYSTEM,
        backend=["vllm"],
        deployment_mode=["agg"],
        agg_block_size=_BLOCK,
        agg_timing_model={"type": "external", "provider": "aic", "config": config},
    )
    sample = unroll_sample(
        search_space=space,
        selection={
            "deployment_mode": "agg",
            "backend": "vllm",
            "agg_max_num_batched_tokens": 8192,
            "agg_max_num_seqs": 256,
        },
        parallel_config=ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1),
    )
    deployment = build_backend_deployment(sample, backend_version="0.32.0")
    assert deployment.agg_engine_args["num_gpu_blocks"] > 0
    assert deployment.agg_engine_args["timing_model"]["config"] == original
    runner = EngineReplayRunnerFactory().create(0)
    try:
        report = runner.run(
            ReplaySpec(
                backend_deployment=deployment,
                workload={"isl": 128, "osl": 16, "request_count": 8},
                goal={"target": "throughput"},
                concurrency=1,
            )
        )
        assert report.metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("requested", ["0.32.0", "current", "0.34.0"])
def test_external_snapshot_candidate_checks_requested_release(tmp_path, requested):
    from aisim.sweeper.parallel_enum import ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.sample import unroll_sample
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    model = _synthetic_alias_model(tmp_path)
    snapshot = _synthetic_alias_snapshot(tmp_path, model, "aggregated", "0.32.0", backend="vllm")
    policy = _policy_root(tmp_path / "policy", current="0.34.0")
    saved = {**_snapshot_config(snapshot), "systems_paths": [str(policy)]}
    original = deepcopy(saved)
    space = SearchSpace(
        model_name=model,
        hardware_sku=_SYSTEM,
        backend=["vllm"],
        backend_version=requested,
        deployment_mode=["agg"],
        agg_timing_model={"type": "external", "provider": "aic", "config": saved},
    )
    sample = unroll_sample(
        search_space=space,
        selection={
            "deployment_mode": "agg",
            "backend": "vllm",
            "agg_max_num_batched_tokens": 8192,
            "agg_max_num_seqs": 256,
        },
        parallel_config=ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1),
    )
    resolver = ForwardPassEstimatorResolver(space)
    if requested == "0.32.0":
        assert resolver.resolve_candidate(sample).deployment_version == "0.32.0"
    else:
        with pytest.raises(ForwardPassEstimatorResolutionError, match="inconsistent backend versions"):
            resolver.resolve_candidate(sample)
    assert space.agg_timing_model["config"] == original


@pytest.mark.parametrize("root_kind", ["missing", "file", "broken-symlink"])
def test_packed_capacity_rejects_invalid_explicit_hardware_root(packed_capacity_request, tmp_path, root_kind):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    raw, _ = packed_capacity_request
    path = raw["engine"]["workers"]["aggregated"]["timing"]["estimator_config"]["state_snapshot"]["path"]
    root = tmp_path / "hardware"
    if root_kind == "file":
        root.touch()
    elif root_kind == "broken-symlink":
        root.symlink_to(tmp_path / "missing", target_is_directory=True)
    config = {**_snapshot_config(path), "systems_paths": [str(root)]}
    with pytest.raises(ValueError, match="not a directory"):
        materialize_aic_num_gpu_blocks(
            {
                "timing_model": {"type": "external", "provider": "aic", "config": config},
                "block_size": _BLOCK,
                "max_model_len": 256,
            }
        )


@pytest.mark.parametrize("explicit_capacity", [False, True])
def test_standalone_fitted_capacity_ignores_flat_hardware_default(tmp_path, monkeypatch, explicit_capacity):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim.runner import _materialize_engine_execution_spec
    from aisim.sweeper.replay import BackendDeploymentSpec, ReplaySpec

    model = _synthetic_alias_model(tmp_path)
    artifact = _frozen_forest(tmp_path / "forest.json", "aggregated")
    for name in (
        "AISIM_DATASET",
        "AISIM_DATA_LOCAL",
        "AISIM_OP_LATENCY_LOCAL",
        "AISIM_OP_LATENCY_DATASET",
        "AICONFIGURATOR_SYSTEMS_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cold-cache"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    config = {
        "model": model,
        "system": _SYSTEM,
        "backend": "vllm",
        "backend_version": "0.32.0",
        "worker_type": "aggregated",
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
    }
    raw = {
        "timing_model": {"type": "external", "provider": "aic", "config": config},
        "systems_path": "default",
        "block_size": _BLOCK,
        "max_model_len": 256,
        **({"num_gpu_blocks": 1024} if explicit_capacity else {}),
    }
    lowered = materialize_aic_num_gpu_blocks(raw)
    assert lowered["num_gpu_blocks"] == 1024 if explicit_capacity else lowered["num_gpu_blocks"] > 0
    assert lowered["timing_model"]["config"]["systems_paths"] == []
    spec = ReplaySpec(
        backend_deployment=BackendDeploymentSpec(
            deployment_mode="agg", backend="vllm", backend_version="0.32.0", agg_engine_args=raw, num_workers=1
        ),
        workload={"isl": 128, "osl": 16, "request_count": 8},
        goal={"target": "throughput"},
        concurrency=1,
    )
    wire = _materialize_engine_execution_spec(spec, trace_block_size=_BLOCK, record_per_request=True)
    timing = wire.get("spec", wire)["engine"]["rank"]["timing_model"]["config"]
    assert timing["systems_paths"] == []
    if not explicit_capacity:
        assert timing["capacity_systems_paths"] == ["default"]
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("snapshot_role", ["prefill", "decode"])
@pytest.mark.parametrize(
    ("requested", "omit_external_version"),
    [(None, False), ("0.5.21", False), ("current", False), ("0.5.21", True)],
)
def test_external_snapshot_release_constrains_afd_pools(tmp_path, snapshot_role, requested, omit_external_version):
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.replay import ReplaySpec
    from aisim.sweeper.sample import unroll_sample
    from aisim.sweeper.sampler import RandomBranchSampler
    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    raw, _ = _snapshot_with_afd_companion(tmp_path, snapshot_version="0.5.21")
    pool_policy = Path(raw["engine"]["systems_paths"][0]) / "query_versions.yaml"
    pool_policy.write_text("defaults: {sglang: {current: '0.5.23', previous: '0.5.21'}}\n")
    model = raw["engine"]["model"]
    if snapshot_role == "decode":
        raw["engine"]["workers"] = {
            "decode": raw["engine"]["workers"]["prefill"],
            "prefill": raw["engine"]["workers"]["decode"],
        }
        snapshot = _synthetic_alias_snapshot(tmp_path, model, "decode", "0.5.21")
    else:
        snapshot = tmp_path / "prefill-snapshot"
    policy = Path(raw["engine"]["workers"][snapshot_role]["timing"]["systems_paths"][0])
    (policy / "query_versions.yaml").write_text("defaults: {sglang: {current: '0.5.21'}}\n")
    external = {
        "type": "external",
        "provider": "aic",
        "config": {**_snapshot_config(snapshot), "systems_paths": [str(policy)]},
    }
    if omit_external_version:
        external["config"].pop("backend_version")
    # Lower the AFD topology with a custom timing role, then supply its legacy
    # external AIC timing. It is intentionally outside the estimator map.
    raw["engine"]["workers"][snapshot_role]["timing"] = {"type": "fixed", "prefill_ms": 1, "decode_ms": 1}
    raw["engine"].pop("backend_version")
    afd_role = "decode" if snapshot_role == "prefill" else "prefill"
    for name in ("n_a_nodes", "n_f_nodes"):
        raw["engine"]["workers"][afd_role]["afd"].pop(name)
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 17
    smart = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    smart = smart.model_copy(
        update={
            "search_space": smart.search_space.model_copy(
                update={
                    f"{snapshot_role}_timing_model": external,
                    "backend_version": requested,
                    "kv_transfer_bytes_per_token": 1024,
                }
            )
        }
    )
    smart = type(smart).model_validate(smart.model_dump(mode="json"))
    [branch] = enumerate_branches(smart)
    suggestion = RandomBranchSampler(branch, seed=7).suggest(1)[0]
    sample = unroll_sample(
        search_space=smart.search_space, selection=suggestion.selection, parallel_config=suggestion.parallel_config
    )
    resolver = ForwardPassEstimatorResolver(smart.search_space)
    estimators = resolver.resolve_candidate(sample)
    assert snapshot_role not in estimators
    assert estimators.deployment_version == "0.5.21"
    if requested == "current":
        with pytest.raises(ForwardPassEstimatorResolutionError, match="AFD/snapshot"):
            resolver.resolve_afd_version(sample, estimators)
        return
    version = resolver.resolve_afd_version(sample, estimators)
    assert version == "0.5.21"
    deployment = build_backend_deployment(sample, backend_version=version, forward_pass_estimators=estimators)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        spec = ReplaySpec(
            backend_deployment=deployment,
            workload={"isl": 128, "osl": 16, "request_count": 8},
            goal={"target": "throughput"},
            concurrency=1,
        )
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()
