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
from aisim.sweeper.state_snapshot import SnapshotRole, _validate_fitted
from aisim_core.data.default_systems import default_systems_path
from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel
from aisim_core.sdk.perf_database import resolve_query_version
from tests.private_configs import require_model_config
from tests.unit.data.test_ensure_op_latency import native_dataset  # noqa: F401

pytestmark = pytest.mark.unit

_MODEL = "Qwen/Qwen3-0.6B"
_SYSTEM = "h200_sxm"
_BLOCK = 16
_SLOWER = 1.5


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
    packed_root = str(snapshots[name] / "perf_db" / "systems")
    assert (space.systems_paths_for("agg") == [packed_root]) == (name == "packed")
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
    assert space.systems_paths_for("decode") == [str(snapshots["decode"] / "perf_db" / "systems")]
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


def _replay(prediction_config: dict | CorePredictionConfig):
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


def _packed_without_policy(tmp_path, worker):
    current = resolve_query_version(_SYSTEM, "vllm", "current")
    custom = tmp_path / "systems"
    custom.mkdir()
    for entry in Path(default_systems_path()).iterdir():
        if entry.name != "query_versions.yaml":
            (custom / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    model = _native(worker, systems_paths=(str(custom),), backend_version=current)
    packed = _moved(_calibrate(model, worker), tmp_path, worker, include_perf_db=True)
    assert not (packed / "perf_db" / "systems" / "query_versions.yaml").exists()
    return current, packed


def test_packed_agg_capacity_in_mixed_mode_search(tmp_path):
    from aisim.sweeper.config import SmartSearchConfig, Workload
    from aisim.sweeper.search_space import enumerate_branches

    current, packed = _packed_without_policy(tmp_path, "aggregated")

    def branches(version):
        space = SearchSpace(
            model_name=_MODEL,
            hardware_sku=_SYSTEM,
            deployment_mode=["agg", "disagg"],
            gpu_budget=2,
            backend=["vllm"],
            backend_version=version,
            role_estimator_controls={"agg": {"estimator_config": {"state_snapshot": {"path": str(packed)}}}},
        )
        workload = Workload(isl=128, osl=16, concurrency=4, request_count=8)
        config = SmartSearchConfig(search_space=space, workload=workload)
        return {branch.deployment_mode: branch.parallel_configs for branch in enumerate_branches(config)}

    literal = branches(current)
    assert set(literal) == {"agg", "disagg"}
    assert branches("current") == literal


@pytest.mark.parametrize("shared", [False, True])
def test_referenced_interpolation_capacity_without_operation_tables(tmp_path, shared):
    from tests.unit.sdk.test_fpm_forward import _median_pair_request
    from tests.unit.sdk.test_fpm_state_snapshot import _interpolation_stream

    release = "0.32.0"
    base, _, _ = _median_pair_request(tmp_path, "vllm", model_path=_MODEL, version=release, tp=1)
    root = tmp_path / "systems"
    (root / "query_versions.yaml").write_text("defaults:\n  vllm: {current: 0.32.0}\n")
    raw = _request(None, mode="disaggregated")
    engine = raw["engine"]
    engine.update(backend="vllm", hardware="gb300", context_length=1024)
    workers = engine["workers"]
    for role, worker in workers.items():
        worker.update(parallelism=deepcopy(_DECODE_SHAPE), kv_cache={"block_size": _BLOCK})
        if role == "prefill" and not shared:
            continue
        data = base.to_dict()
        data.update(worker_type=role, kv_block_size=_BLOCK)
        data["estimator_config"]["correction"] = {"mode": "fixed", "min_observations": 3}
        model = RustForwardPassPerfModel.best_available(ForwardPassPerfModelConfig(**data))
        model.tune_with_fpms(_interpolation_stream(model, 11, 60, 0.8))
        snapshot = _moved(model, tmp_path, role, include_perf_db=False)
        worker["timing"] = {
            "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
            "systems_paths": [str(root)],
        }
    # Keep an ordinary estimator in the search so its alias stays independent.
    if shared:
        engine["mode"] = {"choices": ["aggregated", "disaggregated"]}
        workers["aggregated"] = {"parallelism": deepcopy(_DECODE_SHAPE)}
        raw["optimizer"]["max_trials"] = 2
    raw["traffic"]["source"]["input_tokens"] = 640
    raw["traffic"]["load"]["concurrency"] = 1
    for version in (release, "current", "next"):
        engine["backend_version"] = version
        assert _space(raw).requested_backend_version("vllm") == version
        assert _planner_run(raw).counts.feasible == (2 if shared else 1)


def test_packed_decode_capacity_uses_validated_version_without_local_policy(tmp_path):
    current, packed = _packed_without_policy(tmp_path, "decode")

    raw = _request(packed, mode="disaggregated", role="decode")
    raw["engine"].update(backend="vllm", backend_version=current)
    [literal] = _planner_run(raw).selected_candidates
    raw["engine"]["backend_version"] = "current"
    assert _space(raw).requested_backend_version("vllm") == "current"
    [candidate] = _planner_run(raw).selected_candidates
    for role in ("prefill", "decode"):
        assert candidate.config["forward_pass_estimators"][role]["config"]["backend_version"] == current
    assert candidate.metrics["mean_tpot_ms"] == literal.metrics["mean_tpot_ms"]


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
    worker: str,
    kinds=("prefill", "decode", "mixed"),
    *,
    cross_rank: bool = False,
    synthetic_observations: bool = False,
    **overrides,
) -> RustForwardPassPerfModel:
    """A planner's regression for an unknown deployment: hardware, version and
    shape unknown, its limits recorded. It observes every forward pass
    `_PLANNER_SLOWER` times slower than the op-level estimate; `cross_rank`
    adds two-rank passes on which one rank prefills while the other decodes.
    `synthetic_observations` uses a hand-specified positive surface instead."""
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
    reference = None if synthetic_observations else _native(worker, estimator_config={}, backend_version="0.30.0")

    def observed_ms(rank):
        if reference is not None:
            return reference.estimate_forward_pass_time_ms([rank]) * _PLANNER_SLOWER
        scheduled = rank["scheduled_requests"]
        return (
            2.0
            + 4e-4 * scheduled["sum_prefill_tokens"]
            + 2e-5 * scheduled["sum_decode_kv_tokens"]
            + 1e-2 * scheduled["num_decode_requests"]
        )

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
            # A positive synthetic surface isolates geometry/selection regressions
            # from optional operation measurements and private model fixtures.
            rank["wall_time"] = observed_ms(rank) / 1000.0
            iterations.append([rank])
        if cross_rank:
            ranks = [{**_scheduled(*shapes[kind]), "dp_rank": rank} for rank, kind in enumerate(("prefill", "decode"))]
            slowest = max(observed_ms(rank) for rank in ranks)
            ranks[0]["wall_time"] = slowest / 1000.0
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


@pytest.mark.parametrize(
    ("fitted", "saved", "other", "system"),
    [
        ("prefill", "0.30.0", "ordinary", _SYSTEM),
        ("decode", "0.30.0", "ordinary", _SYSTEM),
        ("decode", "previous", "ordinary", _SYSTEM),
        ("decode", "previous", "ordinary", "unknown"),
        ("decode", "unknown", "ordinary", _SYSTEM),
        ("decode", "0.30.0", "unavailable", _SYSTEM),
        ("decode", "0.30.0", "conflict", _SYSTEM),
    ],
)
def test_predict_omitted_pd_version_checks_snapshot_before_catalog(
    tmp_path, synthetic_alias_data, fitted, saved, other, system
):
    root = synthetic_alias_data
    raw = _request(None, mode="disaggregated")
    engine = raw["engine"]
    engine.update(backend="vllm", systems_paths=[str(root)])
    for role, worker in engine["workers"].items():
        worker["parallelism"] = {key: value for key, value in _DECODE_SHAPE.items() if key != "preset"}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
        if role != fitted and other != "conflict":
            continue
        model = _planner(
            role,
            kinds=(role,),
            system=system,
            backend_version=saved if role == fitted else "0.32.0",
            tp=1,
            pp=1,
            attention_dp=1,
            synthetic_observations=True,
        )
        snapshot = _moved(model, tmp_path, role, include_perf_db=False)
        worker["timing"] = {
            "systems_paths": [str(root)],
            "estimation_mode": "fpm_regression",
            "fallback_policy": "deny",
            "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
        }
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    config = CorePredictionConfig.model_validate(prediction)
    if other == "conflict":
        with pytest.raises(ValueError, match="common backend_version.*0.30.0.*0.32.0"):
            prediction_to_replay_spec(config)
        return
    if other == "unavailable":
        # The policy still advertises previous, but the ordinary peer has no data for it.
        for family in ("gemm", "attention"):
            shutil.rmtree(root / f"data/{_SYSTEM}/{family}/vllm/0.30.0")
        with pytest.raises(ValueError, match="no timing data.*0.30.0"):
            prediction_to_replay_spec(config)
        return

    expected = "0.32.0" if saved == "unknown" else "0.30.0"
    deployment = prediction_to_replay_spec(config).backend_deployment
    assert deployment.backend_version == expected
    assert getattr(deployment, f"{fitted}_engine_args")["timing_model"]["config"]["backend_version"] == saved
    omitted = _replay(config)
    engine["backend_version"] = expected
    literal = _replay(prediction)
    assert omitted.metrics["completed_requests"] == literal.metrics["completed_requests"] == 8
    assert omitted.metrics["mean_ttft_ms"] == literal.metrics["mean_ttft_ms"]


def test_inferred_version_cannot_supply_an_omitted_engine_setting(planner_snapshots):
    from aisim_core.ais_perf_model import AisPerfModelError

    raw = _planner_request(planner_snapshots["decode"])
    [candidate] = _planner_run(raw).selected_candidates
    prediction = deepcopy(candidate.prediction_config)
    engine = prediction["engine"]
    engine.pop("backend_version", None)
    engine["workers"]["prefill"]["hardware"] = _SYSTEM
    entries = engine["ais_perf_model"] = []
    for role in ("prefill", "decode"):
        timing = engine["workers"][role].pop("timing", {})
        timing.pop("type", None)
        entries.append({**timing, "worker_type": role})

    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    version = spec.backend_deployment.backend_version
    assert version and version != "unknown"
    entries[1]["backend_version"] = version
    with pytest.raises(AisPerfModelError, match="backend_version.*does not set it"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    engine["backend_version"] = version
    assert _replay(prediction).metrics["completed_requests"] == 8


def test_predict_checks_entry_before_restoring_unknown_snapshot_version(planner_snapshots):
    from aisim_core.ais_perf_model import AisPerfModelError

    raw = _request(None)
    prediction = {"engine": raw["engine"], "traffic": raw["traffic"]}
    engine = prediction["engine"]
    engine["workers"]["aggregated"]["kv_cache"] = {"block_size": _BLOCK}
    engine["backend"] = "vllm"
    entry = engine["ais_perf_model"] = {
        "from": {"state_snapshot": {"path": str(planner_snapshots["aggregated"])}},
        "estimation_mode": "fpm_regression",
        "fallback_policy": "deny",
    }
    release = resolve_query_version(_SYSTEM, "vllm", "previous")
    for version in ("previous", release):
        engine["backend_version"] = entry["backend_version"] = version
        spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
        assert spec.backend_deployment.backend_version == release
        assert spec.backend_deployment.agg_engine_args["timing_model"]["config"]["backend_version"] == "unknown"
        assert _replay(prediction).metrics["completed_requests"] == 8

    engine["backend_version"] = "previous"
    for mismatch in (release, "unknown"):
        entry["backend_version"] = mismatch
        with pytest.raises(AisPerfModelError, match="backend_version.*previous"):
            prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))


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


def _gemma_decode_request(tmp_path, release, *, synthetic_observations=False, saved_system=_SYSTEM):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    # Gemma 4 has release-dependent cache geometry. Fixed prefill contributes
    # no release, even when its own root would pick a different one.
    checkpoint = tmp_path / "gemma"
    checkpoint.mkdir()
    name = str(checkpoint)
    config = dict(
        architectures=["Gemma4ForConditionalGeneration"],
        hidden_size=1024,
        intermediate_size=2048,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=256,
        vocab_size=1024,
        max_position_embeddings=8192,
        layer_types=["full_attention"] * 2,
        global_head_dim=128,
        num_global_key_value_heads=2,
        attention_k_eq_v=False,
        sliding_window=128,
        per_layer_config={str(i): {"head_dim": 128, "num_key_value_heads": 8} for i in range(2)},
    )
    (checkpoint / "config.json").write_text(json.dumps(config))
    model = _planner(
        "decode",
        kinds=("decode",),
        model=name,
        system=saved_system,
        backend_version=release,
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=synthetic_observations,
    )
    snapshot = _moved(model, tmp_path, "decode", include_perf_db=False)
    raw = _request(snapshot, mode="disaggregated", role="decode")
    engine = raw["engine"]
    hardware = tmp_path / "hardware"
    hardware.mkdir()
    shutil.copy(PACKAGED_SYSTEMS_DIR / f"{_SYSTEM}.yaml", hardware)
    (hardware / "query_versions.yaml").write_text(yaml.safe_dump({"defaults": {"vllm": {"current": release}}}))
    engine.update(model=name, backend="vllm", kv_transfer={"bandwidth_gb_per_second": 5})
    workers = engine["workers"]
    workers["prefill"]["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    workers["decode"]["timing"].update(
        estimation_mode="fpm_regression", fallback_policy="deny", systems_paths=[str(hardware)]
    )
    return raw, hardware


@pytest.mark.parametrize(
    ("release", "expected", "unversioned_prefill"),
    [("0.32.0", 8192, False), ("0.26.0", 2048, False), ("0.26.0", 2048, True)],
)
def test_snapshot_alias_sizes_both_caches_and_transfer_at_the_saved_release(
    tmp_path, release, expected, unversioned_prefill
):
    raw, hardware = _gemma_decode_request(tmp_path, release)
    engine = raw["engine"]
    workers = engine["workers"]
    if unversioned_prefill:
        prefill = _planner(
            "prefill", kinds=("prefill",), model=engine["model"], system=_SYSTEM, tp=1, pp=1, attention_dp=1
        )
        path = _moved(prefill, tmp_path, "prefill", include_perf_db=False)
        workers["prefill"]["timing"] = {
            "estimation_mode": "fpm_regression",
            "fallback_policy": "deny",
            "estimator_config": {"state_snapshot": {"path": str(path)}},
        }
        # Recommend must size automatic transfers at the decode release
        # without changing the prefill estimator's saved identity.
        for version in (release, "current"):
            engine["backend_version"] = version
            [candidate] = _planner_run(raw).selected_candidates
            assert candidate.config["backend_version"] == release
            assert candidate.config["forward_pass_estimators"]["prefill"]["config"]["backend_version"] == "unknown"
            replay = _replay(candidate.prediction_config)
            assert replay.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]
    if release == "0.32.0":
        # A shared hardware-only root cannot resolve aliases by consulting operation tables.
        engine["systems_paths"] = [str(hardware)]
    for worker in workers.values():
        worker["kv_cache"] = {
            "block_size": _BLOCK,
            "capacity": {"type": "fixed", "blocks": 4096},
            "host_offload": {"num_host_blocks": 1024},
            "bytes_per_token": "auto",
        }
    for version in (release, "current"):
        engine["backend_version"] = version
        prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
        deployment = prediction_to_replay_spec(prediction).backend_deployment
        assert deployment.backend_version == release
        for args in (deployment.prefill_engine_args, deployment.decode_engine_args):
            assert args["kv_transfer_bytes_per_token"] == expected
            assert args["kv_cache_bytes_per_token"] == expected


@pytest.mark.parametrize("slot", ["current", "previous"])
@pytest.mark.parametrize("kv_dtype, expected", [("bfloat16", 2048), ("fp8", 1024)])
def test_gemma_transfer_uses_role_hardware(tmp_path, kv_dtype, expected, slot):
    raw, hardware = _gemma_decode_request(tmp_path, "0.26.0", synthetic_observations=True)
    engine = raw["engine"]
    engine["systems_paths"] = [str(hardware)]
    engine["kvcache_quant_mode"] = kv_dtype
    # Refit decode with the deployed dtype; the prefill identity deliberately
    # records no hardware, release or KV dtype.
    decode = _planner(
        "decode",
        kinds=("decode",),
        model=engine["model"],
        system=_SYSTEM,
        backend_version="0.26.0",
        tp=1,
        pp=1,
        attention_dp=1,
        kvcache_quant_mode=kv_dtype,
        synthetic_observations=True,
    )
    decode_path = _moved(decode, tmp_path, "decode-dtype", include_perf_db=False)
    engine["workers"]["decode"]["timing"]["estimator_config"]["state_snapshot"]["path"] = str(decode_path)
    prefill = _planner(
        "prefill",
        kinds=("prefill",),
        model=engine["model"],
        system="unknown",
        tp=1,
        pp=1,
        attention_dp=1,
        kvcache_quant_mode="unknown",
        synthetic_observations=True,
    )
    path = _moved(prefill, tmp_path, "prefill", include_perf_db=False)
    engine["workers"]["prefill"]["timing"] = {
        "estimation_mode": "fpm_regression",
        "fallback_policy": "deny",
        "estimator_config": {"state_snapshot": {"path": str(path)}},
    }
    policy = {"current": "0.26.0"} if slot == "current" else {"current": "0.32.0", "previous": "0.26.0"}
    (hardware / "query_versions.yaml").write_text(yaml.safe_dump({"defaults": {"vllm": policy}}))
    engine["context_length"] = 8192
    raw["traffic"]["source"]["input_tokens"] = 4096
    engine["kv_transfer"]["bandwidth_gb_per_second"] = 0.05
    for version in (slot, "0.26.0"):
        engine["backend_version"] = version
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [r.reason for r in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.config["backend_version"] == "0.26.0"
        assert candidate.config["forward_pass_estimators"]["prefill"]["config"]["backend_version"] == "unknown"
        assert candidate.config["forward_pass_estimators"]["prefill"]["config"]["system"] == "unknown"
        assert candidate.config["forward_pass_estimators"]["prefill"]["config"]["kvcache_quant_mode"] == "unknown"
        prediction = CorePredictionConfig.model_validate(candidate.prediction_config)
        deployment = prediction_to_replay_spec(prediction).backend_deployment
        assert deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == expected
        from aisim.sweeper.deploy import build_backend_deployment
        from aisim.sweeper.replay import ForwardPassEstimatorSpec

        estimators = {
            role: ForwardPassEstimatorSpec(**value)
            for role, value in candidate.config["forward_pass_estimators"].items()
        }
        recommended = build_backend_deployment(
            candidate.config,
            backend_version="0.26.0",
            forward_pass_estimators=estimators,
        )
        assert recommended.prefill_engine_args["kv_transfer_bytes_per_token"] == expected
        replay = _replay(prediction)
        for metric in ("mean_ttft_ms", "mean_tpot_ms"):
            assert replay.metrics[metric] == candidate.metrics[metric]


@pytest.mark.parametrize("system", [_SYSTEM, "h100_pcie"])
def test_gemma_transfer_uses_explicit_default(tmp_path, monkeypatch, system):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from tests.unit.sdk.database.test_dirless_next_load import _write_gemm

    raw, hardware = _gemma_decode_request(tmp_path, "0.30.0", synthetic_observations=True)
    engine = raw["engine"]
    engine["backend_version"] = "previous"
    workers = engine["workers"]
    (hardware / "query_versions.yaml").write_text("defaults:\n  vllm: {current: 0.32.0, previous: 0.30.0}\n")
    prefill = _planner(
        "prefill", kinds=("prefill",), model=engine["model"], tp=1, pp=1, attention_dp=1, synthetic_observations=True
    )
    path = _moved(prefill, tmp_path, "prefill", include_perf_db=False)
    workers["prefill"].update(
        hardware=system,
        timing={
            "estimation_mode": "fpm_regression",
            "fallback_policy": "deny",
            "estimator_config": {"state_snapshot": {"path": str(path)}},
        },
    )
    for worker in workers.values():
        worker["kv_cache"] = {"block_size": _BLOCK}

    if system == "h100_pcie":
        # This SKU has no default tables. Only the ambient root has a synthetic
        # collection describing the stock vLLM 0.30.0 image.
        shutil.copy(PACKAGED_SYSTEMS_DIR / f"{system}.yaml", hardware)
        _write_gemm(hardware, system, "0.30.0")
        sidecar = hardware / "data" / system / "gemm/vllm/0.30.0/collection_meta.yaml"
        sidecar.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "runtime": {
                        "framework": "vllm",
                        "version": "0.30.0",
                        "image": "vllm/vllm-openai:v0.30.0",
                        "image_digest": "sha256:8a69ffad015f138d7170c4ddc429e230a3bc1c1719f67e14324749df200a4b90",
                    },
                    "tables": {"gemm_perf": {"rows": 2, "status": "complete"}},
                }
            )
        )
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(hardware))
    # The fitted prefill knows neither hardware nor release. Geometry uses
    # the deployed GPU, the decode release, and the prefill's selected root.
    stock_root = "default" if system == _SYSTEM else str(hardware)
    for root in ("default", str(hardware)):
        workers["prefill"]["timing"]["systems_paths"] = [root]
        request = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
        result = _planner_run(raw)
        if root != stock_root:
            with pytest.raises(ValueError, match="stock collection"):
                prediction_to_replay_spec(request)
            assert result.counts.feasible == 0
            assert any("stock collection" in (r.reason or "") for r in result.candidates)
            continue

        deployment = prediction_to_replay_spec(request).backend_deployment
        # Two full layers x K and V x eight heads x 128 elements x two bytes.
        assert deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 8192
        assert result.counts.feasible == 1, [r.reason for r in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.config["backend_version"] == "0.30.0"
        resolved = candidate.config["forward_pass_estimators"]["prefill"]["config"]
        assert resolved["system"] == resolved["backend_version"] == "unknown"
        assert resolved["systems_paths"] == [default_systems_path() if root == "default" else root]
        replay = _replay(candidate.prediction_config)
        assert replay.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
def test_memory_only_worker_uses_hardware_policy(tmp_path, monkeypatch, synthetic_alias_data, timing):
    from aisim_core.sdk import perf_database

    root = _hardware_policy(tmp_path, "0.32.0")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", root)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "empty"))
    raw = _request(None)
    engine = raw["engine"]
    engine["backend"] = "vllm"
    worker = engine["workers"]["aggregated"]
    worker["timing"] = {"type": timing}
    if timing == "fixed":
        worker["timing"].update(prefill_ms=1.0, decode_ms=1.0)
    blocks = []
    for version in (None, "current", "next", "0.32.0"):
        if version is not None:
            engine["backend_version"] = version
        pred = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
        deployment = prediction_to_replay_spec(pred).backend_deployment
        blocks.append(deployment.agg_engine_args["num_gpu_blocks"])
        assert _replay(pred).metrics["completed_requests"] == 8
    assert blocks[0] > 0 and len(set(blocks)) == 1
    # An ordinary timing estimator still needs operation tables.
    assert perf_database.get_version_slots(_SYSTEM, "vllm", root) is None
    with pytest.raises(ValueError, match="cannot resolve alias"):
        resolve_query_version(_SYSTEM, "vllm", "current", systems_paths=[root])


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("empty_cache", [False, True])
def test_companion_capacity_uses_environment_root(tmp_path, monkeypatch, timing, empty_cache):
    if empty_cache:
        monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
        monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "empty"))
    raw, hardware = _gemma_decode_request(tmp_path, "0.26.0", synthetic_observations=True)
    spec = hardware / f"{_SYSTEM}.yaml"
    data = yaml.safe_load(spec.read_text())
    data["gpu"]["mem_capacity"] = 136 << 30
    spec.write_text(yaml.safe_dump(data))
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(hardware))
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=512)
    raw["traffic"]["source"]["input_tokens"] = 384
    workers = engine["workers"]
    workers["decode"]["timing"].pop("systems_paths")
    if timing == "polynomial":
        workers["prefill"]["timing"] = {"type": "polynomial"}
    for worker in workers.values():
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
    workers["prefill"]["kv_cache"] = {"block_size": _BLOCK, "capacity": {"memory_fraction": 0.031075}}
    workers["decode"]["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}

    def run(request):
        prediction = CorePredictionConfig.model_validate({"engine": request["engine"], "traffic": request["traffic"]})
        direct = prediction_to_replay_spec(prediction).backend_deployment.prefill_engine_args["num_gpu_blocks"]
        for worker in request["engine"]["workers"].values():
            worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        [candidate] = _planner_run(request).selected_candidates
        exported = CorePredictionConfig.model_validate(candidate.prediction_config)
        blocks = prediction_to_replay_spec(exported).backend_deployment.prefill_engine_args["num_gpu_blocks"]
        assert blocks == direct
        assert candidate.metrics["mean_ttft_ms"] == _replay(exported).metrics["mean_ttft_ms"]
        return blocks, candidate.metrics["mean_ttft_ms"]

    explicit = deepcopy(raw)
    explicit["engine"]["systems_paths"] = [str(hardware)]
    assert run(raw) == run(explicit)


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("listed", [False, True])
def test_snapshot_version_sizes_automatic_prefill_capacity(tmp_path, timing, listed, monkeypatch):
    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.sdk import perf_database

    monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)
    release = "0.26.0"
    raw, _ = _gemma_decode_request(tmp_path, release)
    engine = raw["engine"]
    # The engine policy would select a newer release than the decode snapshot.
    root = tmp_path / "engine"
    root.mkdir()
    for entry in Path(default_systems_path()).iterdir():
        if entry.name != "query_versions.yaml":
            (root / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    policy = {"defaults": {"vllm": {"current": "0.32.0", "previous": release}}}
    if not listed:
        del policy["defaults"]["vllm"]["previous"]
    (root / "query_versions.yaml").write_text(yaml.safe_dump(policy))
    engine.update(context_length=512, systems_paths=[str(root)])
    raw["traffic"]["source"]["input_tokens"] = 384
    workers = engine["workers"]
    if timing == "polynomial":
        workers["prefill"]["timing"] = {"type": "polynomial"}
    for worker in workers.values():
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
    # At this fraction the wrong release leaves too little KV for a single input.
    workers["prefill"]["kv_cache"] = {"block_size": _BLOCK, "capacity": {"memory_fraction": 0.03002}}
    workers["decode"]["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}

    blocks = []
    for version in (release, "current"):
        engine["backend_version"] = version
        prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
        deployment = prediction_to_replay_spec(prediction).backend_deployment
        assert deployment.prefill_engine_args["timing_model"]["type"] == timing
        assert deployment.decode_engine_args["timing_model"]["config"]["backend_version"] == release
        blocks.append(deployment.prefill_engine_args["num_gpu_blocks"])
        assert _replay(prediction).metrics["completed_requests"] == 8
        recommendation = deepcopy(raw)
        for worker in recommendation["engine"]["workers"].values():
            worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        assert _planner_run(recommendation).counts.feasible == 1

        # An ordinary aggregate keeps its own alias in a mixed search.
        mixed = recommendation["engine"]
        mixed["mode"] = {"choices": ["aggregated", "disaggregated"]}
        mixed["workers"]["aggregated"] = {"parallelism": deepcopy(_DECODE_SHAPE)}
        config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(recommendation))
        assert config.search_space.requested_backend_version("vllm") == version
        if not listed and version == release:
            with pytest.raises(perf_database.UnlistedQueryVersionError, match=release):
                enumerate_branches(config)
            continue
        assert {branch.deployment_mode for branch in enumerate_branches(config)} == {"agg", "disagg"}
    assert blocks[1] == blocks[0]
    if not listed:
        # With a shared root only the literal matches the recorded release.
        shared = deepcopy(raw)
        shared_engine = shared["engine"]
        shared_engine["workers"]["decode"]["timing"].pop("systems_paths")
        for worker in shared_engine["workers"].values():
            worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        shared_engine["backend_version"] = release
        result = _planner_run(shared)
        assert result.counts.feasible == 1
        _check_deployment_capacity(result.selected_candidates[0].config, release, blocks[0])
        shared_engine["backend_version"] = "current"
        with pytest.raises(ValueError, match="resolves to.*0.32.0.*0.26.0"):
            _space(shared)

        engine["backend_version"] = release
        workers["decode"].pop("timing")
        ordinary = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
        with pytest.raises(perf_database.UnlistedQueryVersionError, match=release):
            prediction_to_replay_spec(ordinary)


def _check_deployment_capacity(config, release, blocks):
    from aisim.sweeper import build_backend_deployment
    from aisim.sweeper.replay import ForwardPassEstimatorSpec
    from aisim_core.sdk.perf_database import UnlistedQueryVersionError

    # A caller can provide the canonical estimators separately from the sample.
    sample = deepcopy(config)
    saved = sample.pop("forward_pass_estimators")
    estimators = {name: ForwardPassEstimatorSpec(**spec) for name, spec in saved.items()}
    built = build_backend_deployment(sample, backend_version=release, forward_pass_estimators=estimators)
    assert built.prefill_engine_args["num_gpu_blocks"] == blocks

    # A stale sample cannot authorize an unlisted version without a snapshot.
    sample["forward_pass_estimators"] = saved
    sample["decode_timing_model"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    with pytest.raises(UnlistedQueryVersionError, match=release):
        build_backend_deployment(sample, backend_version=release)


def _hardware_policy(tmp_path, version, **aliases):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    root = tmp_path / "policy"
    root.mkdir()
    shutil.copy(PACKAGED_SYSTEMS_DIR / f"{_SYSTEM}.yaml", root)
    policy = {"defaults": {"vllm": {"current": version, **aliases}}}
    (root / "query_versions.yaml").write_text(yaml.safe_dump(policy))
    return str(root)


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("heterogeneous", [False, True])
def test_mixed_search_with_shared_hardware_only_root(tmp_path, timing, heterogeneous):
    release = "0.32.0"
    model = _planner("decode", kinds=("decode",), system=_SYSTEM, backend_version=release, tp=1, pp=1, attention_dp=1)
    raw = _planner_request(_moved(model, tmp_path, "decode", include_perf_db=False))
    engine = raw["engine"]
    raw["optimizer"]["max_trials"] = 2
    engine.update(
        mode={"choices": ["aggregated", "disaggregated"]}, systems_paths=[_hardware_policy(tmp_path, release)]
    )
    workers = engine["workers"]
    workers["aggregated"] = {"parallelism": deepcopy(_DECODE_SHAPE), "timing": {"systems_paths": ["default"]}}
    workers["prefill"]["parallelism"] = deepcopy(_DECODE_SHAPE)
    workers["prefill"]["timing"] = {"type": timing}
    if timing == "fixed":
        workers["prefill"]["timing"].update(prefill_ms=1.0, decode_ms=1.0)
    if heterogeneous:
        engine["hardware"] = "b200_sxm"
        for role in ("prefill", "decode"):
            workers[role]["hardware"] = _SYSTEM
    for version in (release, "current"):
        engine["backend_version"] = version
        space = _space(raw)
        assert space.requested_backend_version("vllm") == version
        assert space.systems_paths_for("prefill") == space.systems_paths_for("decode")
        result = _planner_run(raw)
        assert result.counts.feasible == 2, [r.reason for r in result.candidates]
        for candidate in result.selected_candidates:
            assert _replay(candidate.prediction_config).metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


def test_predict_transfer_rejects_conflicting_snapshot_releases(tmp_path):
    raw, _ = _gemma_decode_request(tmp_path, "0.32.0")
    engine = raw["engine"]
    engine["backend_version"] = "current"
    prefill = _planner(
        "prefill",
        kinds=("prefill",),
        model=engine["model"],
        system=_SYSTEM,
        backend_version="0.30.0",
        tp=1,
        pp=1,
        attention_dp=1,
    )
    path = _moved(prefill, tmp_path, "prefill", include_perf_db=False)
    engine["workers"]["prefill"]["timing"] = {
        "estimation_mode": "fpm_regression",
        "fallback_policy": "deny",
        "systems_paths": [_hardware_policy(tmp_path, "0.30.0")],
        "estimator_config": {"state_snapshot": {"path": str(path)}},
    }
    for worker in engine["workers"].values():
        worker["kv_cache"] = {"block_size": _BLOCK}
    prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
    with pytest.raises(ValueError, match="different backend versions across roles.*0.30.0.*0.32.0"):
        prediction_to_replay_spec(prediction)


def test_hardware_alias_agreement_uses_each_roles_policy(tmp_path):
    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolutionError
    from aisim.sweeper.replay import ForwardPassEstimatorSpec
    from aisim.sweeper.state_snapshot import resolve_hardware_version_alias, resolve_snapshot_version

    prefill = _hardware_policy(tmp_path, "0.32.0", previous="0.30.0")
    (tmp_path / "other").mkdir()
    decode = _hardware_policy(tmp_path / "other", "0.30.0")
    role = dict(system=_SYSTEM, backend="vllm", roots=[prefill], role="prefill")
    assert resolve_hardware_version_alias("previous", **role) == "0.30.0"
    assert resolve_snapshot_version("current", "0.32.0", **role) == "0.32.0"
    with pytest.raises(ValueError, match="previous.*0.30.0.*prefill.*0.32.0"):
        resolve_snapshot_version("previous", "0.32.0", **role)

    space = SearchSpace(
        model_name=_MODEL,
        hardware_sku=_SYSTEM,
        backend=["vllm"],
        deployment_mode=["disagg"],
        systems_paths=[prefill],
        role_estimator_controls={"decode": {"systems_paths": [decode]}},
    )
    resolver = ForwardPassEstimatorResolver(space)
    sample = {"backend": "vllm", "hardware_sku": _SYSTEM, "deployment_mode": "disagg"}
    spec = ForwardPassEstimatorSpec(config={"backend_version": "current"})
    assert resolver.resolved_role_version(sample, "prefill", spec) == "0.32.0"
    assert resolver.resolved_role_version(sample, "decode", spec) == "0.30.0"
    assert spec.backend_version == "current"
    with pytest.raises(ForwardPassEstimatorResolutionError, match="resolves differently"):
        resolver.resolve_deployment_alias(sample, "current", roles=("prefill", "decode"))


@pytest.mark.parametrize("source", ["list", "set", "iterator", "edited"])
def test_sdk_checks_effective_snapshot_alias_before_search(tmp_path, source):
    from aisim.sweeper.search import Sweeper
    from aisim.sweeper.state_snapshot import validate_snapshot_aliases

    fitted = _planner("decode", kinds=("decode",), system=_SYSTEM, backend_version="0.30.0", tp=1, pp=1, attention_dp=1)
    path = _moved(fitted, tmp_path, "decode", include_perf_db=False)
    hardware = _hardware_policy(tmp_path, "0.32.0", previous="0.30.0")
    fixed = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    if source != "edited":
        modes = {"list": list, "set": set, "iterator": iter}[source]

        def direct_space(version):
            return SearchSpace(
                model_name=_MODEL,
                hardware_sku=_SYSTEM,
                deployment_mode=modes(["disagg"]),
                backend=["vllm"],
                backend_version=version,
                systems_paths=[hardware],
                prefill_timing_model=fixed,
                role_estimator_controls={"decode": {"estimator_config": {"state_snapshot": {"path": str(path)}}}},
            )

        space = direct_space("previous")
        assert space.deployment_mode == ["disagg"]
        assert space.backend_version == "previous"
        assert space.state_snapshot_role("decode") is not None
        with pytest.raises(ValueError, match="current.*0.32.0.*decode.*0.30.0"):
            direct_space("current")
        return

    raw = _planner_request(path)
    raw["engine"].update(backend_version="0.30.0", systems_paths=[hardware])
    raw["engine"]["workers"]["prefill"].update(parallelism=deepcopy(_DECODE_SHAPE), timing=fixed)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    resolver = ForwardPassEstimatorResolver(config.search_space)
    sample = dict(
        deployment_mode="disagg",
        backend="vllm",
        hardware_sku=_SYSTEM,
        decode_tp=1,
        decode_pp=1,
        decode_attention_dp=1,
        decode_moe_tp=1,
        decode_moe_ep=1,
        decode_block_size=_BLOCK,
        prefill_timing_model=fixed,
    )
    assert resolver.resolve_candidate(sample)["decode"].backend_version == "0.30.0"
    sweeper = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False)
    for request in ("current", {"vllm": "current"}):
        config.search_space.backend_version = request
        with pytest.raises(ValueError, match="current.*0.32.0.*decode.*0.30.0"):
            validate_snapshot_aliases(config.search_space, sample)
        with pytest.raises(ValueError, match="current.*0.32.0.*decode.*0.30.0"):
            resolver.resolve_candidate(sample)
        with pytest.raises(ValueError, match="current.*0.32.0.*decode.*0.30.0"):
            sweeper.run(config)
    config.search_space.backend_version = "previous"
    assert resolver.resolve_candidate(sample)["decode"].backend_version == "0.30.0"
    assert sweeper.run(config).counts.feasible == 1


def test_unknown_snapshot_hardware_uses_sdk_field_validation(tmp_path):
    fitted = _planner("decode", kinds=("decode",), backend_version="0.30.0", tp=1, pp=1, attention_dp=1)
    path = _moved(fitted, tmp_path, "decode", include_perf_db=False)
    root = _hardware_policy(tmp_path, "0.32.0", previous="0.30.0")
    request = dict(
        model_name=_MODEL,
        deployment_mode=["disagg"],
        backend=["vllm"],
        systems_paths=[root],
        role_estimator_controls={"decode": {"estimator_config": {"state_snapshot": {"path": str(path)}}}},
    )
    for hardware, field in (
        ({}, "hardware_sku"),
        ({"hardware_sku": [_SYSTEM]}, "hardware_sku"),
        ({"hardware_sku": _SYSTEM, "decode_hardware_sku": [_SYSTEM]}, "decode_hardware_sku"),
    ):
        for version in ("0.30.0", "previous", "current"):
            with pytest.raises(ValidationError) as error:
                SearchSpace(**request, backend_version=version, **hardware)
            assert error.value.errors()[0]["loc"] == (field,)

    # The SDK accepts UTF-8 bytes as a string. Still check the resolved release.
    assert SearchSpace(**request, hardware_sku=_SYSTEM.encode(), backend_version="previous").hardware_sku == _SYSTEM
    with pytest.raises(ValidationError, match="current.*0.32.0.*decode.*0.30.0"):
        SearchSpace(**request, hardware_sku=_SYSTEM.encode(), backend_version="current")


def test_known_snapshot_resolves_version_alias_in_role_hardware_policy(tmp_path, planner_snapshots, monkeypatch):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk.perf_database import get_version_slots

    hardware = tmp_path / "hardware-only"
    hardware.mkdir()
    shutil.copy(PACKAGED_SYSTEMS_DIR / f"{_SYSTEM}.yaml", hardware)
    (hardware / "query_versions.yaml").write_text("defaults:\n  vllm: {current: 0.19.0, previous: 0.18.0}\n")
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "empty"))
    assert get_version_slots(_SYSTEM, "vllm", str(hardware)) is None
    assert get_version_slots(_SYSTEM, "vllm", str(hardware), snapshot_backed=True)["current"] == "0.19.0"

    raw = _planner_request(planner_snapshots["known"])
    raw["engine"].update(backend_version="0.19.0", kv_transfer={"bandwidth_gb_per_second": 50})
    raw["engine"]["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={"estimator_config": {"state_snapshot": {"path": str(planner_snapshots["prefill-unknown-kv"])}}},
    )
    for worker in raw["engine"]["workers"].values():
        worker["timing"]["systems_paths"] = [str(hardware)]
    [literal] = _planner_run(raw).selected_candidates
    prediction = deepcopy(literal.prediction_config)
    prediction["engine"]["systems_paths"] = [str(hardware)]
    for alias in ("current", "next"):
        raw["engine"]["backend_version"] = alias
        [candidate] = _planner_run(raw).selected_candidates
        assert candidate.config["forward_pass_estimators"]["decode"]["config"]["backend_version"] == "0.19.0"
        prediction["engine"]["backend_version"] = alias
        replay = _replay(prediction)
        for metric in ("mean_ttft_ms", "mean_tpot_ms"):
            assert replay.metrics[metric] == literal.metrics[metric] == candidate.metrics[metric]

    raw["engine"]["backend_version"] = "previous"
    with pytest.raises(ValueError, match="previous.*0.18.0.*decode.*0.19.0"):
        _space(raw)
    prediction["engine"]["backend_version"] = "previous"
    with pytest.raises(ValueError, match="previous.*0.18.0.*decode.*0.19.0"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))

    # Reload the same root as a frozen baseline. An override has no next release.
    override = {"overrides": {_SYSTEM: {"vllm": {"current": "0.20.0", "previous": "0.19.0"}}}}
    (hardware / "query_versions.yaml").write_text(yaml.safe_dump(override))
    for alias, message in (
        ("current", "current.*0.20.0.*decode.*0.19.0"),
        ("next", "cannot resolve engine[.]backend_version='next'.*decode"),
    ):
        raw["engine"]["backend_version"] = alias
        prediction["engine"]["backend_version"] = alias
        with pytest.raises(ValueError, match=message):
            _space(raw)
        with pytest.raises(ValueError, match=message):
            prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))


@pytest.mark.parametrize("first, second", [("0.32.0", "0.19.0"), ("0.19.0", "0.32.0")])
def test_snapshot_rejects_duplicate_policy_keys(tmp_path, planner_snapshots, first, second):
    root = _hardware_policy(tmp_path, "0.19.0")
    raw = _planner_request(planner_snapshots["known"])
    raw["engine"].update(backend_version="current", systems_paths=[root])
    fixed = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    raw["engine"]["workers"]["prefill"].update(parallelism=deepcopy(_DECODE_SHAPE), timing=fixed)
    space = _space(raw)
    assert space.backend_version == "current"
    assert space.state_snapshot_role("decode").identity["backend_version"] == "0.19.0"
    policy = Path(root) / "query_versions.yaml"
    policy.write_text(f"defaults:\n  vllm: {{current: {first}, current: {second}}}\n")
    with pytest.raises(ValueError, match="query_versions.yaml.*duplicate YAML key.*current"):
        _space(raw)


@pytest.mark.parametrize("mode", ["interpolation", "op_level"])
def test_referenced_replay_discovers_new_fleet_version(tmp_path, mode):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from tests.unit.sdk.database.test_dirless_next_load import _write_gemm
    from tests.unit.sdk.test_fpm_forward import _median_pair_request
    from tests.unit.sdk.test_fpm_state_snapshot import _interpolation_stream

    def exported(folder, release):
        folder.mkdir()
        if mode == "op_level":
            system, other = _SYSTEM, "gb300"
            root = Path(_hardware_policy(folder, release))
            shutil.copy(PACKAGED_SYSTEMS_DIR / f"{other}.yaml", root)
            (root / "data").mkdir()
            (root / "data" / system).symlink_to(
                Path(default_systems_path()) / "data" / system, target_is_directory=True
            )
            model = _calibrate(_native("aggregated", backend_version=release, systems_paths=[str(root)]), "aggregated")
        else:
            system, other = "gb300", _SYSTEM
            base, _, _ = _median_pair_request(folder, "vllm", model_path=_MODEL, version=release, tp=1)
            root = folder / "systems"
            (root / "query_versions.yaml").write_text("defaults:\n  vllm: {current: 0.32.0}\n")
            shutil.copy(PACKAGED_SYSTEMS_DIR / f"{other}.yaml", root)
            # Sizing an interpolation snapshot probes for a directory-less next
            # when this GPU has only older operation tables.
            _write_gemm(root, system, "0.30.0")
            if release == "0.34.0":
                _write_gemm(root, other, release)
            config = base.to_dict()
            config.update(worker_type="aggregated", kv_block_size=_BLOCK)
            config["estimator_config"]["correction"] = {"mode": "fixed", "min_observations": 3}
            model = RustForwardPassPerfModel.best_available(ForwardPassPerfModelConfig(**config))
            model.tune_with_fpms(_interpolation_stream(model, 11, 60, 0.8))
        ref = _moved(model, folder, "snapshot", include_perf_db=False)
        raw = _planner_request(ref, mode="aggregated")
        raw["engine"].update(backend_version=release, hardware=system, context_length=1024, systems_paths=[str(root)])
        raw["traffic"]["source"]["input_tokens"] = 640
        raw["traffic"]["load"]["concurrency"] = 1
        [candidate] = _planner_run(raw).selected_candidates
        return deepcopy(candidate.prediction_config), root, other

    prediction, root, other = exported(tmp_path / "old", "0.32.0")
    prediction["engine"]["backend_version"] = "current"
    assert _replay(prediction).metrics["completed_requests"] == 8

    _write_gemm(root, other, "0.34.0")
    if mode == "interpolation":
        # The first next must admit the new snapshot at compilation as well
        # as reject the stale one. Keep both requests on the original root.
        matching, _, _ = exported(tmp_path / "new", "0.34.0")
        matching["engine"].update(backend_version="next", systems_paths=[str(root)])
        matching["engine"]["workers"]["aggregated"]["timing"]["systems_paths"] = [str(root)]
        assert _replay(matching).metrics["completed_requests"] == 8
    prediction["engine"]["backend_version"] = "next"
    with pytest.raises(ValueError, match="next.*0.34.0.*0.32.0"):
        _replay(prediction)


@pytest.mark.parametrize(
    "first, initial",
    [("current", "0.30.0"), ("current", "0.26.0"), ("previous", "0.30.0"), ("previous", "0.26.0"), ("next", "0.30.0")],
)
def test_refreshing_next_after_snapshot_lookup(tmp_path, first, initial):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk import perf_database

    model = tmp_path / "llama"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "head_dim": 64,
                "torch_dtype": "bfloat16",
                "hidden_size": 256,
                "intermediate_size": 512,
                "max_position_embeddings": 4096,
                "vocab_size": 1024,
            }
        )
    )
    fitted = _planner(
        "decode",
        kinds=("decode",),
        model=str(model),
        system=_SYSTEM,
        backend_version="0.30.0",
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
    )
    raw = _planner_request(_moved(fitted, tmp_path, "decode", include_perf_db=False))
    raw["engine"]["model"] = str(model)
    root = (
        _hardware_policy(tmp_path, "0.31.0", previous="0.30.0")
        if first == "previous"
        else _hardware_policy(tmp_path, "0.30.0")
    )
    raw["engine"].update(backend_version=first, systems_paths=[root])
    raw["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [root]
    fixed = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    raw["engine"]["workers"]["prefill"].update(parallelism=deepcopy(_DECODE_SHAPE), timing=fixed)
    assert _space(raw).backend_version == first

    # Sizing the fixed companion with existing tables used to prime next,
    # even when the only authored request was current or previous.
    folder = Path("data") / _SYSTEM / "gemm" / "vllm" / initial
    data = Path(root) / folder
    data.mkdir(parents=True)
    table = pa.table(
        {
            "m": [128],
            "n": [256],
            "k": [256],
            "latency": [0.01],
            "gemm_dtype": ["bfloat16"],
            "kernel_source": ["synthetic"],
        }
    )
    pq.write_table(table, data / "gemm_perf.parquet")
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    sweeper = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False)
    result = sweeper.run(config)
    assert result.counts.feasible == 1, [r.reason for r in result.candidates]

    # Populate the same root without changing the policy that the snapshot read.
    folder = Path("data") / _SYSTEM / "gemm" / "vllm" / "0.32.0"
    data = Path(root) / folder
    data.mkdir(parents=True)
    pq.write_table(table, data / "gemm_perf.parquet")
    previous = perf_database.explicit_systems_paths()
    try:
        # Only an actual next lookup has a cached fleet result to invalidate.
        if first == "next":
            perf_database.set_systems_paths([root])
        paths = None if first == "next" else [root]
        assert perf_database.get_database(_SYSTEM, "vllm", "next", systems_paths=paths).version == "0.32.0"
        raw["engine"]["backend_version"] = "next"
        with pytest.raises(ValueError, match="next.*0.32.0.*decode.*0.30.0"):
            _space(raw)
        with pytest.raises(ValueError, match="next.*0.32.0.*decode.*0.30.0"):
            config.search_space.backend_version = "next"
            sweeper.run(config)
    finally:
        perf_database.restore_systems_paths(previous)


@pytest.mark.parametrize("spelling", ["singular", "plural", "iterator", "local-default", "composed-default"])
@pytest.mark.parametrize("matching", [True, False])
def test_sdk_snapshot_alias_uses_configured_hardware_policy(
    tmp_path, planner_snapshots, monkeypatch, spelling, matching
):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    def policy(name, current):
        root = tmp_path / name
        root.mkdir()
        shutil.copy(PACKAGED_SYSTEMS_DIR / f"{_SYSTEM}.yaml", root)
        (root / "query_versions.yaml").write_text(yaml.safe_dump({"defaults": {"vllm": {"current": current}}}))
        return str(root)

    monkeypatch.chdir(tmp_path)
    # The singular field always names a local path. Only a plural entry can
    # select the composed default dataset, even if a local "default" exists.
    configured = policy("default" if spelling == "local-default" else "configured", "0.19.0" if matching else "0.32.0")
    ambient = policy("ambient", "0.32.0" if matching else "0.19.0")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", ambient)
    composed = configured if spelling == "composed-default" else ambient
    monkeypatch.setattr("aisim_core.data.default_systems.default_systems_path", lambda: composed)
    paths = {
        "singular": {"systems_path": configured},
        "plural": {"systems_paths": [configured]},
        "iterator": {"systems_paths": iter([configured])},
        "local-default": {"systems_path": "default"},
        "composed-default": {"systems_paths": ["default"]},
    }[spelling]
    request = dict(
        model_name=_MODEL,
        hardware_sku=_SYSTEM,
        deployment_mode=["disagg"],
        backend=["vllm"],
        backend_version="current",
        prefill_timing_model={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        role_estimator_controls={
            "decode": {"estimator_config": {"state_snapshot": {"path": str(planner_snapshots["known"])}}}
        },
        **paths,
    )
    if matching:
        expected = "default" if spelling == "composed-default" else configured
        assert SearchSpace(**request).systems_paths_for("decode") == [expected]
    else:
        with pytest.raises(ValueError, match="current.*0.32.0.*decode.*0.19.0"):
            SearchSpace(**request)


def _mixed_afd_request(tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    model = "Qwen/Qwen3-30B-A3B"
    require_model_config(model)
    current = resolve_query_version(_SYSTEM, "sglang", "current")
    prefill = _planner(
        "prefill",
        kinds=("prefill",),
        model=model,
        system=_SYSTEM,
        backend="sglang",
        backend_version=current,
        tp=1,
        pp=1,
        attention_dp=1,
        kv_block_size=1,
    )
    snapshot = _moved(prefill, tmp_path, "prefill", include_perf_db=False)
    hardware = tmp_path / "hardware"
    hardware.mkdir()
    shutil.copy(PACKAGED_SYSTEMS_DIR / f"{_SYSTEM}.yaml", hardware)
    (hardware / "query_versions.yaml").write_text(yaml.safe_dump({"defaults": {"sglang": {"current": current}}}))
    raw = _request(snapshot, mode="disaggregated", role="prefill")
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 17
    engine = raw["engine"]
    engine.update(model=model, backend="sglang", backend_version=current)
    workers = engine["workers"]
    workers["prefill"]["parallelism"] = deepcopy(_DECODE_SHAPE)
    workers["prefill"]["timing"]["systems_paths"] = [str(hardware)]
    workers["decode"] = {"type": "afd", "afd": {"tp_a": 1, "a_batch_size": 18, "num_microbatches": 3}}
    return raw, hardware, current


@pytest.mark.parametrize("source", ["engine", "worker", "unused"])
def test_mixed_afd_export_keeps_active_default(tmp_path, monkeypatch, source):
    raw, _, _ = _mixed_afd_request(tmp_path)
    engine = raw["engine"]
    engine.update(backend_version="current", systems_paths=["default"])
    selected = default_systems_path()
    if source != "engine":
        roots = ["default"] if source == "worker" else [selected]
        engine["workers"]["decode"]["timing"] = {"systems_paths": roots}
    if source == "unused":
        _switch_to_empty_cache(tmp_path, monkeypatch)
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    _switch_to_empty_cache(tmp_path, monkeypatch)
    replay = _replay(candidate.prediction_config)
    assert replay.metrics["completed_requests"] == 8
    assert replay.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]
    exported = candidate.prediction_config["engine"]
    # Only the AFD worker owns the selected root, including when it
    # inherited the default token from the engine.
    assert exported["workers"]["decode"]["timing"]["systems_paths"] == [selected]
    assert exported["systems_paths"] == ["default"]


def test_mixed_afd_compares_snapshot_release_with_decode_pools(tmp_path):
    raw, hardware, current = _mixed_afd_request(tmp_path)
    engine = raw["engine"]
    workers = engine["workers"]
    [literal] = _planner_run(raw).selected_candidates

    prediction = deepcopy(literal.prediction_config)
    prediction["engine"]["backend_version"] = "current"
    timing = prediction["engine"]["workers"]["prefill"]["timing"]
    timing["systems_paths"] = [str(hardware)]
    engine["backend_version"] = "current"
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.prediction_config["engine"]["backend_version"] == current
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    assert deployment.backend_version == current
    assert deployment.prefill_engine_args["timing_model"]["config"]["backend_version"] == current
    assert candidate.metrics["mean_ttft_ms"] == literal.metrics["mean_ttft_ms"]

    # The prefill policy can accept an alias that the A/F pools resolve differently.
    alternate = tmp_path / "alternate"
    alternate.mkdir()
    shutil.copy(hardware / f"{_SYSTEM}.yaml", alternate)
    policy = {"defaults": {"sglang": {"current": "0.99.0", "previous": current}}}
    (alternate / "query_versions.yaml").write_text(yaml.safe_dump(policy))
    workers["prefill"]["timing"]["systems_paths"] = timing["systems_paths"] = [str(alternate)]
    # A matching A/F policy cannot override an inconsistent companion policy.
    with pytest.raises(ValueError, match="current.*0.99.0.*prefill"):
        _space(raw)
    with pytest.raises(ValueError, match="current.*0.99.0.*prefill"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))

    engine["backend_version"] = prediction["engine"]["backend_version"] = "previous"
    rejected = _planner_run(raw)
    assert rejected.counts.feasible == 0
    assert any("inconsistent backend versions" in (record.reason or "") for record in rejected.candidates)
    with pytest.raises(ValueError, match="AFD pools resolve.*snapshot records"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))


def _synthetic_afd_request(tmp_path, synthetic_alias_data, *, snapshot_version="0.5.21"):
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Authored tiny MoE and synthetic timing rows; this checks selection, not accuracy.
    model = tmp_path / "moe"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3MoeForCausalLM"],
                "model_type": "qwen3_moe",
                "hidden_size": 8,
                "intermediate_size": 16,
                "moe_intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "vocab_size": 16,
                "max_position_embeddings": 256,
                "torch_dtype": "bfloat16",
            }
        )
    )
    timing = tmp_path / "sglang"
    timing.mkdir()
    shutil.copy(synthetic_alias_data / f"{_SYSTEM}.yaml", timing)
    spec = yaml.safe_load((timing / f"{_SYSTEM}.yaml").read_text())
    spec["node"]["num_gpus_per_node"] = 1
    (timing / f"{_SYSTEM}.yaml").write_text(yaml.safe_dump(spec))
    (timing / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.23, previous: 0.5.21}}\n")
    for family in ("gemm", "attention"):
        shutil.copytree(
            synthetic_alias_data / f"data/{_SYSTEM}/{family}/vllm/0.32.0",
            timing / f"data/{_SYSTEM}/{family}/sglang/0.5.23",
        )
    moe = timing / f"data/{_SYSTEM}/moe/sglang/0.5.23/moe_perf.parquet"
    moe.parent.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "moe_dtype": "bfloat16",
                    "num_tokens": n,
                    "hidden_size": 8,
                    "inter_size": 16,
                    "topk": 1,
                    "num_experts": 2,
                    "moe_tp_size": 1,
                    "moe_ep_size": 1,
                    "distribution": "uniform",
                    "kernel_source": "default",
                    "latency": 1.0,
                }
                for n in (1, 4, 8, 128)
            ]
        ),
        moe,
    )
    hardware = tmp_path / "afd-hardware"
    hardware.mkdir()
    shutil.copy(timing / f"{_SYSTEM}.yaml", hardware)
    (hardware / "query_versions.yaml").write_text(
        yaml.safe_dump({"defaults": {"sglang": {"current": snapshot_version, "previous": "0.5.23"}}})
    )
    fitted = _planner(
        "prefill",
        kinds=("prefill",),
        model=str(model),
        system=_SYSTEM,
        backend="sglang",
        backend_version=snapshot_version,
        tp=1,
        pp=1,
        attention_dp=1,
        kv_block_size=1,
        synthetic_observations=True,
    )
    raw = _request(_moved(fitted, tmp_path, "afd-prefill", include_perf_db=False), mode="disaggregated", role="prefill")
    engine = raw["engine"]
    engine.update(
        model=str(model), backend="sglang", backend_version="current", systems_paths=[str(hardware)], context_length=256
    )
    engine["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        kv_cache={"block_size": 1, "capacity": {"type": "fixed", "blocks": 16384}},
    )
    engine["workers"]["decode"] = {
        "type": "afd",
        "afd": {
            "n_a_nodes": 1,
            "n_f_nodes": 1,
            "tp_a": 1,
            "f_moe_ep_size": 1,
            "a_batch_size": 4,
            "num_microbatches": 1,
        },
        "timing": {"systems_paths": [str(hardware), str(timing)], "estimation_mode": "op_level"},
    }
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 3
    return raw, hardware, timing


def test_afd_policy_refresh_during_literal_order_probe(tmp_path, synthetic_alias_data, monkeypatch):
    from aisim.sweeper.forward_pass_estimator import afd_pool_requests, resolve_afd_selection

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    other = tmp_path / "other-pool"
    other.mkdir()
    shutil.copy(timing / f"{_SYSTEM}.yaml", other / "other.yaml")
    shadow = yaml.safe_load((other / "other.yaml").read_text())
    shadow["data_dir"] = "data/empty"
    (timing / "other.yaml").write_text(yaml.safe_dump(shadow))
    shutil.copy(timing / "query_versions.yaml", other)
    shutil.copytree(timing / "data", other / "data")
    pools = afd_pool_requests(
        model=raw["engine"]["model"],
        hardware=_SYSTEM,
        backend="sglang",
        version="current",
        topology={
            "f_system": "other",
            "n_f_nodes": 1,
            "gpus_per_node": 1,
            "f_moe_ep_size": 1,
            "a_tp_size": 1,
            "routing_location": "a",
        },
        estimator={"estimation_mode": "op_level", "systems_paths": [str(timing), str(other)]},
        quant={},
    )
    original = RustForwardPassPerfModel.best_available

    def promote_on_literal(request):
        model = original(request)
        if request.backend_version == "0.5.23" and request.afd_pool_role == "f":
            (timing / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.25, previous: 0.5.23}}\n")
        return model

    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", staticmethod(promote_on_literal))
    with pytest.raises(ValueError, match="policy changed while resolving AFD"):
        resolve_afd_selection("sglang", "current", (), pool_requests=pools)


@pytest.mark.parametrize("edit", [False, True])
def test_afd_hardware_guard_with_unreadable_fallback(tmp_path, synthetic_alias_data, monkeypatch, edit):
    from aisim.sweeper.forward_pass_estimator import afd_pool_requests, resolve_afd_selection

    raw, other, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    pools = afd_pool_requests(
        model=raw["engine"]["model"],
        hardware=_SYSTEM,
        backend="sglang",
        version="current",
        topology={
            "f_system": _SYSTEM,
            "n_f_nodes": 1,
            "gpus_per_node": 1,
            "f_moe_ep_size": 1,
            "a_tp_size": 1,
            "routing_location": "a",
        },
        estimator={"estimation_mode": "op_level", "systems_paths": [str(timing), str(other)]},
        quant={},
    )
    original = RustForwardPassPerfModel.best_available
    read_bytes = Path.read_bytes
    denied, edits = [], []

    def denied_read(path):
        if path == other / f"{_SYSTEM}.yaml":
            denied.append(path)
            raise PermissionError("unreadable unused fallback")
        return read_bytes(path)

    def edit_on_first(request):
        model = original(request)
        if edit and not edits:
            path = timing / f"{_SYSTEM}.yaml"
            spec = yaml.safe_load(path.read_text())
            spec["node"]["num_gpus_per_node"] = 2
            path.write_text(yaml.safe_dump(spec))
            edits.append(path)
        return model

    monkeypatch.setattr(Path, "read_bytes", denied_read)
    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", staticmethod(edit_on_first))
    if edit:
        with pytest.raises(ValueError, match="hardware changed while resolving AFD"):
            resolve_afd_selection("sglang", "current", (), pool_requests=pools)
        assert edits
    else:
        version, _, _ = resolve_afd_selection("sglang", "current", (), pool_requests=pools)
        assert version == "0.5.23"
    assert denied


def test_afd_alias_compares_each_selected_pool_root(tmp_path, synthetic_alias_data):
    raw, _, _ = _synthetic_afd_request(tmp_path, synthetic_alias_data)
    engine = raw["engine"]
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    prediction["engine"]["workers"]["prefill"]["parallelism"].pop("preset")
    prediction["engine"]["workers"]["prefill"]["timing"].update(
        estimation_mode="fpm_regression", fallback_policy="deny"
    )
    with pytest.raises(ValueError, match="AFD pools resolve.*0.5.23.*snapshot records.*0.5.21"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    for field in ("n_a_nodes", "n_f_nodes"):
        del engine["workers"]["decode"]["afd"][field]
    result = _planner_run(raw)
    assert result.counts.failed == 1
    assert any("inconsistent backend versions" in (record.reason or "") for record in result.candidates)


@pytest.mark.parametrize("first_mode", ["aggregated", "disaggregated"])
@pytest.mark.parametrize("saved", ["0.5.21", "current"])
def test_mixed_afd_omission_uses_snapshot_version_only_for_ordinary_branch(
    tmp_path, synthetic_alias_data, first_mode, saved
):
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version=saved)
    (hardware / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.21, previous: 0.5.23}}\n")
    # Both releases can price the ordinary decode worker. Its omitted default
    # is 0.5.23, whereas the prefill snapshot pins ordinary P/D to 0.5.21.
    for family in ("gemm", "attention", "moe"):
        original = timing / f"data/{_SYSTEM}/{family}/sglang/0.5.23"
        shutil.copytree(original, original.with_name("0.5.21"))
    engine = raw["engine"]
    engine.pop("backend_version")
    modes = [first_mode, "disaggregated" if first_mode == "aggregated" else "aggregated"]
    engine["mode"] = {"choices": modes}
    workers = engine["workers"]
    workers["aggregated"] = workers.pop("decode")
    for name in ("n_a_nodes", "n_f_nodes"):
        workers["aggregated"]["afd"].pop(name)
    workers["decode"] = deepcopy(workers["prefill"])
    workers["decode"]["timing"] = {"systems_paths": [str(timing)], "estimation_mode": "op_level"}
    raw["optimizer"].update(max_trials=2, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    assert config.search_space.backend_version is None  # AFD still probes the omitted default.
    assert config.search_space.for_deployment_mode("agg").backend_version is None
    assert config.search_space.for_deployment_mode("disagg").backend_version == "0.5.21"
    assert {branch.deployment_mode for branch in enumerate_branches(config)} == {"agg", "disagg"}
    assert config.search_space.backend_version is None
    # The SDK can also omit the release with an empty per-backend map.
    config.search_space = SearchSpace.model_validate(
        {**config.search_space.model_dump(mode="json"), "backend_version": {}}
    )
    assert {branch.deployment_mode for branch in enumerate_branches(config)} == {"agg", "disagg"}
    assert config.search_space.backend_version == {}
    result = _planner_run(raw)
    assert result.counts.feasible == 2, [record.reason for record in result.candidates]
    candidates = {candidate.config["deployment_mode"]: candidate for candidate in result.selected_candidates}
    assert set(candidates) == {"agg", "disagg"}
    for mode, release in (("agg", "0.5.23"), ("disagg", "0.5.21")):
        candidate = candidates[mode]
        assert candidate.config["backend_version"] == release
        if mode == "disagg":
            assert candidate.config["forward_pass_estimators"]["prefill"]["config"]["backend_version"] == saved
        replay = _replay(candidate.prediction_config)
        assert replay.metrics["completed_requests"] == 8
        assert replay.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


@pytest.mark.parametrize("mode", ["fpm_learned", "fpm_regression"])
def test_fitted_identity_ignores_malformed_dataset_pin(tmp_path, monkeypatch, mode):
    from aisim_core.sdk import perf_database
    from aisim_core.sdk.rust_engine_step import ForwardPassPerfModelConfig

    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    previous = perf_database.explicit_systems_paths()
    try:
        perf_database.restore_systems_paths(None)
        config = ForwardPassPerfModelConfig(
            model=_MODEL,
            system=_SYSTEM,
            backend="vllm",
            worker_type="decode",
            backend_version="0.32.0",
            estimation_mode=mode,
            estimator_config=_frozen_role_controls(tmp_path, "decode")["estimator_config"]
            if mode == "fpm_learned"
            else {},
        )
        expected = RustForwardPassPerfModel.learned_identity(config)
        monkeypatch.setenv("AISIM_DATASET", "malformed")
        monkeypatch.setenv("AISIM_DATA_MAX_BYTES", "bad")
        assert config.to_dict()["systems_paths"] == []
        assert RustForwardPassPerfModel.learned_identity(config) == expected
    finally:
        perf_database.restore_systems_paths(previous)


@pytest.mark.parametrize("source", ["predict", "sweep"])
def test_afd_single_sdk_root_survives_replay(tmp_path, synthetic_alias_data, monkeypatch, source):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.sdk import perf_database

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    slower = shutil.copytree(timing, tmp_path / "slow")
    gemm = slower / f"data/{_SYSTEM}/gemm/sglang/0.5.23/gemm_perf.parquet"
    table = pq.read_table(gemm).to_pydict()
    table["latency"] = [3 * value for value in table["latency"]]
    pq.write_table(pa.table(table), gemm)
    engine = raw["engine"]
    workers = engine["workers"]
    workers["prefill"]["timing"]["systems_paths"] = engine.pop("systems_paths")
    workers["decode"]["timing"].pop("systems_paths")
    previous = perf_database.explicit_systems_paths()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(slower))
    try:
        perf_database.set_systems_paths([str(timing)])
        if source == "predict":
            workers["prefill"]["parallelism"].pop("preset")
            workers["prefill"]["timing"].update(estimation_mode="fpm_regression", fallback_policy="deny")
            prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
            spec = prediction_to_replay_spec(prediction)

            def run():
                runner = EngineReplayRunnerFactory().create(0)
                try:
                    return runner.run(spec).metrics
                finally:
                    runner.close()

            original = run()
            perf_database.set_systems_paths([str(slower)])
            changed = _replay(prediction).metrics
            assert changed["mean_tpot_ms"] > original["mean_tpot_ms"]
            assert run()["mean_tpot_ms"] == pytest.approx(original["mean_tpot_ms"])
            assert spec.backend_deployment.performance_model_metadata["decode"]["estimator"]["systems_paths"] == [
                str(timing)
            ]
        else:
            for name in ("n_a_nodes", "n_f_nodes"):
                workers["decode"]["afd"].pop(name)
            from aisim.recommend import _candidate_prediction
            from aisim.sweeper.search import Sweeper

            # The SDK override lives in this process. The environment points
            # to the slower root for workers that fail to retain the choice.
            public = CoreRecommendationConfig.model_validate(raw)
            result = Sweeper(
                runner_factory=EngineReplayRunnerFactory(),
                show_progress=False,
                prediction_config_factory=lambda sample, spec: _candidate_prediction(
                    public, sample, spec, adapter_sections={}
                ),
            ).run(recommendation_to_sweeper(public))
            assert result.counts.feasible == 1, [record.reason for record in result.candidates]
            [candidate] = result.selected_candidates
            perf_database.set_systems_paths([str(slower)])
            exported = _replay(candidate.prediction_config)
            assert exported.metrics["completed_requests"] == 8
            assert exported.metrics["mean_tpot_ms"] == pytest.approx(candidate.metrics["mean_tpot_ms"])
            assert candidate.config["afd_selected_systems_paths"]["decode"] == [str(timing)]
            assert candidate.prediction_config["engine"]["workers"]["decode"]["timing"]["systems_paths"] == [
                str(timing)
            ]
    finally:
        perf_database.restore_systems_paths(previous)


@pytest.mark.parametrize("requested", [None, "current"])
def test_afd_alias_pins_selected_measurements_through_predict_recommend_and_export(
    tmp_path, synthetic_alias_data, requested
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    shadow = tmp_path / "shadow"
    shutil.copytree(timing, shadow)
    # The first root has only a newer collection: shared-layer fallback cannot
    # answer its older alias, but a literal 0.5.23 would select its slower rows.
    (shadow / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.21, previous: 0.5.23}}\n")
    gemm = shadow / f"data/{_SYSTEM}/gemm/sglang/0.5.23/gemm_perf.parquet"
    table = pq.read_table(gemm).to_pydict()
    table["latency"] = [10 * value for value in table["latency"]]
    pq.write_table(pa.table(table), gemm)
    engine = raw["engine"]
    if requested is None:
        engine.pop("backend_version")
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(hardware), str(shadow), str(timing)]
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    prediction["engine"]["workers"]["prefill"]["parallelism"].pop("preset")
    prediction["engine"]["workers"]["prefill"]["timing"].update(
        estimation_mode="fpm_regression", fallback_policy="deny"
    )
    aliased = _replay(prediction)
    control = deepcopy(prediction)
    control["engine"]["backend_version"] = "0.5.23"
    control["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [str(timing)]
    expected = _replay(control)
    control["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [str(shadow)]
    wrong_source = _replay(control)
    assert aliased.metrics["completed_requests"] == expected.metrics["completed_requests"] == 8
    assert aliased.metrics["mean_tpot_ms"] == expected.metrics["mean_tpot_ms"]
    assert wrong_source.metrics["mean_tpot_ms"] > expected.metrics["mean_tpot_ms"]
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["decode"]["afd"].pop(name)
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.prediction_config["engine"]["workers"]["decode"]["timing"]["systems_paths"] == [str(timing)]
    exported = _replay(candidate.prediction_config)
    assert exported.metrics["completed_requests"] == 8
    assert exported.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"] == expected.metrics["mean_tpot_ms"]


@pytest.mark.parametrize("relink", [False, True])
@pytest.mark.parametrize("implicit", [False, True])
def test_afd_rejects_matching_releases_from_different_policy_revisions(
    tmp_path, synthetic_alias_data, monkeypatch, relink, implicit
):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    f_system = "review_h200"
    spec = yaml.safe_load((timing / f"{_SYSTEM}.yaml").read_text())
    spec["data_dir"] = f"data/{f_system}"
    (timing / f"{f_system}.yaml").write_text(yaml.safe_dump(spec))
    for path in (timing / f"data/{_SYSTEM}").glob("*/sglang/0.5.23"):
        shutil.copytree(path, path.with_name("0.5.25"))
    shutil.copytree(timing / f"data/{_SYSTEM}", timing / f"data/{f_system}")
    policy = timing / "query_versions.yaml"

    def publish(path, a, f):
        path.write_text(
            yaml.safe_dump(
                {
                    "defaults": {"sglang": {"current": a, "previous": "0.5.23"}},
                    "overrides": {f_system: {"sglang": {"current": f, "previous": "0.5.23"}}},
                }
            )
        )

    first, second = tmp_path / "first.yaml", tmp_path / "second.yaml"
    publish(policy, "0.5.23", "0.5.25")
    if relink:
        policy.rename(first)
        publish(second, "0.5.25", "0.5.23")
        policy.symlink_to(first)
    native = RustForwardPassPerfModel.best_available
    selected = []

    def replace_between_probes(request):
        model = native(request)
        if request.afd_pool_role in ("a", "f"):
            selected.append((request.afd_pool_role, model.diagnostics()["provenance"]["config"]["backend_version"]))
            if relink:
                # Each probe sees a different policy. Restore the original
                # target before the resolver compares revisions.
                replacement = tmp_path / "replacement"
                replacement.symlink_to(second if request.afd_pool_role == "a" else first)
                replacement.replace(policy)
            elif request.afd_pool_role == "a":
                publish(policy, "0.5.25", "0.5.23")
        return model

    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", staticmethod(replace_between_probes))
    engine = raw["engine"]
    if implicit:
        engine.pop("backend_version")
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(timing), str(hardware)]
    engine["workers"]["decode"]["afd"]["f_system"] = f_system
    engine["workers"]["prefill"]["parallelism"].pop("preset")
    engine["workers"]["prefill"]["timing"].update(estimation_mode="fpm_regression", fallback_policy="deny")
    prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
    with pytest.raises(ValueError, match="policy changed while resolving AFD"):
        prediction_to_replay_spec(prediction)
    assert selected == [("a", "0.5.23"), ("f", "0.5.23")]


@pytest.mark.parametrize(
    ("separate_sources", "alternate_pool", "shadow_gpus", "leading_gpus"),
    [(False, "f", 1, 1), (True, "f", 1, 1), (True, "f", 2, 1), (True, "a", 2, 1), (True, "a", 1, 2), (True, "f", 1, 2)],
)
def test_afd_preserves_both_pool_sources_or_rejects_literal_reordering(
    tmp_path, synthetic_alias_data, separate_sources, alternate_pool, shadow_gpus, leading_gpus, monkeypatch
):
    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    other_system = "review_h200"
    alternate_spec = yaml.safe_load((timing / f"{_SYSTEM}.yaml").read_text())
    alternate_spec["data_dir"] = f"data/{other_system}"
    (timing / f"{other_system}.yaml").write_text(yaml.safe_dump(alternate_spec))
    shutil.copytree(timing / f"data/{_SYSTEM}", timing / f"data/{other_system}")
    other = tmp_path / "other-pool-root"
    shutil.copytree(timing, other)
    if separate_sources:
        # The unselected specs can advertise a different node size. Neither
        # their order nor their presence should change a three-GPU deployment.
        alternate_spec["node"]["num_gpus_per_node"] = leading_gpus
        (timing / f"{other_system}.yaml").write_text(yaml.safe_dump(alternate_spec))
        path = other / f"{_SYSTEM}.yaml"
        shadow = yaml.safe_load(path.read_text())
        shadow["node"]["num_gpus_per_node"] = shadow_gpus
        path.write_text(yaml.safe_dump(shadow))
        for path in (other / f"data/{_SYSTEM}").glob("*/sglang/0.5.23"):
            path.rename(path.with_name("0.5.25"))
    for root, default, override in ((timing, "0.5.23", "0.5.21"), (other, "0.5.21", "0.5.23")):
        (root / "query_versions.yaml").write_text(
            yaml.safe_dump(
                {
                    "defaults": {"sglang": {"current": default, "previous": "0.5.23"}},
                    "overrides": {other_system: {"sglang": {"current": override, "previous": "0.5.23"}}},
                }
            )
        )
    worker = raw["engine"]["workers"]["decode"]
    worker["afd"][f"{alternate_pool}_system"] = other_system
    worker["timing"]["systems_paths"] = [str(timing), str(other)]
    prediction = deepcopy({"engine": raw["engine"], "traffic": raw["traffic"]})
    prediction["engine"]["workers"]["prefill"]["parallelism"].pop("preset")
    prediction["engine"]["workers"]["prefill"]["timing"].update(
        estimation_mode="fpm_regression", fallback_policy="deny"
    )
    if separate_sources:

        def assert_selected_sources(config):
            replay = _replay(config)
            assert replay.metrics["completed_requests"] == 8
            identity = replay.metadata["prediction_provenance"]["decode"]["data_identity"]
            for pool in ("a", "f"):
                expected = other if pool == alternate_pool else timing
                assert identity[f"{pool}_pool"]["systems_root"] == str(expected)

        assert_selected_sources(prediction)
        for name in ("n_a_nodes", "n_f_nodes"):
            worker["afd"].pop(name)
        [candidate] = _planner_run(raw).selected_candidates
        assert candidate.prediction_config["engine"]["workers"]["decode"]["timing"]["systems_paths"] == [
            str(other),
            str(timing),
        ]
        assert_selected_sources(candidate.prediction_config)
        if alternate_pool == "a" and shadow_gpus == 2:
            # Implicit EP follows the selected F node, even when the exported
            # literal first sees an unselected, wider hardware description.
            implicit = deepcopy(candidate.prediction_config)
            implicit["engine"]["workers"]["decode"]["afd"].pop("f_moe_ep_size")
            original = RustForwardPassPerfModel.best_available
            probes = []

            def record(request):
                if getattr(request, "afd_pool_role", None) == "f":
                    probes.append(request.tp)
                return original(request)

            monkeypatch.setattr(RustForwardPassPerfModel, "best_available", staticmethod(record))
            assert_selected_sources(implicit)
            assert probes[-1] == 1
        return
    with pytest.raises(ValueError, match="pool roots cannot be preserved"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    for name in ("n_a_nodes", "n_f_nodes"):
        worker["afd"].pop(name)
    result = _planner_run(raw)
    assert result.counts.failed == 1
    assert any("pool roots cannot be preserved" in (candidate.reason or "") for candidate in result.candidates)


@pytest.mark.parametrize("fixed_capacity", [False, True])
def test_mixed_afd_rechecks_only_ordinary_companion_capacity(tmp_path, synthetic_alias_data, fixed_capacity):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    workers = raw["engine"]["workers"]
    workers["prefill"]["timing"] = {"systems_paths": [str(timing), str(hardware)]}
    workers["decode"]["timing"]["systems_paths"] = [str(timing)]
    if not fixed_capacity:
        workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.88}
    for name in ("n_a_nodes", "n_f_nodes"):
        workers["decode"]["afd"].pop(name)
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_snapshot_alias_with_op_level_prefill(snapshots):
    raw = _request(snapshots["decode"], mode="disaggregated", role="decode")
    raw["engine"].update(backend="vllm", backend_version="current")
    [candidate] = _planner_run(raw).selected_candidates
    estimators = candidate.config["forward_pass_estimators"]
    current = resolve_query_version(_SYSTEM, "vllm", "current")
    assert estimators["prefill"]["config"]["backend_version"] == current
    assert estimators["decode"]["config"]["backend_version"] == current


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


@pytest.mark.parametrize(
    ("depth", "mode", "tensor", "attention_dp", "weka_tokenization"),
    [
        (0, "aggregated", 1, 1, False),
        (1, "aggregated", 1, 1, False),
        (3, "aggregated", 1, 1, False),
        (7, "aggregated", 4, 1, False),
        (7, "aggregated", 1, 2, False),
        (7, "disaggregated", 1, 1, False),
        (3, "aggregated", 1, 1, True),
        (7, "disaggregated", 1, 1, True),
    ],
)
def test_fitted_depth_with_explicit_state_cache_round_trips_through_predict(
    tmp_path, depth, mode, tensor, attention_dp, weka_tokenization
):
    num_gpus = tensor * attention_dp
    model_name = "Qwen/Qwen3-30B-A3B" if num_gpus > 1 else _MODEL
    require_model_config(model_name)
    shape = {**_DECODE_SHAPE, "tensor": tensor, "attention_data": attention_dp}
    if num_gpus > 1:
        shape.update(moe_tensor=tensor, moe_expert=attention_dp)
    raw = _planner_request(None, decode_parallelism=shape, mode=mode)
    raw["engine"]["model"] = model_name
    if weka_tokenization:
        raw["engine"]["tokenization"] = {"workers": 2, "base_ms": 0.7, "per_input_token_us": 1.6}
        trace = tmp_path / "play.json"
        trace.write_text(
            json.dumps(
                {
                    "id": "test",
                    "models": ["model"],
                    "block_size": _BLOCK,
                    "hash_id_scope": "local",
                    "requests": [
                        {"type": "s", "t": 0, "model": "model", "in": _BLOCK, "out": 16, "hash_ids": [1]},
                    ],
                }
            ),
            encoding="utf-8",
        )
        raw["traffic"] = {
            "source": {"type": "trace", "format": "weka", "paths": [str(trace)], "block_size": _BLOCK},
            "load": {"type": "trace_timestamps", "agentic_lanes": 1},
        }
    raw["optimization"]["constraints"]["max_candidate_gpus"] = max(2, num_gpus)
    rates = [0.9, 0.5, 0.7, 0.6, 0.5, 0.4, 0.3][:depth]
    raw["engine"]["speculation"] = {"kind": "mtp", "depth": {"choices": [depth]}, "acceptance_rates": rates, "seed": 11}
    for role, worker in raw["engine"]["workers"].items():
        kinds = {"prefill": ("prefill",), "decode": ("decode",)}.get(role, ("prefill", "decode", "mixed"))
        fields = {"speculation": {"kind": "mtp", "params": {"depth": depth}}} if depth else {}
        model = _planner(
            role,
            kinds=kinds,
            cross_rank=attention_dp > 1,
            model=model_name,
            tp=tensor,
            attention_dp=attention_dp,
            moe_tp_size=tensor if num_gpus > 1 else None,
            moe_ep_size=attention_dp if num_gpus > 1 else None,
            deployment_limits={**_LIMITS, "num_gpus": num_gpus},
            **fields,
        )
        snapshot = _moved(model, tmp_path, role, include_perf_db=False)
        worker["timing"] = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
        worker["parallelism"] = deepcopy(shape)
        worker["kv_cache"].update(
            capacity={"type": "fixed", "blocks": _LIMITS["max_kv_tokens"] // _BLOCK},
            bytes_per_token=1024,
            state_cache={"bytes_per_request": 1024},
        )

    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    path = tmp_path / "prediction.yaml"
    path.write_text(yaml.safe_dump(candidate.prediction_config))
    config = CorePredictionConfig.from_yaml(path)
    if weka_tokenization:
        assert config.engine.tokenization.model_dump() == raw["engine"]["tokenization"]
    if depth:
        assert config.engine.speculation.num_speculative_tokens == depth
        assert config.engine.speculation.acceptance_rates == rates
        assert config.engine.speculation.seed == 11
    else:
        assert config.engine.speculation is None
    for role in raw["engine"]["workers"]:
        assert getattr(config.engine.workers, role).kv_cache.state_cache.num_speculative_states == (depth or None)
    replay = _replay(config)
    assert replay.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]
    assert replay.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


@pytest.mark.parametrize(("saved_depth", "depths"), [(0, [1]), (1, [0]), (1, [3]), (1, [0, 1])])
def test_fitted_snapshot_rejects_a_different_or_mixed_depth_domain(tmp_path, saved_depth, depths):
    model = _planner("aggregated", nextn=saved_depth)
    snapshot = _moved(model, tmp_path, "aggregate", include_perf_db=False)
    raw = _planner_request(snapshot, mode="aggregated")
    raw["engine"]["workers"]["aggregated"]["kv_cache"]["capacity"] = {
        "type": "fixed",
        "blocks": _LIMITS["max_kv_tokens"] // _BLOCK,
    }
    raw["engine"]["speculation"] = {
        "kind": "mtp",
        "depth": {"choices": depths},
        "acceptance_rates": [0.5] * max(depths),
    }
    with pytest.raises(
        (ValidationError, ValueError), match=rf"pins draft depth {saved_depth}; set choices to \[{saved_depth}\]"
    ):
        _space(raw)


def test_fitted_mtp_snapshot_rejects_ngram_at_the_same_depth(planner_snapshots):
    raw = _planner_request(planner_snapshots["mtp-agg"], mode="aggregated")
    raw["engine"]["speculation"] = {"kind": "ngram", "num_speculative_tokens": 1, "acceptance_rates": [0.5]}
    with pytest.raises((ValidationError, ValueError), match=r"requires an MTP depth choice of \[1\]"):
        _space(raw)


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


@pytest.mark.parametrize("timing, fraction", [("fixed", 0.031075), ("polynomial", 0.031075), ("fixed", 0.0305)])
def test_snapshot_companion_load_preserves_explicit_default(tmp_path, monkeypatch, timing, fraction):
    raw, hardware = _gemma_decode_request(tmp_path, "0.26.0", synthetic_observations=True)
    # The prefill snapshot uses the environment hardware. Decode explicitly selects the default,
    # with enough memory for a higher load (or any load at the lower fraction).
    spec = hardware / f"{_SYSTEM}.yaml"
    data = yaml.safe_load(spec.read_text())
    data["gpu"]["mem_capacity"] = 136 << 30
    spec.write_text(yaml.safe_dump(data))
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(hardware))
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=512, systems_paths=["default"])
    raw["traffic"]["source"]["input_tokens"] = 384
    raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.1}
    raw["traffic"]["stop"]["requests"] = 128
    workers = engine["workers"]
    workers["prefill"], workers["decode"] = workers["decode"], workers["prefill"]
    fitted = _planner(
        "prefill",
        kinds=("prefill",),
        model=engine["model"],
        system=_SYSTEM,
        backend_version="0.26.0",
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
    )
    path = _moved(fitted, tmp_path, "prefill", include_perf_db=False)
    workers["prefill"]["timing"]["estimator_config"]["state_snapshot"]["path"] = str(path)
    if timing == "polynomial":
        workers["decode"]["timing"] = {"type": "polynomial"}
    for worker in workers.values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
    workers["decode"]["kv_cache"] = {"block_size": _BLOCK, "capacity": {"memory_fraction": fraction}}
    workers["prefill"]["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}

    result = _planner_run(raw)
    assert result.counts.feasible == 1, [r.reason for r in result.candidates]
    [candidate] = result.selected_candidates
    prediction = CorePredictionConfig.model_validate(candidate.prediction_config)
    blocks = prediction_to_replay_spec(prediction).backend_deployment.decode_engine_args["num_gpu_blocks"]
    replay = _replay(prediction)
    # 384 prompt tokens plus half the 16-token completion per in-flight request.
    expected = int(0.1 * (blocks * _BLOCK // 392))
    assert expected > 1
    assert candidate.config["kv_load_capacity_tokens"] == blocks * _BLOCK
    assert candidate.config["concurrency"] == candidate.prediction_config["traffic"]["load"]["concurrency"] == expected
    assert replay.metrics["request_throughput_rps"] == candidate.metrics["request_throughput_rps"]


def _ordinary_policy(tmp_path, release):
    root = tmp_path / "ordinary"
    root.mkdir()
    for entry in Path(default_systems_path()).iterdir():
        if entry.name != "query_versions.yaml":
            (root / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    (root / "query_versions.yaml").write_text(f"defaults:\n  vllm: {{current: {release}}}\n")
    return str(root)


def _add_fleet_version(root, version):
    """Expose a synthetic GEMM collection for fleet discovery, not timing accuracy."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    data = Path(root) / "data" / _SYSTEM / "gemm" / "vllm" / version
    data.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "m": [128],
                "n": [256],
                "k": [256],
                "latency": [0.01],
                "gemm_dtype": ["bfloat16"],
                "kernel_source": ["synthetic"],
            }
        ),
        data / "gemm_perf.parquet",
    )


def test_ordinary_aggregate_default(tmp_path, monkeypatch):
    from aisim.capacity import materialize_aic_num_gpu_blocks

    root = _hardware_policy(tmp_path, "0.32.0")
    spec = Path(root) / f"{_SYSTEM}.yaml"
    data = yaml.safe_load(spec.read_text())
    data["gpu"]["mem_capacity"] = 48 << 30
    spec.write_text(yaml.safe_dump(data))
    (Path(root) / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    raw = _planner_request(None, mode="aggregated")
    raw["engine"].update(backend="vllm", backend_version="current", context_length=1024)
    raw["traffic"]["source"]["input_tokens"] = 384
    raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.6}
    raw["traffic"]["stop"]["requests"] = 256
    worker = raw["engine"]["workers"]["aggregated"]
    worker["timing"] = {"systems_paths": ["default"]}
    worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"memory_fraction": 0.16}}
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", root)
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [r.reason for r in result.candidates]
    [candidate] = result.selected_candidates
    for version in ("current", "0.32.0"):
        prediction = deepcopy(candidate.prediction_config)
        prediction["engine"]["backend_version"] = version
        pred = CorePredictionConfig.model_validate(prediction)
        args = prediction_to_replay_spec(pred).backend_deployment.agg_engine_args
        blocks = materialize_aic_num_gpu_blocks(args)["num_gpu_blocks"]
        assert candidate.config["kv_load_capacity_tokens"] == blocks * _BLOCK
        assert _replay(pred).metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


@pytest.mark.parametrize("version", ["current", "0.32.0"])
@pytest.mark.parametrize("manual", [False, True])
def test_referenced_snapshot_preserves_explicit_default(tmp_path, monkeypatch, version, manual):
    model = _native(
        "aggregated",
        backend_version="0.32.0",
        systems_paths=(default_systems_path(),),
        estimator_config={},
        transfer_policy=(),
    )
    raw = _request(_moved(model, tmp_path, "referenced", include_perf_db=False))
    raw["engine"].update(backend="vllm", backend_version=version, systems_paths=["default"], transfer_policy=[])
    raw["engine"]["workers"]["aggregated"]["timing"].update(estimation_mode="op_level", fallback_policy="deny")
    raw["engine"]["workers"]["aggregated"]["kv_cache"] = {"block_size": _BLOCK}
    if manual:
        raw["engine"]["workers"]["aggregated"]["kv_cache"].update(
            capacity={"type": "fixed", "blocks": 1024}, bytes_per_token=1024, state_cache={"bytes_per_request": 1024}
        )
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    prediction = {"engine": raw["engine"], "traffic": raw["traffic"]}
    control = _replay(prediction)
    root = _hardware_policy(tmp_path, "0.32.0")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", root)
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    assert deployment.agg_engine_args["timing_model"]["config"]["systems_paths"] == [default_systems_path()]
    if version == "current":
        assert (
            deployment.performance_model_metadata["aggregated"]["selection"]["provenance"]["config"]["systems_paths"]
            == model.diagnostics()["provenance"]["config"]["systems_paths"]
        )
    replay = _replay(prediction)
    assert replay.metrics["completed_requests"] == 8
    assert replay.metrics["mean_ttft_ms"] == control.metrics["mean_ttft_ms"]


def test_predict_preserves_explicit_default_of_ordinary_peer(tmp_path, monkeypatch):
    model = _planner("decode", kinds=("decode",), system=_SYSTEM, backend_version="0.30.0", tp=1, pp=1, attention_dp=1)
    raw = _planner_request(_moved(model, tmp_path, "decode", include_perf_db=False))
    root = _ordinary_policy(tmp_path, "0.30.0")
    engine = raw["engine"]
    engine["backend_version"] = "current"
    engine["workers"]["prefill"].update(parallelism=deepcopy(_DECODE_SHAPE), timing={"systems_paths": ["default"]})
    engine["workers"]["decode"]["timing"].update(
        systems_paths=[root], estimation_mode="fpm_regression", fallback_policy="deny"
    )
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", root)
    for worker in engine["workers"].values():
        worker["parallelism"].pop("preset", None)
    with pytest.raises(ValueError, match="different backend versions across roles.*0.30.0.*0.32.0"):
        _replay({"engine": engine, "traffic": raw["traffic"]})
    engine["workers"]["prefill"]["timing"]["systems_paths"] = [root]
    assert _replay({"engine": engine, "traffic": raw["traffic"]}).metrics["completed_requests"] == 8


@pytest.mark.parametrize("sequential", [False, True])
def test_ordinary_decode_load_uses_selected_root(tmp_path, monkeypatch, sequential):
    from aisim.recommend import _candidate_prediction
    from aisim.sweeper.search import Sweeper

    model = _planner(
        "prefill", kinds=("prefill",), system=_SYSTEM, backend_version="0.32.0", tp=1, pp=1, attention_dp=1
    )
    raw = _planner_request(_moved(model, tmp_path, "prefill", include_perf_db=False))
    root = _hardware_policy(tmp_path, "0.32.0")
    spec = Path(root) / f"{_SYSTEM}.yaml"
    data = yaml.safe_load(spec.read_text())
    data["gpu"]["mem_capacity"] = 48 << 30
    spec.write_text(yaml.safe_dump(data))
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=1024)
    raw["traffic"]["source"]["input_tokens"] = 384
    raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.005}
    raw["traffic"]["stop"]["requests"] = 128
    workers = engine["workers"]
    workers["prefill"], workers["decode"] = workers["decode"], workers["prefill"]
    workers["prefill"]["timing"]["systems_paths"] = [root]
    workers["decode"].update(parallelism=deepcopy(_DECODE_SHAPE), timing={"systems_paths": ["default"]})

    def run():
        if not sequential:
            return _planner_run(raw)
        cfg = CoreRecommendationConfig.model_validate(raw)
        sweep = recommendation_to_sweeper(cfg)
        sweep.sweep.parallel_evals = 1
        sweep.sweep.max_eval_seconds = None
        return Sweeper(
            runner_factory=EngineReplayRunnerFactory(),
            show_progress=False,
            prediction_config_factory=lambda sample, spec: _candidate_prediction(
                cfg, sample, spec, adapter_sections={}
            ),
        ).run(sweep)

    [control] = run().selected_candidates
    # Let an erroneous environment-root substitution still construct a model,
    # so the replay metrics expose its different capacity as well.
    (Path(root) / "data").symlink_to(Path(default_systems_path()) / "data", target_is_directory=True)
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", root)
    [candidate] = run().selected_candidates
    pred = CorePredictionConfig.model_validate(candidate.prediction_config)
    selected = candidate.config["forward_pass_estimators"]["decode"]["config"]["systems_paths"]
    assert selected == [default_systems_path()]
    assert candidate.prediction_config["engine"]["workers"]["decode"]["timing"]["systems_paths"] == selected
    tokens = control.config["kv_load_capacity_tokens"]
    replay = _replay(pred)
    assert candidate.metrics["request_throughput_rps"] == control.metrics["request_throughput_rps"]
    assert candidate.config["kv_load_capacity_tokens"] == tokens
    assert candidate.config["concurrency"] == control.config["concurrency"] == int(0.005 * (tokens // 392))
    assert replay.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]
    alias = deepcopy(candidate.prediction_config)
    alias["engine"]["backend_version"] = "current"
    assert _replay(alias).metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


@pytest.mark.parametrize("refresh", ["policy", "fleet"])
def test_snapshot_load_refreshes_policy_between_sweeps(tmp_path, refresh):
    from aisim.recommend import _candidate_prediction
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk import perf_database

    raw, _ = _gemma_decode_request(tmp_path, "0.26.0", synthetic_observations=True)
    fitted = _planner(
        "prefill",
        kinds=("prefill",),
        model=raw["engine"]["model"],
        system=_SYSTEM,
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
    )
    path = _moved(fitted, tmp_path, "prefill", include_perf_db=False)
    root = _ordinary_policy(tmp_path, "0.26.0") if refresh == "policy" else _hardware_policy(tmp_path, "0.26.0")
    engine = raw["engine"]
    engine.update(
        backend_version="current" if refresh == "policy" else "next", context_length=512, systems_paths=[root]
    )
    raw["traffic"]["source"]["input_tokens"] = 384
    raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.1}
    raw["traffic"]["stop"]["requests"] = 128
    workers = engine["workers"]
    workers["prefill"], workers["decode"] = workers["decode"], workers["prefill"]
    workers["prefill"]["timing"] = {"estimator_config": {"state_snapshot": {"path": str(path)}}}
    for worker in workers.values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
    workers["decode"]["kv_cache"] = {"block_size": _BLOCK, "capacity": {"memory_fraction": 0.031075}}
    workers["prefill"]["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    cfg = CoreRecommendationConfig.model_validate(raw)
    # Use the same process for both calls so the second run can hit the
    # per-rank capacity cache built for the first policy revision.
    sweeper = Sweeper(
        runner_factory=EngineReplayRunnerFactory(),
        show_progress=False,
        prediction_config_factory=lambda sample, spec: _candidate_prediction(cfg, sample, spec, adapter_sections={}),
    )
    concurrencies = []
    for version in ("0.26.0", "0.32.0"):
        if refresh == "policy":
            (Path(root) / "query_versions.yaml").write_text(f"defaults:\n  vllm: {{current: {version}}}\n")
        else:
            _add_fleet_version(root, version)
            perf_database.restore_systems_paths(perf_database.explicit_systems_paths())
        [candidate] = sweeper.run(recommendation_to_sweeper(cfg)).selected_candidates
        pred = CorePredictionConfig.model_validate(candidate.prediction_config)
        blocks = prediction_to_replay_spec(pred).backend_deployment.decode_engine_args["num_gpu_blocks"]
        replay = _replay(pred)
        assert candidate.config["kv_load_capacity_tokens"] == blocks * _BLOCK
        assert candidate.config["concurrency"] == int(0.1 * (blocks * _BLOCK // 392))
        assert replay.metrics["request_throughput_rps"] == candidate.metrics["request_throughput_rps"]
        concurrencies.append(candidate.config["concurrency"])
    assert concurrencies[0] > concurrencies[1]


@pytest.fixture
def synthetic_alias_data(native_dataset, tmp_path, monkeypatch):  # noqa: F811
    """A small local model and published operation fixture, independent of hosted data."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tests.unit.data.test_op_publish import _build

    _, systems, config = native_dataset
    generation = systems / "data/h200_sxm/attention/vllm/1.0/generation_attention_perf.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "batch_size": batch,
                    "isl": context,
                    "step": 0,
                    "num_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 4,
                    "attn_dtype": "bfloat16",
                    "kv_cache_dtype": "bfloat16",
                    "latency": 1.0 + batch * 0.01 + context * 0.001,
                }
                for batch in (1, 8)
                for context in (16, 256)
            ]
        ),
        generation,
    )
    for family in ("gemm", "attention"):
        original = systems / f"data/h200_sxm/{family}/vllm/1.0"
        for version in ("0.30.0", "0.32.0"):
            shutil.copytree(original, original.with_name(version))
        shutil.rmtree(original)
    (systems / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults:\n  vllm: {current: 0.32.0, previous: 0.30.0}\noverrides: {}\n"
    )
    published = tmp_path / "alias-published"
    _build(systems, published)
    monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", str(published))
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "data-cache"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setitem(globals(), "_MODEL", config.model)
    return systems


def test_reused_resolver_tracks_dataset_pin(tmp_path, synthetic_alias_data, monkeypatch):
    from tests.unit.data.test_op_publish import _build

    first = tmp_path / "alias-published"
    second = tmp_path / "second-published"
    for family in ("gemm", "attention"):
        source = synthetic_alias_data / f"data/{_SYSTEM}/{family}/vllm/0.32.0"
        shutil.copytree(source, source.with_name("0.35.0"))
    (synthetic_alias_data / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {vllm: {current: 0.35.0, previous: 0.32.0}}\noverrides: {}\n"
    )
    _build(synthetic_alias_data, second)
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL")
    monkeypatch.delenv("AISIM_DATASET", raising=False)
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(first))
    space = SearchSpace(
        model_name=_MODEL,
        hardware_sku=_SYSTEM,
        backend=["vllm"],
        backend_version="current",
        deployment_mode=["agg"],
        gpu_budget=1,
    )
    resolver = ForwardPassEstimatorResolver(space)
    sample = dict(
        deployment_mode="agg",
        backend="vllm",
        hardware_sku=_SYSTEM,
        tp=1,
        pp=1,
        attention_dp=1,
        moe_tp=1,
        moe_ep=1,
        agg_block_size=_BLOCK,
    )
    native = RustForwardPassPerfModel.best_available
    calls = []

    def counted(request):
        calls.append(request)
        return native(request)

    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", staticmethod(counted))
    original = resolver.resolve_candidate(sample)["agg"]
    assert original.backend_version == "0.32.0"
    assert resolver.resolve_candidate(sample)["agg"] == original
    assert len(calls) == 1
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(second))
    updated = resolver.resolve_candidate(sample)["agg"]
    assert updated.backend_version == "0.35.0"
    assert updated.config["systems_paths"] != original.config["systems_paths"]
    assert resolver.resolve_candidate(sample)["agg"] == updated
    assert len(calls) == 2
    # Republishing at the same path changes the revision, not the pin spelling.
    second.rename(tmp_path / "previous-publication")
    shutil.copytree(first, second)
    assert resolver.resolve_candidate(sample)["agg"].backend_version == "0.32.0"
    assert len(calls) == 3


@pytest.mark.parametrize("mutate", ["hardware", "policy", "later_policy", "unused", "fleet"])
def test_reused_resolver_checks_sample_and_peer(tmp_path, mutate, request):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import perf_database

    if mutate in ("later_policy", "unused"):
        request.getfixturevalue("synthetic_alias_data")
    model = _planner(
        "decode",
        kinds=("decode",),
        backend_version="0.32.0",
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=mutate in ("later_policy", "unused"),
    )
    raw = _planner_request(_moved(model, tmp_path, "decode", include_perf_db=False))
    root = _hardware_policy(tmp_path, "0.32.0")
    if mutate == "fleet":
        # Isolate discovery from newer measurements already present on other GPUs.
        folder = tmp_path / "peer"
        folder.mkdir()
        peer = _hardware_policy(folder, "0.32.0")
        _add_fleet_version(root, "0.32.0")
        source = Path(default_systems_path()) / "data" / _SYSTEM
        for release in source.glob("*/vllm/0.32.0"):
            target = Path(peer) / "data" / _SYSTEM / release.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(release, target_is_directory=True)
    else:
        peer = _ordinary_policy(tmp_path, "0.32.0")
    engine = raw["engine"]
    engine.update(backend_version="next" if mutate == "fleet" else "current", systems_paths=[root])
    roots = [root, peer] if mutate == "later_policy" else [peer]
    if mutate == "unused":
        unused = tmp_path / "unused"
        unused.mkdir()
        roots.append(_hardware_policy(unused, "0.32.0"))
    engine["workers"]["prefill"].update(parallelism=deepcopy(_DECODE_SHAPE), timing={"systems_paths": roots})
    space = _space(raw)
    resolver = ForwardPassEstimatorResolver(space)
    sample = dict(
        deployment_mode="disagg",
        backend="vllm",
        hardware_sku=_SYSTEM,
        decode_tp=1,
        decode_pp=1,
        decode_attention_dp=1,
        decode_moe_tp=1,
        decode_moe_ep=1,
        decode_block_size=_BLOCK,
        prefill_tp=1,
        prefill_pp=1,
        prefill_attention_dp=1,
        prefill_moe_tp=1,
        prefill_moe_ep=1,
        prefill_block_size=_BLOCK,
    )
    assert resolver.resolve_candidate(sample)["decode"].backend_version == "0.32.0"
    if mutate == "unused":
        # An unreadable policy only matters if selection reaches that root.
        policy = Path(roots[-1]) / "query_versions.yaml"
        policy.unlink()
        policy.symlink_to(policy.parent / "missing")
        for check in (resolver, ForwardPassEstimatorResolver(space)):
            assert check.resolve_candidate(sample)["prefill"].backend_version == "0.32.0"
        # A cached success must not hide the same error at the selected root.
        policy = Path(peer) / "query_versions.yaml"
        policy.unlink()
        policy.symlink_to(policy.parent / "missing")
        with pytest.raises(ValueError, match="cannot resolve version policy"):
            resolver.resolve_candidate(sample)
        return
    if mutate in ("policy", "later_policy"):
        (Path(peer) / "query_versions.yaml").write_text("defaults:\n  vllm: {current: 0.30.0}\n")
    elif mutate == "fleet":
        _add_fleet_version(peer, "0.34.0")
        perf_database.restore_systems_paths(perf_database.explicit_systems_paths())
    else:
        shutil.copy(PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml", root)
        (Path(root) / "query_versions.yaml").write_text(
            "defaults:\n  vllm: {current: 0.32.0}\noverrides:\n  b200_sxm:\n    vllm: {current: 0.30.0}\n"
        )
        sample["decode_hardware_sku"] = "b200_sxm"
    expected = (
        "inconsistent backend versions"
        if mutate in ("policy", "later_policy", "fleet")
        else "current.*0.30.0.*decode.*0.32.0"
    )
    with pytest.raises(ValueError, match=expected):
        resolver.resolve_candidate(sample)
    with pytest.raises(ValueError, match=expected):
        ForwardPassEstimatorResolver(space).resolve_candidate(sample)


def test_fixed_peer_rechecks_snapshot_alias_after_sdk_hardware_edit(tmp_path):
    from aisim.sweeper.search import Sweeper
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    model = _planner(
        "decode", kinds=("decode",), backend_version="0.32.0", tp=1, pp=1, attention_dp=1, synthetic_observations=True
    )
    raw = _planner_request(_moved(model, tmp_path, "decode", include_perf_db=False))
    root = _hardware_policy(tmp_path, "0.32.0")
    shutil.copy(PACKAGED_SYSTEMS_DIR / "b200_sxm.yaml", root)
    (Path(root) / "query_versions.yaml").write_text(
        "defaults:\n  vllm: {current: 0.32.0}\noverrides:\n  b200_sxm:\n    vllm: {current: 0.30.0}\n"
    )
    raw["engine"].update(backend_version="current", systems_paths=[root])
    raw["engine"]["workers"]["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
    )
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    space = config.search_space
    resolver = ForwardPassEstimatorResolver(space)
    sweeper = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False)
    result = sweeper.run(config)
    assert result.counts.feasible == 1, [r.reason for r in result.candidates]
    [candidate] = result.selected_candidates
    assert resolver.resolve_candidate(candidate.config)["decode"].backend_version == "0.32.0"

    sample = {**candidate.config, "decode_hardware_sku": "b200_sxm"}
    expected = "current.*0.30.0.*decode.*0.32.0"
    with pytest.raises(ValueError, match=expected):
        resolver.resolve_candidate(sample)
    space.decode_hardware_sku = "b200_sxm"
    with pytest.raises(ValueError, match=expected):
        sweeper.run(config)
    raw["engine"]["workers"]["decode"]["hardware"] = "b200_sxm"
    with pytest.raises(ValueError, match=expected):
        _space(raw)


def test_mixed_search_resolves_unknown_aggregate_release_on_deployed_hardware(tmp_path, synthetic_alias_data):
    aggregate = _planner("aggregated", synthetic_observations=True)
    decode = _planner("decode", kinds=("decode",), backend_version="0.32.0", synthetic_observations=True)
    aggregate_path = _moved(aggregate, tmp_path, "aggregate", include_perf_db=False)
    decode_path = _moved(decode, tmp_path, "decode", include_perf_db=False)
    raw = _planner_request(decode_path)
    engine = raw["engine"]
    engine.update(
        mode={"choices": ["aggregated", "disaggregated"]}, systems_paths=[_hardware_policy(tmp_path, "0.32.0")]
    )
    workers = engine["workers"]
    workers["aggregated"] = {
        "parallelism": deepcopy(_DECODE_SHAPE),
        "timing": {"estimator_config": {"state_snapshot": {"path": str(aggregate_path)}}},
    }
    workers["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={"type": "fixed", "prefill_ms": 200.0, "decode_ms": 1.0},
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
    )
    raw["optimizer"]["max_trials"] = 2
    results = []
    for version in ("0.32.0", "current"):
        engine["backend_version"] = version
        assert _space(raw).requested_backend_version("vllm") == version
        result = _planner_run(raw)
        assert result.counts.feasible == 2, [record.reason for record in result.candidates]
        best = result.selected_candidates[0]
        assert best.config["deployment_mode"] == "agg"
        assert best.config["backend_version"] == "0.32.0"
        identity = best.config["forward_pass_estimators"]["agg"]["config"]
        assert (identity["system"], identity["backend_version"]) == ("unknown", "unknown")
        replay = _replay(best.prediction_config)
        assert replay.metrics["completed_requests"] == 8
        assert replay.metrics["request_throughput_rps"] == best.metrics["request_throughput_rps"]
        results.append(best.metrics["request_throughput_rps"])
    assert results[0] == results[1]


@pytest.mark.parametrize("broken", ["duplicate", "syntax", "directory", "dangling"])
def test_predict_does_not_fall_back_past_broken_policy(tmp_path, synthetic_alias_data, broken):
    decode = _planner("decode", kinds=("decode",), backend_version="0.32.0", synthetic_observations=True)
    raw = _planner_request(_moved(decode, tmp_path, "decode", include_perf_db=False))
    roots = []
    for name in ("first", "second"):
        folder = tmp_path / name
        folder.mkdir()
        roots.append(_ordinary_policy(folder, "0.32.0"))
    raw["engine"].update(backend_version="current", systems_paths=[roots[1]])
    raw["engine"]["workers"]["decode"]["timing"].update(estimation_mode="fpm_regression", fallback_policy="deny")
    raw["engine"]["workers"]["prefill"].update(parallelism=deepcopy(_DECODE_SHAPE), timing={"systems_paths": roots})
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"].pop("preset", None)
    prediction = {"engine": raw["engine"], "traffic": raw["traffic"]}
    assert _replay(prediction).metrics["completed_requests"] == 8
    policy = Path(roots[0]) / "query_versions.yaml"
    if broken == "duplicate":
        policy.write_text("defaults:\n  vllm:\n    current: 0.32.0\n    current: 0.30.0\n")
    elif broken == "syntax":
        policy.write_text("defaults: [")
    else:
        policy.unlink()
        if broken == "directory":
            policy.mkdir()
        else:
            policy.symlink_to(policy.parent / "missing")
    with pytest.raises(ValueError, match="[Vv]ersion policy .*query_versions.yaml"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))


@pytest.mark.parametrize("version", ["current", "0.32.0"])
@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_compiled_default_replay_keeps_selected_directory(
    tmp_path, monkeypatch, synthetic_alias_data, version, snapshot, override
):
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    path = None
    if snapshot:
        model = _native("aggregated", backend_version="0.32.0", estimator_config={}, transfer_policy=())
        path = _moved(model, tmp_path, "referenced", include_perf_db=False)
    raw = _planner_request(path, mode="aggregated")
    raw["engine"].update(backend="vllm", backend_version=version, systems_paths=["default"])
    if snapshot:
        raw["engine"].update(transfer_policy=[])
        raw["engine"]["workers"]["aggregated"]["timing"].update(estimation_mode="op_level", fallback_policy="deny")
    if override:
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", _hardware_policy(tmp_path, "0.32.0"))
    raw["engine"]["workers"]["aggregated"]["parallelism"].pop("preset", None)
    prediction = CorePredictionConfig.model_validate({"engine": raw["engine"], "traffic": raw["traffic"]})
    spec = prediction_to_replay_spec(prediction)
    selected = spec.backend_deployment.agg_engine_args["timing_model"]["config"]["systems_paths"]
    assert selected == [default_systems_path()]
    # The directory remains on disk. Only discovering the default data again would fail.
    _switch_to_empty_cache(tmp_path, monkeypatch)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        report = runner.run(spec)
    finally:
        runner.close()
    assert report.metrics["completed_requests"] == 8


def test_exported_default_peer_keeps_selected_directory(tmp_path, monkeypatch, synthetic_alias_data):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.data.default_systems import clear_default_systems_cache
    from tests.unit.data.test_op_publish import _build

    decode = _planner("decode", kinds=("decode",), backend_version="0.32.0", synthetic_observations=True)
    raw = _planner_request(_moved(decode, tmp_path, "decode", include_perf_db=False))
    raw["engine"].update(backend_version="current", systems_paths=["default"])
    raw["engine"]["workers"]["prefill"]["parallelism"] = deepcopy(_DECODE_SHAPE)
    [candidate] = _planner_run(raw).selected_candidates
    selected = default_systems_path()
    assert candidate.prediction_config["engine"]["workers"]["prefill"]["timing"]["systems_paths"] == [selected]
    control = _replay(candidate.prediction_config)
    assert control.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]

    # A different, valid collection makes rediscovery observable in timing,
    # without changing the release, hardware, or original selected directory.
    for table in synthetic_alias_data.glob("data/h200_sxm/gemm/vllm/*/gemm_perf.parquet"):
        data = pq.read_table(table).to_pydict()
        data["latency"] = [value * 4 for value in data["latency"]]
        pq.write_table(pa.table(data), table)
    other = tmp_path / "slower-published"
    _build(synthetic_alias_data, other)
    monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", str(other))
    clear_default_systems_cache()
    replay = _replay(candidate.prediction_config)
    assert replay.metrics["completed_requests"] == 8
    assert replay.metrics["mean_ttft_ms"] == control.metrics["mean_ttft_ms"]
    moving = deepcopy(candidate.prediction_config)
    moving["engine"]["workers"]["prefill"]["timing"]["systems_paths"] = ["default"]
    assert _replay(moving).metrics["mean_ttft_ms"] > replay.metrics["mean_ttft_ms"]


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
def test_unknown_snapshot_alias_ignores_unversioned_peer(tmp_path, synthetic_alias_data, timing):
    decode = _planner("decode", kinds=("decode",), synthetic_observations=True)
    raw = _planner_request(_moved(decode, tmp_path, "decode", include_perf_db=False))
    hardware = Path(_hardware_policy(tmp_path, "0.32.0"))
    (hardware / "query_versions.yaml").unlink()
    raw["engine"].update(backend_version="current", systems_paths=[str(hardware)])
    workers = raw["engine"]["workers"]
    workers["decode"]["timing"]["systems_paths"] = [str(synthetic_alias_data)]
    workers["prefill"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={"type": timing, **({"prefill_ms": 1.0, "decode_ms": 1.0} if timing == "fixed" else {})},
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
    )
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["backend_version"] == "0.32.0"
    assert candidate.prediction_config["engine"]["backend_version"] == "0.32.0"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("requested", ["current", None])
def test_predict_unknown_snapshot_alias_needs_only_hardware_policy(tmp_path, synthetic_alias_data, requested):
    model = _planner("decode", kinds=("decode",), synthetic_observations=True)
    raw = _planner_request(_moved(model, tmp_path, "decode", include_perf_db=False))
    engine = raw["engine"]
    engine.update(backend_version=requested, systems_paths=[_hardware_policy(tmp_path, "0.32.0")])
    for worker in engine["workers"].values():
        worker["parallelism"] = {key: value for key, value in _DECODE_SHAPE.items() if key != "preset"}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    engine["workers"]["prefill"]["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    engine["workers"]["decode"]["timing"].update(estimation_mode="fpm_regression", fallback_policy="deny")
    engine["workers"]["decode"]["timing"]["systems_paths"] = engine["systems_paths"]
    prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
    assert prediction_to_replay_spec(prediction).backend_deployment.backend_version == ("0.32.0" if requested else "")
    assert _replay(prediction).metrics["completed_requests"] == 8


def _mixed_fixed_aggregate_request(tmp_path, timing):
    raw, hardware = _gemma_decode_request(tmp_path, "0.26.0", synthetic_observations=True)
    engine = raw["engine"]
    engine.update(
        mode={"choices": ["aggregated", "disaggregated"]},
        backend_version="current",
        systems_paths=[str(hardware)],
        context_length=512,
    )
    raw["traffic"]["source"]["input_tokens"] = 384
    raw["optimizer"]["max_trials"] = 2
    workers = engine["workers"]
    workers["aggregated"] = {
        "parallelism": deepcopy(_DECODE_SHAPE),
        "timing": {"type": timing, **({"prefill_ms": 1.0, "decode_ms": 1.0} if timing == "fixed" else {})},
        "scheduler": {"max_batched_tokens": 8192, "max_sequences": 256},
        "kv_cache": {"block_size": _BLOCK, "capacity": {"memory_fraction": 0.03002}},
    }
    for role in ("prefill", "decode"):
        workers[role]["parallelism"] = deepcopy(_DECODE_SHAPE)
        workers[role]["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    return raw, hardware


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("operation_data", [False, True])
def test_mixed_fixed_aggregate_pins_capacity_release(tmp_path, timing, operation_data):
    raw, hardware = _mixed_fixed_aggregate_request(tmp_path, timing)
    # Both releases must stay available when only the alias policy changes.
    if operation_data:
        for version in ("0.26.0", "0.32.0"):
            _add_fleet_version(hardware, version)
    result = _planner_run(raw)
    assert result.counts.feasible == 2, [record.reason for record in result.candidates]
    aggregates = [record for record in result.candidates if record.config["deployment_mode"] == "agg"]
    assert len(aggregates) == 1, [record.config["deployment_mode"] for record in result.candidates]
    [candidate] = aggregates
    assert candidate.config["forward_pass_estimators"] == {}
    assert candidate.config["backend_version"] == "0.26.0"
    assert candidate.prediction_config["engine"]["backend_version"] == "0.26.0"
    prediction = CorePredictionConfig.model_validate(candidate.prediction_config)
    blocks = prediction_to_replay_spec(prediction).backend_deployment.agg_engine_args["num_gpu_blocks"]
    assert blocks * _BLOCK >= 384
    assert _replay(prediction).metrics["completed_requests"] == 8

    (hardware / "query_versions.yaml").write_text("defaults:\n  vllm: {current: 0.32.0, previous: 0.26.0}\n")
    replay = prediction_to_replay_spec(prediction)
    assert replay.backend_deployment.agg_engine_args["num_gpu_blocks"] == blocks
    assert _replay(prediction).metrics["completed_requests"] == 8


@pytest.fixture
def synthetic_gemma_alias_data(synthetic_alias_data, tmp_path, monkeypatch):
    """Synthetic timing anchors for the two-layer Gemma geometry fixture, not silicon evidence."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tests.unit.data.test_op_publish import _build

    root = synthetic_alias_data
    version = "0.32.0"
    gemm = root / f"data/{_SYSTEM}/gemm/vllm/{version}"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"gemm_dtype": "bfloat16", "m": m, "n": n, "k": k, "latency": 1.0}
                for m in (1, 4, 8, 128, 384, 512)
                for n in (1024, 1536, 2048, 3072, 4096)
                for k in (1024, 2048)
            ]
        ),
        gemm / "gemm_perf.parquet",
    )
    attention = root / f"data/{_SYSTEM}/attention/vllm/{version}"
    for phase in ("context", "generation"):
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "batch_size": batch,
                        "isl": context,
                        **({"step": 0} if phase == "generation" else {}),
                        "num_heads": 8,
                        "num_key_value_heads": 8,
                        "head_dim": 128,
                        "attn_dtype": "bfloat16",
                        "kv_cache_dtype": "bfloat16",
                        "latency": 1.0,
                    }
                    for batch in (1, 4, 8)
                    for context in (16, 128, 384, 512)
                ]
            ),
            attention / f"{phase}_attention_perf.parquet",
        )
    for family in ("gemm", "attention"):
        source = root / f"data/{_SYSTEM}/{family}/vllm/{version}"
        target = source.with_name("0.26.0")
        shutil.copytree(source, target)
        if family == "attention":
            for path in target.glob("*_attention_perf.parquet"):
                table = pq.read_table(path).to_pydict()
                table["num_key_value_heads"] = [2] * len(table["latency"])
                table["head_dim"] = [128] * len(table["latency"])
                pq.write_table(pa.table(table), path)
    published = tmp_path / "gemma-published"
    _build(root, published)
    monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", str(published))
    return root


@pytest.mark.parametrize("missing_policy", [False, True])
@pytest.mark.parametrize("fitted_role", ["prefill", "decode"])
@pytest.mark.parametrize("two_roots", [False, True])
def test_ordinary_peer_supplies_transfer_release_for_unknown_snapshot(
    tmp_path, synthetic_gemma_alias_data, missing_policy, fitted_role, two_roots
):
    raw, hardware = _gemma_decode_request(tmp_path, "unknown", synthetic_observations=True)
    policy = hardware / "query_versions.yaml"
    if missing_policy:
        policy.unlink()
    else:
        policy.write_text("defaults: {vllm: {current: 0.26.0}}\n")
    engine = raw["engine"]
    engine.update(systems_paths=[str(hardware)], kv_transfer={"bandwidth_gb_per_second": 0.05})
    workers = engine["workers"]
    workers["prefill"]["timing"] = {"systems_paths": [_ordinary_policy(tmp_path, "0.32.0")]}
    if fitted_role == "prefill":
        model = _planner(
            "prefill",
            kinds=("prefill",),
            model=engine["model"],
            system=_SYSTEM,
            tp=1,
            pp=1,
            attention_dp=1,
            synthetic_observations=True,
        )
        path = _moved(model, tmp_path, "prefill", include_perf_db=False)
        workers["prefill"]["timing"], workers["decode"]["timing"] = (
            workers["decode"]["timing"],
            workers["prefill"]["timing"],
        )
        workers["prefill"]["timing"]["estimator_config"]["state_snapshot"]["path"] = str(path)
    if two_roots:
        ordinary_role = "decode" if fitted_role == "prefill" else "prefill"
        workers[fitted_role]["timing"]["systems_paths"] = list(workers[ordinary_role]["timing"]["systems_paths"])
        workers[ordinary_role]["timing"]["systems_paths"].insert(0, str(hardware))
    for worker in (workers["prefill"], workers["decode"]):
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["parallelism"].pop("preset", None)
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}

    timings = []
    for requested in ("0.32.0", "current"):
        engine["backend_version"] = requested
        prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
        deployment = prediction_to_replay_spec(prediction).backend_deployment
        assert deployment.backend_version == "0.32.0"
        # At 0.32.0: two layers x K and V x eight KV heads x 128 x BF16.
        assert deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 8192
        if requested == "current" and missing_policy and not two_roots:
            # A direct caller can preserve the deployment alias. Only the
            # ordinary worker needs that release for an explicitly sized pair.
            from dataclasses import replace

            spec = prediction_to_replay_spec(prediction)
            spec = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version=requested))
            runner = EngineReplayRunnerFactory().create(0)
            try:
                assert runner.run(spec).metrics["completed_requests"] == 8
            finally:
                runner.close()
        replay = _replay(prediction)
        assert replay.metrics["completed_requests"] == 8
        timings.append(replay.metrics["mean_ttft_ms"])
    assert timings[0] == timings[1]


def _ordinary_companion_request(tmp_path, timing, *, multi_root=False):
    """Ordinary timing selects 0.32; its memory-only peer advertises 0.26."""
    raw, hardware = _gemma_decode_request(tmp_path, "unknown", synthetic_observations=True)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.26.0}}\n")
    ordinary = _ordinary_policy(tmp_path, "0.32.0")
    engine = raw["engine"]
    engine.update(context_length=512, systems_paths=[str(hardware)])
    engine.pop("kv_transfer")
    raw["traffic"]["source"]["input_tokens"] = 384
    workers = engine["workers"]
    workers["prefill"]["timing"] = {
        "type": timing,
        **({"prefill_ms": 1.0, "decode_ms": 1.0} if timing == "fixed" else {}),
    }
    workers["decode"]["timing"] = {"systems_paths": [str(hardware), ordinary] if multi_root else [ordinary]}
    for worker in workers.values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    return raw, hardware, ordinary


def test_deferred_capacity_prunes_impossible_tp_before_one_trial(tmp_path, synthetic_gemma_alias_data):
    raw, _, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    engine.update(backend_version="current", systems_paths=[ordinary])
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 17
    for worker in engine["workers"].values():
        worker["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    engine["workers"]["decode"]["parallelism"]["tensor"] = {"choices": [1, 16]}
    raw["optimizer"].update(max_trials=1, seed=42)
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["decode_tp"] == 1
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_unused_broken_fallback_policy_does_not_abort_viable_branch(tmp_path, synthetic_gemma_alias_data):
    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    engine = raw["engine"]
    engine.update(
        backend_version="current", systems_paths=[ordinary], mode={"choices": ["aggregated", "disaggregated"]}
    )
    engine["workers"]["aggregated"] = deepcopy(engine["workers"]["prefill"])
    engine["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    broken = tmp_path / "unused-broken"
    broken.mkdir()
    shutil.copy(hardware / f"{_SYSTEM}.yaml", broken)
    (broken / "query_versions.yaml").write_text("defaults: [broken]\n")
    prefill_root = tmp_path / "prefill-ordinary"
    prefill_root.mkdir()
    engine["workers"]["prefill"]["timing"] = {"systems_paths": [_ordinary_policy(prefill_root, "0.26.0")]}
    engine["workers"]["decode"]["timing"]["systems_paths"].append(str(broken))
    raw["optimizer"]["max_trials"] = 2
    result = _planner_run(raw)
    aggregates = [candidate for candidate in result.selected_candidates if candidate.config["deployment_mode"] == "agg"]
    assert len(aggregates) == 1, [record.reason for record in result.candidates]
    assert _replay(aggregates[0].prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("explicit_block_size", [False, True])
def test_deferred_capacity_prunes_short_fixed_pool_even_without_timing(
    tmp_path, synthetic_gemma_alias_data, explicit_block_size
):
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    engine.update(
        backend_version="current", systems_paths=[ordinary], mode={"choices": ["aggregated", "disaggregated"]}
    )
    engine["workers"]["aggregated"] = deepcopy(engine["workers"]["prefill"])
    cache = engine["workers"]["prefill"]["kv_cache"]
    # 256 tokens < the 512-token window, with explicit 16-token or default
    # vLLM 64-token pages. The check must survive a failed timing lookup.
    cache["capacity"]["blocks"] = 16 if explicit_block_size else 4
    if not explicit_block_size:
        cache.pop("block_size")
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(hardware)]
    engine["workers"]["decode"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    raw["optimizer"].update(max_trials=1, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    assert {branch.deployment_mode for branch in enumerate_branches(config)} == {"agg"}
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["deployment_mode"] == "agg"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("companion_role", ["prefill", "decode"])
def test_predict_ordinary_peer_selects_companion_capacity_release(
    tmp_path, synthetic_gemma_alias_data, timing, companion_role
):
    raw, _, ordinary = _ordinary_companion_request(tmp_path, timing, multi_root=True)
    Path(ordinary, "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0, previous: 0.26.0}}\n")
    workers = raw["engine"]["workers"]
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    if companion_role == "decode":
        workers["prefill"], workers["decode"] = workers["decode"], workers["prefill"]
    for worker in workers.values():
        worker["parallelism"].pop("preset")
    for version in ("0.32.0", "current", None):
        raw["engine"]["backend_version"] = version
        prediction = CorePredictionConfig.model_validate({"engine": raw["engine"], "traffic": raw["traffic"]})
        spec = prediction_to_replay_spec(prediction)
        args = getattr(spec.backend_deployment, f"{companion_role}_engine_args")
        # The 0.32 release uses eight KV heads: 8192 B/token leaves 19 blocks.
        # The two-head 0.26 geometry would incorrectly leave 269 blocks.
        assert args["num_gpu_blocks"] == 19
        assert spec.backend_deployment.backend_version == "0.32.0"
        assert _replay(prediction).metrics["completed_requests"] == 0


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
def test_recommend_prunes_companion_capacity_before_branch_budget(tmp_path, synthetic_gemma_alias_data, timing):
    raw, _, _ = _ordinary_companion_request(tmp_path, timing, multi_root=True)
    engine = raw["engine"]
    engine["mode"] = {"choices": ["aggregated", "disaggregated"]}
    workers = engine["workers"]
    workers["aggregated"] = deepcopy(workers["prefill"])
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    for version in ("0.32.0", "current"):
        engine["backend_version"] = version
        [candidate] = _planner_run(raw).selected_candidates
        assert candidate.config["deployment_mode"] == "agg"
        assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
def test_recommend_capacity_keeps_selected_ordinary_root(tmp_path, synthetic_gemma_alias_data, timing):
    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, timing, multi_root=True)
    # A's frozen policy must not validate B's selected release. The companion
    # uses B as well, so its own hardware root is independent of the skipped A.
    (hardware / "query_versions.yaml").write_text("overrides: {h200_sxm: {vllm: {current: 0.26.0}}}\n")
    engine = raw["engine"]
    engine.update(backend_version="current", systems_paths=[ordinary])
    for worker in engine["workers"].values():
        worker["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["forward_pass_estimators"]["decode"]["config"]["systems_paths"] == [ordinary]
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("companion_role", ["prefill", "decode"])
@pytest.mark.parametrize("domain", ["choices", "range"])
def test_companion_capacity_keeps_viable_memory_fraction_choice(
    tmp_path, synthetic_gemma_alias_data, companion_role, domain
):
    raw, _, _ = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    raw["engine"]["backend_version"] = "current"
    workers = raw["engine"]["workers"]
    memory = {"choices": [0.03002, 0.08]} if domain == "choices" else {"range": {"min": 0.03002, "max": 0.08}}
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": memory}
    if companion_role == "decode":
        workers["prefill"], workers["decode"] = workers["decode"], workers["prefill"]
    raw["optimizer"]["max_trials"] = 12
    result = _planner_run(raw)
    assert result.counts.feasible > 0, [record.reason for record in result.candidates]
    if domain == "choices":
        assert result.counts.infeasible > 0
    for candidate in result.selected_candidates:
        if domain == "choices":
            assert candidate.config[f"{companion_role}_gpu_memory_utilization"] == 0.08
        assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_companion_log_block_size_keeps_larger_samples(tmp_path, synthetic_gemma_alias_data):
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search_space import enumerate_branches

    raw, _, _ = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    engine = raw["engine"]
    engine.update(context_length=768, backend_version="current")
    cache = engine["workers"]["prefill"]["kv_cache"]
    cache["capacity"]["blocks"] = 16
    engine["workers"]["decode"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    cache["block_size"] = 32
    with pytest.raises(NoViableParallelConfig):
        enumerate_branches(recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw)))

    cache["block_size"] = {"range": {"min": 32, "max": 64, "scale": "log"}}
    raw["optimizer"].update(max_trials=12, seed=42)
    result = _planner_run(raw)
    assert result.counts.feasible > 0, [item.reason for item in result.candidates]
    assert result.counts.infeasible > 0
    for candidate in result.selected_candidates:
        assert 16 * candidate.config["prefill_block_size"] >= 768
        assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_ordinary_capacity_uses_selected_root_beside_fixed_snapshot(tmp_path, synthetic_gemma_alias_data):
    raw, hardware = _gemma_decode_request(tmp_path, "0.26.0", synthetic_observations=True)
    ordinary = _ordinary_policy(tmp_path, "0.26.0")
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0, previous: 0.26.0}}\n")
    # The snapshot has its own agreeing policy; only the ordinary estimator
    # skips the first hardware-only root.
    snapshot_root = tmp_path / "snapshot-policy"
    shutil.copytree(hardware, snapshot_root)
    (snapshot_root / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.26.0}}\n")
    engine = raw["engine"]
    engine.update(context_length=512, systems_paths=[str(hardware)])
    engine.pop("kv_transfer")
    raw["traffic"]["source"]["input_tokens"] = 384
    workers = engine["workers"]
    workers["prefill"]["timing"] = {"systems_paths": [str(hardware), ordinary]}
    workers["decode"]["timing"]["systems_paths"] = [str(snapshot_root)]
    for worker in workers.values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    timings = []
    for requested in ("0.26.0", "current"):
        engine["backend_version"] = requested
        [candidate] = _planner_run(raw).selected_candidates
        prediction = CorePredictionConfig.model_validate(candidate.prediction_config)
        deployment = prediction_to_replay_spec(prediction).backend_deployment
        timing = deployment.prefill_engine_args["timing_model"]["config"]
        assert timing["backend_version"] == "0.26.0"
        assert timing["systems_paths"] == [ordinary]
        replay = _replay(prediction)
        assert replay.metrics["completed_requests"] == 8
        timings.append(replay.metrics["mean_ttft_ms"])
    assert timings[0] == timings[1]


def test_fixed_workers_reject_conflicting_geometry_aliases(tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    raw, hardware = _gemma_decode_request(tmp_path, "0.32.0", synthetic_observations=True)
    shutil.copy(PACKAGED_SYSTEMS_DIR / "h100_sxm.yaml", hardware)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0, previous: 0.26.0}}\n")
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=512, systems_paths=[str(hardware)])
    engine["kv_transfer"]["bytes_per_token"] = 2048
    for role, fraction in (("prefill", 0.03002), ("decode", 0.05291025)):
        worker = engine["workers"][role]
        worker["parallelism"] = {key: value for key, value in _DECODE_SHAPE.items() if key != "preset"}
        worker["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"memory_fraction": fraction}}
    engine["workers"]["decode"].update(hardware="h100_sxm")
    (hardware / "query_versions.yaml").write_text(
        "defaults: {vllm: {current: 0.32.0, previous: 0.26.0}}\n"
        "overrides: {h100_sxm: {vllm: {current: 0.26.0, previous: 0.32.0}}}\n"
    )
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    with pytest.raises(ValueError, match="different backend versions across roles"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    for release, expected in (("0.32.0", 19), ("0.26.0", 269)):
        engine["backend_version"] = release
        deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
        assert deployment.prefill_engine_args["num_gpu_blocks"] == expected
        assert deployment.decode_engine_args["num_gpu_blocks"] == expected
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    engine["backend_version"] = "current"
    assert (
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment.backend_version
        == "0.32.0"
    )


@pytest.mark.parametrize("unavailable", ["timing", "version"])
@pytest.mark.parametrize("ordinary_role", ["prefill", "decode"])
@pytest.mark.parametrize("multi_root", [False, True])
def test_companion_preflight_keeps_viable_sibling(
    tmp_path, synthetic_gemma_alias_data, unavailable, ordinary_role, multi_root
):
    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    engine = raw["engine"]
    engine.update(
        backend_version="current", systems_paths=[ordinary], mode={"choices": ["aggregated", "disaggregated"]}
    )
    raw["optimizer"]["max_trials"] = 2
    workers = engine["workers"]
    workers["aggregated"] = deepcopy(workers["prefill"])
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    if unavailable == "timing":
        empty = tmp_path / "without_tables"
        shutil.copytree(hardware, empty)
        workers["decode"]["timing"]["systems_paths"] = [str(hardware), str(empty)] if multi_root else [str(empty)]
        error = "ForwardPassEstimatorResolutionError"
    else:
        # The estimator validates the second directory's release. A fixed
        # companion's unrelated policy cannot reject that release for memory.
        (hardware / "query_versions.yaml").write_text("overrides: {h200_sxm: {vllm: {current: 0.26.0}}}\n")
        engine["systems_paths"] = [str(hardware), ordinary]
    if ordinary_role == "prefill":
        workers["prefill"], workers["decode"] = workers["decode"], workers["prefill"]
    result = _planner_run(raw)
    if unavailable == "version":
        assert result.counts.feasible == 2
        assert result.counts.failed == 0
        assert {candidate.config["deployment_mode"] for candidate in result.selected_candidates} == {"agg", "disagg"}
        for candidate in result.selected_candidates:
            replayed = _replay(candidate.prediction_config)
            assert replayed.metrics["completed_requests"] == 8
            assert replayed.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]
        return
    assert result.counts.feasible == 1
    assert result.counts.failed == 1
    assert any(error in (candidate.reason or "") for candidate in result.candidates)
    [candidate] = result.selected_candidates
    assert candidate.config["deployment_mode"] == "agg"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_single_root_companion_preflight_surfaces_malformed_policy(tmp_path, synthetic_gemma_alias_data):
    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.sdk.perf_database import VersionPolicyError

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    raw["engine"].update(backend_version="current", systems_paths=[ordinary])
    raw["engine"]["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    (hardware / "query_versions.yaml").write_text("defaults: [broken]\n")
    raw["engine"]["workers"]["decode"]["timing"]["systems_paths"] = [str(hardware)]
    with pytest.raises(VersionPolicyError):
        enumerate_branches(recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw)))


@pytest.mark.parametrize("raises", [False, True])
def test_late_companion_capacity_refusal_is_infeasible(tmp_path, monkeypatch, synthetic_gemma_alias_data, raises):
    from aisim.sweeper import search
    from aisim.sweeper.model_hw import NoViableParallelConfig

    raw, _, _ = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    raw["engine"]["backend_version"] = "current"
    raw["engine"]["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}

    def refuse(*args, **kwargs):
        if raises:
            raise NoViableParallelConfig("capacity changed after enumeration")
        return []

    # Only the late gate refuses: branch enumeration retains its real capacity
    # check. Both supported refusal forms must count as infeasible, not failed.
    monkeypatch.setattr(search, "_legal_parallel_configs", refuse)
    result = search.Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(
        recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    )
    assert result.counts.infeasible == 1
    assert result.counts.failed == 0
    assert result.candidates[0].reason_category.value == "kv_capacity"


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("shared_roots", [False, True])
def test_multi_root_ordinary_peer_defers_companion_capacity(tmp_path, synthetic_gemma_alias_data, timing, shared_roots):
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search import Sweeper

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, timing, multi_root=True)
    engine = raw["engine"]
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.25.0}}\n")
    engine.update(systems_paths=[ordinary], kv_transfer={"bandwidth_gb_per_second": 5})
    workers = engine["workers"]
    if shared_roots:
        engine["systems_paths"] = [str(hardware), ordinary]
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    results = []
    for version in ("0.32.0", "current"):
        engine["backend_version"] = version
        [candidate] = _planner_run(raw).selected_candidates
        assert candidate.config["backend_version"] == "0.32.0"
        replay = _replay(candidate.prediction_config)
        assert replay.metrics["completed_requests"] == 8
        assert replay.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]
        results.append(replay.metrics["mean_ttft_ms"])
    assert results[0] == results[1]

    # Selection must still prune a pool that cannot hold one prompt. At this
    # memory fraction, the selected release's eight-head geometry fits 19 blocks.
    workers["prefill"]["kv_cache"]["capacity"]["memory_fraction"] = 0.03002
    with pytest.raises(NoViableParallelConfig, match="no deployment_mode has a viable parallel"):
        Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(
            recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        )


def test_unknown_snapshot_resolves_geometry_before_capacity_filtering(tmp_path):
    from aisim.sweeper.model_hw import NoViableParallelConfig

    raw, decode = _gemma_decode_request(tmp_path, "unknown", synthetic_observations=True)
    prefill = tmp_path / "prefill"
    prefill.mkdir()
    shutil.copy(decode / f"{_SYSTEM}.yaml", prefill)
    for root, current in ((prefill, "0.26.0"), (decode, "0.32.0")):
        (root / "query_versions.yaml").write_text(f"defaults:\n  vllm: {{current: {current}}}\n")
        for version in ("0.26.0", "0.32.0"):
            _add_fleet_version(root, version)
    engine = raw["engine"]
    engine["context_length"] = 512
    engine["systems_paths"] = [str(prefill)]
    raw["traffic"]["source"]["input_tokens"] = 384
    workers = engine["workers"]
    for worker in workers.values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    for version in ("0.32.0", "current"):
        engine["backend_version"] = version
        concrete = deepcopy(engine)
        for worker in concrete["workers"].values():
            worker["parallelism"].pop("preset")
        prediction = CorePredictionConfig.model_validate({"engine": concrete, "traffic": raw["traffic"]})
        spec = prediction_to_replay_spec(prediction)
        # The literal control uses the release's eight KV heads (8192 B/token),
        # leaving only 19 blocks: too few for the 384-token prompt.
        assert spec.backend_deployment.prefill_engine_args["num_gpu_blocks"] == 19
        with pytest.raises((NoViableParallelConfig, RuntimeError), match="[Nn]o.*(viable|feasible)"):
            _planner_run(raw)

    # A fitting pool must execute every request and retain the fitted identity.
    workers["prefill"]["kv_cache"]["capacity"]["memory_fraction"] = 0.08
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == "0.32.0"
    assert candidate.config["forward_pass_estimators"]["decode"]["config"]["backend_version"] == "unknown"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("mode", ["aggregate", "explicit_transfer", "no_transfer"])
def test_explicit_blocks_skip_unused_alias_policy(tmp_path, timing, mode):
    raw, hardware = _mixed_fixed_aggregate_request(tmp_path, timing)
    engine = raw["engine"]
    workers = engine["workers"]
    # Only the fitted role has a version policy. The other mode never needs
    # to price operations, size blocks or infer transfer geometry.
    bare = Path(_hardware_policy(tmp_path, "0.26.0"))
    (bare / "query_versions.yaml").unlink()
    engine["systems_paths"] = [str(bare)]
    workers["aggregated"]["kv_cache"] = deepcopy(workers["prefill"]["kv_cache"])
    if mode != "aggregate":
        fitted = _planner(
            "aggregated", model=engine["model"], system=_SYSTEM, backend_version="0.26.0", synthetic_observations=True
        )
        path = _moved(fitted, tmp_path, "aggregate", include_perf_db=False)
        workers["aggregated"]["timing"] = {
            "estimator_config": {"state_snapshot": {"path": str(path)}},
            "systems_paths": [str(hardware)],
        }
        if mode == "no_transfer":
            engine.pop("kv_transfer")
        else:
            engine["kv_transfer"]["bytes_per_token"] = 2048
        for role in ("prefill", "decode"):
            workers[role]["timing"] = {
                "type": timing,
                **({"prefill_ms": 1.0, "decode_ms": 1.0} if timing == "fixed" else {}),
            }

    result = _planner_run(raw)
    assert result.counts.feasible == 2, [record.reason for record in result.candidates]
    for candidate in result.candidates:
        assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_mixed_fixed_split_pins_automatic_transfer_with_explicit_blocks(tmp_path):
    raw, hardware = _mixed_fixed_aggregate_request(tmp_path, "fixed")
    for version in ("0.26.0", "0.32.0"):
        _add_fleet_version(hardware, version)
    engine = raw["engine"]
    fitted = _planner(
        "aggregated",
        model=engine["model"],
        system=_SYSTEM,
        backend_version="0.26.0",
        synthetic_observations=True,
    )
    engine["workers"]["aggregated"]["timing"] = {
        "estimator_config": {
            "state_snapshot": {"path": str(_moved(fitted, tmp_path, "aggregate", include_perf_db=False))}
        }
    }
    engine["kv_transfer"]["bandwidth_gb_per_second"] = 0.05
    for role in ("prefill", "decode"):
        engine["workers"][role]["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    result = _planner_run(raw)
    assert result.counts.feasible == 2, [record.reason for record in result.candidates]
    [candidate] = [record for record in result.candidates if record.config["deployment_mode"] == "disagg"]
    prediction = CorePredictionConfig.model_validate(candidate.prediction_config)
    assert prediction.engine.backend_version == "0.26.0"
    before = _replay(prediction)
    # Moving the alias changes Gemma's geometry from two to eight KV heads.
    # The saved split must continue transferring 2048 B/token at its scored release.
    (hardware / "query_versions.yaml").write_text("defaults:\n  vllm: {current: 0.32.0, previous: 0.26.0}\n")
    spec = prediction_to_replay_spec(prediction)
    assert spec.backend_deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 2048
    assert _replay(prediction).metrics["mean_ttft_ms"] == before.metrics["mean_ttft_ms"]
    assert before.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]
    assert before.metrics["completed_requests"] == 8


def _switch_to_empty_cache(tmp_path, monkeypatch):
    from aisim_core.data.default_systems import clear_default_systems_cache

    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "empty-cache"))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    clear_default_systems_cache()


def _frozen_role_controls(tmp_path, role):
    """A constant 5 ms forest with no metadata.identity or snapshot."""
    path = tmp_path / f"{role}.json"
    path.write_text(
        json.dumps(
            {
                "schema": "aic_fpm_learned_forward_perf",
                "schema_version": 1,
                "worker_type": role,
                "target": "ms",
                "features": ["num_decode_requests"],
                "stores": {
                    f"pure_{role}": {
                        "baseline": 5.0,
                        "trees": [{"left": [-1], "right": [-1], "feature": [-1], "threshold": [0.0], "value": [0.0]}],
                    }
                },
                "metadata": {},
            }
        )
    )
    return {
        "estimation_mode": "fpm_learned",
        "estimator_config": {"fpm_learned": {"artifact_path": str(path), "adaptation": "frozen"}},
    }


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("consumer", ["predict", "recommend"])
def test_review_frozen_decode_uses_selected_pin(tmp_path, synthetic_gemma_alias_data, monkeypatch, bound, consumer):
    from aisim_core.data import default_systems
    from tests.unit.data.test_op_publish import _build

    raw, _ = _gemma_decode_request(tmp_path, "0.26.0", synthetic_observations=True)
    pinned = shutil.copytree(synthetic_gemma_alias_data, tmp_path / "pinned-systems")
    (pinned / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {vllm: {current: 0.26.0, previous: 0.30.0}}\noverrides: {}\n"
    )
    published = tmp_path / "published-pin"
    _build(pinned, published)
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL")
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    # The ambient default advertises 0.32, independently of the selected pin.
    monkeypatch.setattr(default_systems, "default_systems_path", lambda: str(synthetic_gemma_alias_data))
    engine = raw["engine"]
    raw["traffic"]["source"]["input_tokens"] = 384
    engine.update(backend_version="current", context_length=512)
    engine.pop("kv_transfer")
    for worker in engine["workers"].values():
        worker["parallelism"] = {key: value for key, value in _DECODE_SHAPE.items() if key != "preset"}
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
        worker["kv_cache"] = {"block_size": 16, "capacity": {"memory_fraction": 0.03002}}
    engine["workers"]["decode"]["timing"] = _frozen_role_controls(tmp_path, "decode")
    engine["workers"]["decode"]["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 1024}
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    if bound:
        literal = deepcopy(prediction)
        literal["engine"]["backend_version"] = "0.26.0"
        deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(literal)).backend_deployment
        identity = RustForwardPassPerfModel.learned_identity(deployment.decode_engine_args["timing_model"]["config"])
        identity["backend_version"] = "current"
        path = tmp_path / "decode.json"
        artifact = json.loads(path.read_text())
        artifact["metadata"]["identity"] = identity
        path.write_text(json.dumps(artifact))
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    assert deployment.backend_version == "0.26.0"
    # The two-layer fixture uses 2,048 bytes/token at 0.26 versus 8,192 at 0.32.
    assert deployment.prefill_engine_args["num_gpu_blocks"] == 269
    assert _replay(prediction).metrics["completed_requests"] == 8
    if consumer == "recommend":
        monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", str(synthetic_gemma_alias_data.parent / "gemma-published"))
        for worker in engine["workers"].values():
            worker["parallelism"]["preset"] = False
        [candidate] = _planner_run(raw).selected_candidates
        assert candidate.metrics["completed_requests"] == 8
        assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("policy", ["library", "restricted", "opt_in", "mismatch"])
def test_review_interpolation_peer_admits_its_library_release(tmp_path, synthetic_alias_data, monkeypatch, policy):
    from aisim_core.sdk.errors import PerfDataNotAvailableError
    from aisim_core.sdk.perf_database import UnlistedQueryVersionError
    from tests.unit.sdk.test_fpm_forward import _median_pair_request

    monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)
    raw = _request(None, mode="disaggregated")
    engine = raw["engine"]
    config, _, _ = _median_pair_request(tmp_path, "vllm", model_path=engine["model"], version="0.32.0", tp=1)
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL")
    root = Path(config.systems_paths[0])
    if policy in {"restricted", "opt_in"}:
        # The operation catalog lists only 0.30. The FPM library contains 0.32.
        (root / "data" / "gb300" / "gemm" / "vllm" / "0.30.0").mkdir(parents=True)
        (root / "query_versions.yaml").write_text("overrides: {gb300: {vllm: {current: 0.30.0}}}\n")
    if policy == "opt_in":
        monkeypatch.setenv("AIC_ALLOW_UNLISTED_VERSIONS", "1")
    version = "0.26.0" if policy == "mismatch" else "0.32.0"
    engine.update(backend="vllm", backend_version=version, hardware="gb300", systems_paths=[str(root)])
    for worker in engine["workers"].values():
        worker["parallelism"] = {key: value for key, value in _DECODE_SHAPE.items() if key != "preset"}
        worker["kv_cache"] = {"block_size": 16, "capacity": {"memory_fraction": 0.5}}
    engine["workers"]["decode"]["timing"] = {
        "estimation_mode": "fpm_interpolation",
        "estimator_config": config.estimator_config,
    }
    engine["workers"]["decode"]["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 1024}
    engine["workers"]["prefill"]["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    if policy == "restricted":
        with pytest.raises(ValueError, match="not a queryable version"):
            prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
        engine["workers"]["decode"]["timing"] = {"estimation_mode": "op_level"}
        with pytest.raises(UnlistedQueryVersionError, match="0.32.0"):
            prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
        return
    if policy == "mismatch":
        with pytest.raises(PerfDataNotAvailableError, match="sidecar backend_version"):
            prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
        return
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    assert deployment.backend_version == "0.32.0"
    assert deployment.prefill_engine_args["num_gpu_blocks"] > 0
    timing = deployment.decode_engine_args["timing_model"]["config"]
    model = RustForwardPassPerfModel.best_available(timing)
    try:
        # The fixture stores 7.125 ms at decode KV=512; no catalog lists 0.32.
        assert model.estimate_forward_pass_time_ms([_rank(0, 1, 512)]) == 7.125
    finally:
        model.close()


def test_review_unbound_forest_export_keeps_scored_release(tmp_path, synthetic_gemma_alias_data):
    raw, hardware = _gemma_decode_request(tmp_path, "0.26.0", synthetic_observations=True)
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=512, systems_paths=[str(hardware)])
    engine.pop("kv_transfer")
    raw["traffic"]["source"]["input_tokens"] = 384
    for worker in engine["workers"].values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
        worker["kv_cache"] = {"block_size": 16, "capacity": {"memory_fraction": 0.03002}}
    engine["workers"]["decode"]["timing"] = _frozen_role_controls(tmp_path, "decode")
    engine["workers"]["decode"]["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 1024}
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == "0.26.0"
    assert candidate.prediction_config["engine"]["backend_version"] == "0.26.0"
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0, previous: 0.26.0}}\n")
    replay = _replay(candidate.prediction_config)
    assert replay.metrics["completed_requests"] == candidate.metrics["completed_requests"] == 8


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("version", [None, "current", "0.5.23"])
def test_review_afd_ignores_memory_only_policy(tmp_path, synthetic_alias_data, timing, version):
    raw, hardware, measured = _synthetic_afd_request(tmp_path, synthetic_alias_data)
    engine = raw["engine"]
    engine.update(backend_version=version, systems_paths=[str(hardware), str(measured)])
    prefill = engine["workers"]["prefill"]
    prefill["timing"] = {"type": timing, **({"prefill_ms": 1.0, "decode_ms": 1.0} if timing == "fixed" else {})}
    prefill["kv_cache"]["capacity"] = {"memory_fraction": 0.5}
    prediction = {"engine": deepcopy(engine), "traffic": raw["traffic"]}
    prediction["engine"]["workers"]["prefill"]["parallelism"].pop("preset")
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    assert deployment.backend_version == "0.5.23"
    assert _replay(prediction).metrics["completed_requests"] == 8
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["decode"]["afd"].pop(name)
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == "0.5.23"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("version", [None, "current", "0.32.0"])
@pytest.mark.parametrize("local_tables", [False, True])
def test_review_direct_omitted_release_sizes_memory_peer(
    tmp_path, synthetic_gemma_alias_data, timing, version, local_tables
):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw, hardware, _ = _ordinary_companion_request(tmp_path, timing)
    if local_tables:
        # A fixed worker's unrelated 0.26 tables cannot disqualify the release used by decode.
        _add_fleet_version(hardware, "0.26.0")
    raw["traffic"]["source"]["input_tokens"] = 128
    engine = raw["engine"]
    engine["backend_version"] = "0.32.0"
    for worker in engine["workers"].values():
        worker["parallelism"].pop("preset")
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    prefill = spec.backend_deployment.prefill_engine_args
    prefill.pop("num_gpu_blocks")
    prefill.update(
        aic_backend="vllm",
        aic_system=_SYSTEM,
        aic_model_path=engine["model"],
        systems_path=str(hardware),
        gpu_memory_utilization=0.03002,
        max_num_batched_tokens=8192,
        max_num_seqs=256,
    )
    decode = spec.backend_deployment.decode_engine_args["timing_model"]["config"]
    decode.pop("backend_version")
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version=version or ""))
    result = _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=False)
    assert result["spec"]["engine"]["prefill"]["rank"]["num_gpu_blocks"] == 19
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize(
    "version, worker_pin, expected",
    [
        ("current", None, None),
        ("", None, None),
        ("0.32.0", None, 19),
        ("0.26.0", None, 269),
        ("", "0.32.0", 19),
        ("", "0.26.0", 269),
    ],
)
def test_review_direct_fixed_workers_compare_automatic_releases(tmp_path, timing, version, worker_pin, expected):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw, hardware = _gemma_decode_request(tmp_path, "0.32.0", synthetic_observations=True)
    other = _hardware_policy(tmp_path, "0.26.0", previous="0.32.0")
    engine = raw["engine"]
    engine.update(backend_version="0.32.0", context_length=512)
    engine.pop("kv_transfer")
    for worker in engine["workers"].values():
        worker["parallelism"] = {key: value for key, value in _DECODE_SHAPE.items() if key != "preset"}
        worker["timing"] = {"type": timing, **({"prefill_ms": 1.0, "decode_ms": 1.0} if timing == "fixed" else {})}
        worker["kv_cache"] = {"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}}
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    for role, root in (("prefill", str(hardware)), ("decode", other)):
        args = getattr(spec.backend_deployment, f"{role}_engine_args")
        args.pop("num_gpu_blocks")
        args.update(
            aic_backend="vllm",
            aic_system=_SYSTEM,
            aic_model_path=engine["model"],
            systems_path=root,
            gpu_memory_utilization=0.03002,
            max_num_batched_tokens=8192,
            max_num_seqs=256,
        )
        if worker_pin:
            args["aic_backend_version"] = worker_pin
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version=version))
    if expected is None:
        with pytest.raises(ValueError, match="one concrete backend_version|different backend versions"):
            _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=False)
    else:
        result = _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=False)
        assert [result["spec"]["engine"][role]["rank"]["num_gpu_blocks"] for role in ("prefill", "decode")] == [
            expected
        ] * 2


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("version", ["", "current", "next", "0.32.0"])
def test_review_direct_unknown_snapshot_recorded_capacity(tmp_path, synthetic_gemma_alias_data, explicit, version):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw, hardware, _ = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    engine["backend_version"] = "0.32.0"
    fitted = _planner(
        "prefill",
        kinds=("prefill",),
        model=engine["model"],
        system=_SYSTEM,
        backend_version="unknown",
        tp=1,
        pp=1,
        attention_dp=1,
        kv_block_size=16,
        deployment_limits={"max_kv_tokens": 16384},
        synthetic_observations=True,
    )
    snapshot = _moved(fitted, tmp_path, "unknown-prefill", include_perf_db=False)
    prefill = engine["workers"]["prefill"]
    prefill["timing"] = {
        "estimation_mode": "fpm_regression",
        "fallback_policy": "deny",
        "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
        "systems_paths": [str(hardware)],
    }
    for worker in engine["workers"].values():
        worker["parallelism"].pop("preset")
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    if not explicit:
        spec.backend_deployment.prefill_engine_args.pop("num_gpu_blocks")
    spec = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version=version))
    result = _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=False)
    assert result["spec"]["engine"]["prefill"]["rank"]["num_gpu_blocks"] == 1024
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("local_shadow", [False, True])
@pytest.mark.parametrize("conflict", [False, True])
def test_review_sdk_frozen_default_token_policy(tmp_path, synthetic_alias_data, monkeypatch, local_shadow, conflict):
    from aisim_core.data import default_systems
    from aisim_core.data.ensure import DataConflictError
    from tests.unit.data.test_op_publish import _build

    controls = _frozen_role_controls(tmp_path, "decode")
    config = dict(
        model=_MODEL,
        system=_SYSTEM,
        backend="vllm",
        backend_version="current",
        worker_type="decode",
        tp=1,
        pp=1,
        attention_dp=1,
        systems_paths=[str(synthetic_alias_data)],
        **controls,
    )
    identity = RustForwardPassPerfModel.learned_identity(config)
    path = tmp_path / "decode.json"
    artifact = json.loads(path.read_text())
    artifact["metadata"]["identity"] = identity
    path.write_text(json.dumps(artifact))
    published = tmp_path / "sdk-pinned"
    _build(synthetic_alias_data, published)
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL")
    default = shutil.copytree(synthetic_alias_data, tmp_path / "actual-default")
    if conflict:
        (default / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.30.0}}\n")
    monkeypatch.setattr(default_systems, "default_systems_path", lambda: str(default))
    monkeypatch.chdir(tmp_path)
    if local_shadow:
        shadow = shutil.copytree(synthetic_alias_data, tmp_path / "default")
        (shadow / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.30.0}}\n")
    config["systems_paths"] = ["default"]
    if conflict:
        with pytest.raises(DataConflictError, match="frozen backend_version"):
            RustForwardPassPerfModel.best_available(config)
    else:
        model = RustForwardPassPerfModel.best_available(config)
        try:
            assert model.diagnostics()["readiness"] == "ready"
        finally:
            model.close()


@pytest.mark.parametrize("alias", ["current", "previous", "next"])
@pytest.mark.parametrize("transfer", [False, True])
def test_sdk_frozen_roles_keep_alias_without_operation_data(tmp_path, monkeypatch, alias, transfer):
    from aisim.sweeper.config import SmartSearchConfig, Workload
    from aisim.sweeper.parallel_enum import DisaggParallelConfig, ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.search import _materialize_one
    from aisim_core.data.ensure import MissingDataError
    from aisim_core.sdk import perf_database

    for name in ("AISIM_DATASET", "AISIM_DATA_LOCAL", "AICONFIGURATOR_SYSTEMS_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    _switch_to_empty_cache(tmp_path, monkeypatch)
    with pytest.raises(MissingDataError):
        default_systems_path()

    controls = {}
    sample = {"deployment_mode": "disagg", "model_name": _MODEL, "hardware_sku": _SYSTEM, "backend": "vllm"}
    for role in ("prefill", "decode"):
        controls[role] = _frozen_role_controls(tmp_path, role)
        sample.update({f"{role}_{key}": 1 for key in ("tp", "pp", "attention_dp", "moe_tp", "moe_ep")})
        sample[f"{role}_block_size"] = _BLOCK
    space = SearchSpace(
        model_name=_MODEL,
        hardware_sku=_SYSTEM,
        backend=["vllm"],
        backend_version=alias,
        deployment_mode=["disagg"],
        role_estimator_controls=controls,
        context_length=512,
        prefill_num_gpu_blocks=1024,
        decode_num_gpu_blocks=1024,
        prefill_block_size=[_BLOCK],
        decode_block_size=[_BLOCK],
        kv_transfer_bytes_per_token=64 if transfer else None,
        kv_transfer_bandwidth=100.0 if transfer else None,
    )
    resolved = ForwardPassEstimatorResolver(space).resolve_candidate(sample)
    for role, rank in (("prefill", _rank(128, 0, 0)), ("decode", _rank(0, 1, 128))):
        config = resolved[role].config
        assert config["backend_version"] == alias
        assert config["systems_paths"] == []
        model = RustForwardPassPerfModel.best_available(config)
        try:
            assert model.estimate_forward_pass_time_ms([rank]) == 5.0
        finally:
            model.close()

    config = SmartSearchConfig(search_space=space, workload=Workload(isl=128, osl=16, concurrency=4, request_count=8))
    selection = {"deployment_mode": "disagg", "backend": "vllm"}
    for role in ("prefill", "decode"):
        selection[f"{role}_block_size"] = _BLOCK
        selection.update({f"{role}_max_num_batched_tokens": 512, f"{role}_max_num_seqs": 4})
    worker = ReplicaParallelConfig(ParallelShape(tp=1, pp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    prepared, error = _materialize_one(
        selection,
        DisaggParallelConfig(prefill=worker, decode=worker),
        config=config,
        goal=config.goal,
        providers={},
        provider_plans={},
        runner_factory=EngineReplayRunnerFactory(),
    )
    assert error is None, error
    assert prepared.sample["backend_version"] == alias
    runner = EngineReplayRunnerFactory().create(0)
    try:
        report = runner.run(prepared.replay_spec)
    finally:
        runner.close()
    assert report.metrics["completed_requests"] == 8


@pytest.mark.parametrize("decode_release", ["0.32.0", "0.30.0"])
def test_sdk_frozen_roles_validate_alias_across_hardware(tmp_path, monkeypatch, decode_release):
    from aisim.sweeper.parallel_enum import DisaggParallelConfig, ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.sample import unroll_sample
    from aisim_core.sdk import perf_database

    root = _hardware_policy(tmp_path, "0.32.0")
    shutil.copy(Path(root) / f"{_SYSTEM}.yaml", Path(root) / "gb300.yaml")
    (Path(root) / "query_versions.yaml").write_text(
        f"defaults: {{vllm: {{current: 0.32.0}}}}\noverrides: {{gb300: {{vllm: {{current: {decode_release}}}}}}}\n"
    )
    # An ambient named root would enter the learned identity and disable the
    # standalone shortcut. Supply only default hardware-policy discovery.
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)
    # Make the effective default policy visible to the slot-only lookup.
    monkeypatch.setattr("aisim_core.data.default_systems.resolved_default_systems_path", lambda: root)
    monkeypatch.setattr(perf_database, "_default_systems_path", lambda: pytest.fail("unexpected default composition"))
    space = SearchSpace(
        model_name=_MODEL,
        hardware_sku=_SYSTEM,
        decode_hardware_sku="gb300",
        backend=["vllm"],
        backend_version="current",
        deployment_mode=["disagg"],
        role_estimator_controls={role: _frozen_role_controls(tmp_path, role) for role in ("prefill", "decode")},
        prefill_num_gpu_blocks=1024,
        decode_num_gpu_blocks=1024,
    )
    worker = ReplicaParallelConfig(ParallelShape(tp=1, pp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    selection = {"deployment_mode": "disagg", "backend": "vllm"}
    for role in ("prefill", "decode"):
        selection.update(
            {f"{role}_max_num_batched_tokens": 512, f"{role}_max_num_seqs": 4, f"{role}_block_size": _BLOCK}
        )
    sample = unroll_sample(
        search_space=space,
        selection=selection,
        parallel_config=DisaggParallelConfig(prefill=worker, decode=worker),
    )
    resolver = ForwardPassEstimatorResolver(space)
    if decode_release != "0.32.0":
        with pytest.raises(ForwardPassEstimatorResolutionError, match="inconsistent backend versions"):
            resolver.resolve_candidate(sample)
    else:
        resolved = resolver.resolve_candidate(sample)
        assert all(spec.config["systems_paths"] == [] for spec in resolved.values())
        assert {resolver.resolved_role_version(sample, role, spec) for role, spec in resolved.items()} == {"0.32.0"}


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("frozen_role", ["prefill", "decode"])
def test_frozen_peer_resolves_alias_before_capacity_filter(tmp_path, synthetic_gemma_alias_data, timing, frozen_role):
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, _ = _ordinary_companion_request(tmp_path, timing)
    _add_fleet_version(hardware, "0.26.0")
    engine = raw["engine"]
    engine["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    engine["workers"]["decode"]["timing"] = _frozen_role_controls(tmp_path, "decode")
    engine["kv_transfer"] = {"bytes_per_token": 2048, "bandwidth_gb_per_second": 100.0}
    if frozen_role == "prefill":
        engine["workers"]["prefill"], engine["workers"]["decode"] = (
            engine["workers"]["decode"],
            engine["workers"]["prefill"],
        )
        engine["workers"]["prefill"]["timing"] = _frozen_role_controls(tmp_path, "prefill")
    raw["optimizer"].update(max_trials=1, seed=42)
    timings = []
    for version in ("0.26.0", "current"):
        engine["backend_version"] = version
        config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        assert len(enumerate_branches(config)) == 1
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.config["backend_version"] == "0.26.0"
        replay = _replay(candidate.prediction_config)
        assert replay.metrics["completed_requests"] == 8
        timings.append(replay.metrics["mean_ttft_ms"])
    assert timings[0] == timings[1]


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("frozen_role", ["prefill", "decode"])
def test_predict_frozen_alias_sizes_companion_at_frozen_release(
    tmp_path, synthetic_gemma_alias_data, timing, frozen_role
):
    raw, _, frozen_root = _ordinary_companion_request(tmp_path, timing)
    workers = raw["engine"]["workers"]
    for worker in workers.values():
        worker["parallelism"].pop("preset", None)
    workers["decode"]["timing"].update(_frozen_role_controls(tmp_path, "decode"))
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    if frozen_role == "prefill":
        workers["prefill"], workers["decode"] = workers["decode"], workers["prefill"]
        workers["prefill"]["timing"] = {
            **_frozen_role_controls(tmp_path, "prefill"),
            "systems_paths": [frozen_root],
        }
    companion = "decode" if frozen_role == "prefill" else "prefill"
    for version in ("0.32.0", "current"):
        raw["engine"]["backend_version"] = version
        prediction = CorePredictionConfig.model_validate({"engine": raw["engine"], "traffic": raw["traffic"]})
        deployment = prediction_to_replay_spec(prediction).backend_deployment
        assert deployment.backend_version == "0.32.0"
        # At 0.32.0, 19 whole blocks hold 304 tokens: the 384-token prompt
        # cannot fit. Resolving current on the companion's 0.26 policy admits it.
        assert getattr(deployment, f"{companion}_engine_args")["num_gpu_blocks"] == 19
        assert _replay(prediction).metrics["completed_requests"] == 0


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
def test_mixed_fixed_aggregate_exports_capacity_directory(tmp_path, monkeypatch, synthetic_alias_data, timing):
    raw, _ = _mixed_fixed_aggregate_request(tmp_path, timing)
    engine = raw["engine"]
    engine["systems_paths"] = ["default"]
    engine["workers"]["aggregated"]["kv_cache"]["capacity"]["memory_fraction"] = 0.08
    result = _planner_run(raw)
    assert result.counts.feasible == 2, [record.reason for record in result.candidates]
    [aggregate] = [record for record in result.candidates if record.config["deployment_mode"] == "agg"]
    prediction = CorePredictionConfig.model_validate(aggregate.prediction_config)
    assert prediction.engine.backend_version == "0.32.0"
    blocks = prediction_to_replay_spec(prediction).backend_deployment.agg_engine_args["num_gpu_blocks"]
    _switch_to_empty_cache(tmp_path, monkeypatch)
    assert prediction_to_replay_spec(prediction).backend_deployment.agg_engine_args["num_gpu_blocks"] == blocks
    assert _replay(prediction).metrics["completed_requests"] == 8


def test_fitted_export_reports_missing_offline_default(tmp_path, monkeypatch):
    from aisim.recommend import _export_systems_paths
    from aisim_core.data.ensure import MissingDataError

    _switch_to_empty_cache(tmp_path, monkeypatch)
    with pytest.raises(MissingDataError, match="Cannot export.*default.*local systems_paths"):
        _export_systems_paths(["default"])


@pytest.mark.parametrize("roots", ["engine", "worker", "unused"])
def test_fitted_export_pins_only_active_defaults(tmp_path, monkeypatch, synthetic_alias_data, roots):
    model = _planner("aggregated", backend_version="0.32.0", synthetic_observations=True)
    raw = _planner_request(_moved(model, tmp_path, "aggregate", include_perf_db=False), mode="aggregated")
    engine = raw["engine"]
    engine.update(backend_version="current", systems_paths=["default"])
    timing = engine["workers"]["aggregated"]["timing"]
    if roots == "worker":
        engine["systems_paths"] = [_hardware_policy(tmp_path, "0.32.0")]
        timing["systems_paths"] = ["default"]
    elif roots == "unused":
        # An overridden engine default must never require the default data on an offline host.
        timing["systems_paths"] = [_hardware_policy(tmp_path, "0.32.0")]
        _switch_to_empty_cache(tmp_path, monkeypatch)
    [candidate] = _planner_run(raw).selected_candidates
    _switch_to_empty_cache(tmp_path, monkeypatch)
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("requested", [None, "current", "next", "0.5.23"])
@pytest.mark.parametrize("bound", [None, "current", "0.5.23"])
def test_afd_frozen_companion_resolves_matching_alias(tmp_path, synthetic_alias_data, requested, bound):
    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    engine.update(backend_version=requested, systems_paths=[str(timing)])
    prefill = engine["workers"]["prefill"]
    prefill["parallelism"].pop("preset")
    prefill["timing"] = _frozen_role_controls(tmp_path, "prefill")
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(timing)]
    prediction = {"engine": engine, "traffic": raw["traffic"]}

    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    assert deployment.backend_version == "0.5.23"
    if bound is None:
        assert deployment.prefill_engine_args["timing_model"]["config"]["backend_version"] == "0.5.23"
    else:
        identity = RustForwardPassPerfModel.learned_identity(deployment.prefill_engine_args["timing_model"]["config"])
        identity["backend_version"] = bound
        path = tmp_path / "prefill.json"
        artifact = json.loads(path.read_text())
        artifact["metadata"]["identity"] = identity
        path.write_text(json.dumps(artifact))
        deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
        assert deployment.prefill_engine_args["timing_model"]["config"]["backend_version"] == bound
    actual = _replay(prediction)
    literal = deepcopy(prediction)
    literal["engine"]["backend_version"] = "0.5.23"
    expected = _replay(literal)
    assert actual.metrics["completed_requests"] == expected.metrics["completed_requests"] == 8
    assert actual.metrics["mean_ttft_ms"] == expected.metrics["mean_ttft_ms"]
    assert actual.metrics["mean_tpot_ms"] == expected.metrics["mean_tpot_ms"]
    recommendation = deepcopy(raw)
    if bound is None and requested is None:
        # The SDK requires a release identity for an unbound forest. Predict
        # can obtain it directly from AFD; use that literal for this control.
        recommendation["engine"]["backend_version"] = deployment.backend_version
    recommendation["engine"]["workers"]["prefill"]["parallelism"]["preset"] = False
    for name in ("n_a_nodes", "n_f_nodes"):
        recommendation["engine"]["workers"]["decode"]["afd"].pop(name)
    [candidate] = _planner_run(recommendation).selected_candidates
    replayed = _replay(candidate.prediction_config)
    assert replayed.metrics["completed_requests"] == 8
    assert replayed.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]
    if bound is not None:
        artifact["metadata"]["identity"]["tp"] = 2
        path.write_text(json.dumps(artifact))
        with pytest.raises(ValueError, match=r"metadata.identity"):
            _replay(prediction)


def test_afd_frozen_companion_rejects_conflicting_worker_policy(tmp_path, synthetic_alias_data):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data)
    engine = raw["engine"]
    engine["systems_paths"] = [str(timing)]
    prefill = engine["workers"]["prefill"]
    prefill["parallelism"].pop("preset")
    prefill["timing"] = {**_frozen_role_controls(tmp_path, "prefill"), "systems_paths": [str(hardware)]}
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(timing)]
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    with pytest.raises(ValueError, match="AFD pools resolve.*0.5.23.*estimator records.*0.5.21"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))


@pytest.mark.parametrize("conflict", [False, True])
def test_afd_ordinary_companion_resolves_before_literal_substitution(tmp_path, synthetic_alias_data, conflict):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    pools = tmp_path / "pool-tables"
    shutil.copytree(timing, pools)
    pool_hardware = tmp_path / "pool-hardware"
    shutil.copytree(hardware, pool_hardware)
    (pool_hardware / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.21, previous: 0.5.23}}\n")
    if conflict:
        for family in ("gemm", "attention", "moe"):
            source = timing / f"data/{_SYSTEM}/{family}/sglang/0.5.23"
            shutil.copytree(source, source.with_name("0.5.21"))
        (timing / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.21, previous: 0.5.23}}\n")
    engine = raw["engine"]
    prefill = engine["workers"]["prefill"]
    prefill["timing"] = {"estimation_mode": "op_level", "systems_paths": [str(hardware), str(timing)]}
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(pool_hardware), str(pools)]
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    prediction["engine"]["workers"]["prefill"]["parallelism"].pop("preset")
    if conflict:
        with pytest.raises(ValueError, match="AFD pools resolve.*0.5.23.*estimator records.*0.5.21"):
            prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    else:
        deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
        assert deployment.prefill_engine_args["timing_model"]["config"]["systems_paths"] == [str(timing)]
        assert _replay(prediction).metrics["completed_requests"] == 8
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["decode"]["afd"].pop(name)
    result = _planner_run(raw)
    if conflict:
        assert result.counts.failed == 1
        assert any("inconsistent backend versions" in (record.reason or "") for record in result.candidates)
    else:
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        assert _replay(result.selected_candidates[0].prediction_config).metrics["completed_requests"] == 8


def test_afd_configured_pool_order_survives_missing_peer_hardware(tmp_path, synthetic_alias_data):
    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    f_system = "review_h200"
    spec = yaml.safe_load((timing / f"{_SYSTEM}.yaml").read_text())
    spec["data_dir"] = f"data/{f_system}"
    (timing / f"{f_system}.yaml").write_text(yaml.safe_dump(spec))
    shutil.copytree(timing / f"data/{_SYSTEM}", timing / f"data/{f_system}")
    a_root = tmp_path / "attention-only"
    shutil.copytree(timing, a_root)
    (a_root / f"{f_system}.yaml").unlink()
    shutil.rmtree(a_root / f"data/{f_system}")
    shutil.rmtree(timing / f"data/{_SYSTEM}")
    worker = raw["engine"]["workers"]["decode"]
    worker["afd"]["f_system"] = f_system
    worker["timing"]["systems_paths"] = [str(timing), str(a_root)]
    prediction = deepcopy({"engine": raw["engine"], "traffic": raw["traffic"]})
    prediction["engine"]["workers"]["prefill"]["parallelism"].pop("preset")
    prediction["engine"]["workers"]["prefill"]["timing"].update(
        estimation_mode="fpm_regression", fallback_policy="deny"
    )
    control = deepcopy(prediction)
    control["engine"]["backend_version"] = "0.5.23"
    expected = _replay(control)
    actual = _replay(prediction)
    assert actual.metrics["completed_requests"] == expected.metrics["completed_requests"] == 8
    assert actual.metrics["mean_tpot_ms"] == expected.metrics["mean_tpot_ms"]
    for name in ("n_a_nodes", "n_f_nodes"):
        worker["afd"].pop(name)
    result = _planner_run(raw)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    assert _replay(result.selected_candidates[0].prediction_config).metrics["completed_requests"] == 8


def test_fixed_blocks_still_validate_automatic_host_geometry(tmp_path):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    raw, hardware = _gemma_decode_request(tmp_path, "0.32.0", synthetic_observations=True)
    shutil.copy(PACKAGED_SYSTEMS_DIR / "h100_sxm.yaml", hardware)
    (hardware / "query_versions.yaml").write_text(
        "defaults: {vllm: {current: 0.32.0, previous: 0.26.0}}\n"
        "overrides: {h100_sxm: {vllm: {current: 0.26.0, previous: 0.32.0}}}\n"
    )
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=512, systems_paths=[str(hardware)])
    engine.pop("kv_transfer")
    for worker in engine["workers"].values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    prefill = engine["workers"]["prefill"]
    prefill["kv_cache"] = {
        "block_size": 4,
        "capacity": {"type": "fixed", "blocks": 3},
        "host_offload": {"num_host_blocks": 1024},
    }
    engine["workers"]["decode"].update(hardware="h100_sxm")
    engine["workers"]["decode"]["kv_cache"] = {"block_size": _BLOCK, "capacity": {"memory_fraction": 0.08}}
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    prediction["engine"]["workers"]["prefill"]["parallelism"].pop("preset")
    prediction["engine"]["workers"]["decode"]["parallelism"].pop("preset")
    with pytest.raises(ValueError, match="different backend versions across roles"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    # Two layers * (8 newer / 2 older KV heads) * 128 head dimensions *
    # two K/V tensors * two BF16 bytes gives 8192 / 2048 bytes per token.
    for release, expected in (("0.32.0", 8192), ("0.26.0", 2048)):
        prediction["engine"]["backend_version"] = release
        deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
        assert deployment.prefill_engine_args["kv_cache_bytes_per_token"] == expected
    # Use enough fixed pages for recommendation's independent context bound.
    prefill["kv_cache"]["capacity"]["blocks"] = 1024
    result = _planner_run(raw)
    assert result.counts.failed == 1
    assert any("alias resolves differently" in (record.reason or "") for record in result.candidates)


def test_mixed_ordinary_aggregate_sizes_selected_release(tmp_path, synthetic_gemma_alias_data):
    raw, hardware = _mixed_fixed_aggregate_request(tmp_path, "fixed")
    engine = raw["engine"]
    ordinary = _ordinary_policy(tmp_path, "0.26.0")
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0, previous: 0.26.0}}\n")
    aggregate = engine["workers"]["aggregated"]
    aggregate["timing"] = {"systems_paths": [str(hardware), ordinary], "estimation_mode": "op_level"}
    engine["workers"]["decode"]["timing"]["systems_paths"] = [ordinary]
    # Make the fixed prefill the slow alternative, so losing the ordinary
    # aggregate also changes the winner, independently of the fitted surface.
    engine["workers"]["prefill"]["timing"]["prefill_ms"] = 1000.0
    results = []
    for version in ("0.26.0", "current"):
        engine["backend_version"] = version
        result = _planner_run(raw)
        assert result.counts.feasible == 2, [record.reason for record in result.candidates]
        selected = result.selected_candidates[0]
        assert selected.config["deployment_mode"] == "agg"
        assert _replay(selected.prediction_config).metrics["completed_requests"] == 8
        results.append(selected.metrics["request_throughput_rps"])
    assert results[0] == results[1]


def test_capacity_cache_rejects_hardware_change_during_sizing(tmp_path, monkeypatch):
    from aisim.sweeper import kv_load

    path = tmp_path / f"{_SYSTEM}.yaml"
    path.write_text("80")
    roots = (str(tmp_path),)
    revision = kv_load._hardware_revision(_SYSTEM, roots)

    def capacity():
        return kv_load._per_rank_capacity_tokens(
            kv_load.ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1),
            model_name=_MODEL,
            hardware_sku=_SYSTEM,
            backend="vllm",
            backend_version="0.32.0",
            systems_paths=roots,
            hardware_revision=revision,
            max_num_tokens=512,
            max_batch_size=1,
            memory_fraction=0.9,
            nextn=0,
        )

    def replace_before_estimate(*args, **kwargs):
        path.write_text("90")
        return int(path.read_text())

    monkeypatch.setattr(kv_load, "estimate_kv_tokens", replace_before_estimate)
    with pytest.raises(ValueError, match="hardware changed while sizing"):
        capacity()
    path.write_text("80")
    monkeypatch.setattr(kv_load, "estimate_kv_tokens", lambda *args, **kwargs: int(path.read_text()))
    assert capacity() == 80


@pytest.mark.parametrize("initial_measurements", [False, True])
@pytest.mark.parametrize("hardware_only_edit", [False, True])
def test_resolved_literal_capacity_refreshes_with_systems_generation(
    tmp_path, synthetic_gemma_alias_data, initial_measurements, hardware_only_edit, monkeypatch
):
    from aisim.recommend import _candidate_prediction
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk import perf_database

    raw, hardware = _gemma_decode_request(tmp_path, "unknown", synthetic_observations=True)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.26.0}}\n")
    (tmp_path / "lower").mkdir()
    lower = _hardware_policy(tmp_path / "lower", "0.26.0")
    # The snapshot carries no version. Geometry is selected from the two roots.
    engine = raw["engine"]
    engine.update(
        backend_version="current",
        context_length=512,
        systems_paths=[str(hardware)] if hardware_only_edit else [str(hardware), lower],
    )
    engine.pop("kv_transfer")
    raw["traffic"]["source"]["input_tokens"] = 384
    raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.01}
    for worker in engine["workers"].values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
    engine["workers"]["prefill"], engine["workers"]["decode"] = (
        engine["workers"]["decode"],
        engine["workers"]["prefill"],
    )
    fitted = _planner(
        "prefill",
        kinds=("prefill",),
        model=engine["model"],
        system=_SYSTEM,
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
    )
    snapshot = _moved(fitted, tmp_path, "prefill-refresh", include_perf_db=False)
    engine["workers"]["prefill"]["timing"] = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
    engine["workers"]["decode"]["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    engine["workers"]["decode"]["kv_cache"] = {"block_size": _BLOCK, "capacity": {"memory_fraction": 0.9}}
    if initial_measurements:
        _add_fleet_version(lower, "0.26.0")
    cfg = CoreRecommendationConfig.model_validate(raw)
    sweeper = Sweeper(
        runner_factory=EngineReplayRunnerFactory(),
        show_progress=False,
        prediction_config_factory=lambda sample, spec: _candidate_prediction(cfg, sample, spec, adapter_sections={}),
    )
    if hardware_only_edit:
        # Simulate an in-place rewrite under a coarse filesystem clock.
        path = hardware / f"{_SYSTEM}.yaml"
        original = perf_database._file_revision
        stamp = original(path)
        monkeypatch.setattr(
            perf_database, "_file_revision", lambda file: stamp if Path(file) == path else original(file)
        )
    capacities = []
    for refresh in (False, True):
        if refresh:
            spec_path = hardware / f"{_SYSTEM}.yaml"
            spec = yaml.safe_load(spec_path.read_text())
            spec["gpu"]["mem_capacity"] = 80 << 30
            spec_path.write_text(yaml.safe_dump(spec))
            if not hardware_only_edit:
                _add_fleet_version(hardware, "0.26.0")
                perf_database.restore_systems_paths(perf_database.explicit_systems_paths())
                engine["backend_version"] = "next"
        cfg = CoreRecommendationConfig.model_validate(raw)
        [candidate] = sweeper.run(recommendation_to_sweeper(cfg)).selected_candidates
        prediction = CorePredictionConfig.model_validate(candidate.prediction_config)
        blocks = prediction_to_replay_spec(prediction).backend_deployment.decode_engine_args["num_gpu_blocks"]
        capacity = candidate.config["kv_load_capacity_tokens"]
        assert capacity == blocks * _BLOCK
        assert candidate.config["concurrency"] == max(1, int(0.01 * (capacity // 392)))
        capacities.append(capacity)
    assert capacities[0] > capacities[1]


def test_deferred_capacity_prunes_zero_memory_companion_without_timing(tmp_path, synthetic_gemma_alias_data):
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    engine.update(
        backend_version="current", systems_paths=[ordinary], mode={"choices": ["aggregated", "disaggregated"]}
    )
    engine["workers"]["aggregated"] = deepcopy(engine["workers"]["prefill"])
    engine["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.001}
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(hardware)]
    raw["optimizer"].update(max_trials=1, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    assert {branch.deployment_mode for branch in enumerate_branches(config)} == {"agg"}
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["deployment_mode"] == "agg"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_deferred_aggregate_rechecks_sampled_memory_fraction(tmp_path, synthetic_gemma_alias_data):
    raw, hardware = _mixed_fixed_aggregate_request(tmp_path, "fixed")
    engine = raw["engine"]
    ordinary = _ordinary_policy(tmp_path, "0.32.0")
    aggregate = engine["workers"]["aggregated"]
    aggregate["timing"] = {"systems_paths": [str(hardware), ordinary], "estimation_mode": "op_level"}
    aggregate["kv_cache"]["capacity"] = {"memory_fraction": {"choices": [0.03002, 0.08]}}
    engine.update(mode="aggregated", workers={"aggregated": aggregate})
    engine.pop("kv_transfer")
    raw["traffic"]["source"]["input_tokens"] = 128
    raw["optimizer"].update(max_trials=1, seed=42)
    result = _planner_run(raw)
    # The optimistic 0.08 preflight fits, but seed 42 samples 0.03002:
    # 19 blocks * 16 tokens = 304, below the configured 512-token window.
    assert result.counts.infeasible == 1
    assert not result.selected_candidates
    assert any("capacity" in (record.reason or "") for record in result.candidates)

    aggregate["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    raw["traffic"]["source"]["input_tokens"] = 384
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == "0.32.0"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_afd_aggregate_multi_root_keeps_native_capacity_check(tmp_path, synthetic_alias_data):
    raw, _, _ = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    engine.update(mode="aggregated", workers={"aggregated": engine["workers"]["decode"]})
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["aggregated"]["afd"].pop(name)
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 2
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == "0.5.23"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("conflict", [False, True])
@pytest.mark.parametrize(("requested", "saved_version"), [(None, "0.5.23"), (None, "current"), ("current", "current")])
def test_afd_snapshot_companion_resolves_version_before_restore(
    tmp_path, synthetic_alias_data, conflict, requested, saved_version
):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version=saved_version)
    (hardware / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.23}}\n")
    engine = raw["engine"]
    if requested is None:
        engine.pop("backend_version")
    engine["workers"]["prefill"]["timing"].update(estimation_mode="fpm_regression", fallback_policy="deny")
    if conflict:
        for family in ("gemm", "attention", "moe"):
            source = timing / f"data/{_SYSTEM}/{family}/sglang/0.5.23"
            shutil.copytree(source, source.with_name("0.5.21"))
        (timing / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.21, previous: 0.5.23}}\n")
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    prediction["engine"]["workers"]["prefill"]["parallelism"].pop("preset")
    if conflict:
        with pytest.raises(ValueError, match="AFD pools resolve.*0.5.21.*snapshot records.*0.5.23"):
            prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    else:
        deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
        assert deployment.backend_version == "0.5.23"
        assert deployment.prefill_engine_args["timing_model"]["config"]["backend_version"] == saved_version
        actual = _replay(prediction)
        prediction["engine"]["backend_version"] = "0.5.23"
        literal = _replay(prediction)
        assert actual.metrics["completed_requests"] == literal.metrics["completed_requests"] == 8
        assert actual.metrics["mean_ttft_ms"] == literal.metrics["mean_ttft_ms"]


@pytest.mark.parametrize("failure", ["shape", "model_context"])
def test_unavailable_peer_prunes_definite_companion_failure(tmp_path, synthetic_gemma_alias_data, failure):
    from aisim.recommend import _candidate_prediction
    from aisim.sweeper.search import Sweeper
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    engine.update(
        backend_version="current", systems_paths=[ordinary], mode={"choices": ["aggregated", "disaggregated"]}
    )
    engine["workers"]["aggregated"] = deepcopy(engine["workers"]["prefill"])
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(hardware)]
    engine["workers"]["decode"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    prefill = engine["workers"]["prefill"]
    prefill["kv_cache"]["capacity"] = {"memory_fraction": 0.08 if failure == "shape" else 0.03002}
    if failure == "shape":
        prefill["parallelism"]["tensor"] = 16
        raw["optimization"]["constraints"]["max_candidate_gpus"] = 17
    else:
        engine.pop("context_length")  # Defaults to the model's 8192, not zero.
    raw["optimizer"].update(max_trials=1, seed=42)
    cfg = CoreRecommendationConfig.model_validate(raw)
    config = recommendation_to_sweeper(cfg)
    if failure == "model_context":
        # The SDK also permits omitting context_length directly. The CLI fills
        # it earlier, so exercise the validated SDK contract independently.
        config = config.model_copy(
            update={
                "search_space": SearchSpace.model_validate(config.search_space.model_dump() | {"context_length": None})
            }
        )
    assert {branch.deployment_mode for branch in enumerate_branches(config)} == {"agg"}
    [candidate] = (
        Sweeper(
            runner_factory=EngineReplayRunnerFactory(),
            show_progress=False,
            prediction_config_factory=lambda sample, spec: _candidate_prediction(
                cfg, sample, spec, adapter_sections={}
            ),
        )
        .run(config)
        .selected_candidates
    )
    assert candidate.config["deployment_mode"] == "agg"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8
    # Missing timing alone must keep the branch when the companion can fit.
    prefill["parallelism"]["tensor"] = 1
    prefill["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    engine["context_length"] = 512
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    assert {branch.deployment_mode for branch in enumerate_branches(config)} == {"agg", "disagg"}


def test_unavailable_peer_checks_each_companion_shape_once_per_search(
    tmp_path, synthetic_gemma_alias_data, monkeypatch
):
    from aisim.sweeper import kv_estimate, search_space
    from aisim_core.sdk import perf_database

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    engine.update(backend_version="current", systems_paths=[ordinary])
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(hardware)]
    engine["workers"]["decode"]["parallelism"]["tensor"] = {"choices": [1, 2, 4]}
    engine["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 5
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    actual = kv_estimate.estimate_kv_tokens
    estimates = []

    def count_estimates(shape, **kwargs):
        if isinstance(kwargs.get("backend_version"), perf_database._CompanionRelease):
            estimates.append(shape)
        return actual(shape, **kwargs)

    monkeypatch.setattr(kv_estimate, "estimate_kv_tokens", count_estimates)
    for _ in range(2):
        estimates.clear()
        [branch] = search_space.enumerate_branches(config)
        assert {pair.decode.shape.tp for pair in branch.parallel_configs} == {1, 2, 4}
        assert len(estimates) == 1


@pytest.mark.parametrize("ordinary_timing", [False, True])
def test_prediction_keeps_sized_release_during_policy_promotion(
    tmp_path, synthetic_gemma_alias_data, monkeypatch, ordinary_timing
):
    import aisim.compiler as compiler

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    engine.update(backend_version="current", systems_paths=[ordinary])
    policy = Path(ordinary) / "query_versions.yaml"
    policy.write_text("defaults: {vllm: {current: 0.26.0, previous: 0.32.0}}\n")
    for worker in engine["workers"].values():
        worker["parallelism"].pop("preset")
    engine["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    if not ordinary_timing:
        engine["workers"]["decode"]["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
    materialize = compiler.materialize_aic_num_gpu_blocks

    def promote_after_sizing(*args, **kwargs):
        result = materialize(*args, **kwargs)
        policy.write_text("defaults: {vllm: {current: 0.32.0, previous: 0.26.0}}\n")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(compiler, "materialize_aic_num_gpu_blocks", promote_after_sizing)
        if ordinary_timing:
            with pytest.raises(ValueError, match="different backend versions across roles"):
                prediction_to_replay_spec(prediction)
        else:
            spec = prediction_to_replay_spec(prediction)
            assert spec.backend_deployment.backend_version == "0.26.0"
            # Two layers * 2 KV heads * 128 dimensions * K/V * BF16 = 2048 B/token;
            # this memory budget holds 269 old-release blocks, not 19 newer blocks.
            assert spec.backend_deployment.prefill_engine_args["num_gpu_blocks"] == 269
    newer = prediction_to_replay_spec(prediction)
    assert newer.backend_deployment.backend_version == "0.32.0"
    assert newer.backend_deployment.prefill_engine_args["num_gpu_blocks"] == 19


@pytest.mark.parametrize("possible_fit", [False, True])
def test_unavailable_aggregate_capacity_precedes_one_trial_budget(tmp_path, synthetic_gemma_alias_data, possible_fit):
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    engine.update(backend_version="current", mode={"choices": ["aggregated", "disaggregated"]})
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    aggregate = deepcopy(engine["workers"]["prefill"])
    aggregate["timing"] = {
        "systems_paths": [str(hardware), ordinary],
        "estimation_mode": "fpm_interpolation",
        "fallback_policy": "deny",
    }
    aggregate["kv_cache"]["capacity"] = {"memory_fraction": 0.08 if possible_fit else 0.03002}
    engine["workers"]["aggregated"] = aggregate
    raw["optimizer"].update(max_trials=1, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    modes = {branch.deployment_mode for branch in enumerate_branches(config)}
    assert modes == ({"agg", "disagg"} if possible_fit else {"disagg"})
    if not possible_fit:
        [candidate] = _planner_run(raw).selected_candidates
        assert candidate.config["deployment_mode"] == "disagg"
        assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("resolved_capacity", [None, 1024])
@pytest.mark.parametrize("mode", ["disagg", "agg"])
def test_unavailable_peer_capacity_honors_supplied_resolver(
    tmp_path, synthetic_gemma_alias_data, resolved_capacity, mode
):
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    engine = raw["engine"]
    engine.update(backend_version="current", systems_paths=[ordinary])
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(hardware)]
    engine["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    public_role = "prefill"
    if mode == "agg":
        aggregate = engine["workers"]["prefill"]
        aggregate["timing"] = {
            "systems_paths": [str(hardware), ordinary],
            "estimation_mode": "fpm_interpolation",
            "fallback_policy": "deny",
        }
        engine.update(mode="aggregated", workers={"aggregated": aggregate})
        public_role = "aggregated"
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    calls = []

    def capacity(backend, role, shape):
        calls.append((backend, role, shape))
        return resolved_capacity if role == public_role else None

    if resolved_capacity is None:
        from aisim.sweeper.model_hw import NoViableParallelConfig

        with pytest.raises(NoViableParallelConfig):
            enumerate_branches(config, fixed_capacity_resolver=capacity)
    else:
        [branch] = enumerate_branches(config, fixed_capacity_resolver=capacity)
        assert branch.deployment_mode == mode
    assert any(role == public_role for _, role, _ in calls)


@pytest.mark.parametrize("override", [512, 1024, None])
def test_unavailable_aggregate_capacity_uses_context_override(tmp_path, synthetic_gemma_alias_data, override):
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    engine = raw["engine"]
    aggregate = engine["workers"]["prefill"]
    aggregate["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    aggregate["timing"] = {
        "systems_paths": [str(hardware), ordinary],
        "estimation_mode": "fpm_interpolation",
        "fallback_policy": "deny",
    }
    engine.update(
        mode="aggregated",
        workers={"aggregated": aggregate},
        systems_paths=[ordinary],
        backend_version="current",
        context_length=1024,
    )
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    assert config.search_space.context_length == 1024

    def branches():
        return enumerate_branches(config, max_seq_len=override, fixed_capacity_resolver=lambda *_: 768)

    if override == 512:
        [branch] = branches()
        assert branch.deployment_mode == "agg"
    else:
        with pytest.raises(NoViableParallelConfig):
            branches()


@pytest.mark.parametrize("version", [None, "current"])
def test_afd_multi_root_sdk_changes_between_trials(tmp_path, synthetic_alias_data, monkeypatch, version):
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk import perf_database

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    alternate = tmp_path / "alternate"
    shutil.copytree(timing, alternate)
    for family in ("gemm", "attention", "moe"):
        source = alternate / f"data/{_SYSTEM}/{family}/sglang/0.5.23"
        source.rename(source.with_name("0.5.21"))
    (alternate / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.21}}\n")
    engine = raw["engine"]
    engine.update(mode="aggregated", workers={"aggregated": engine["workers"]["decode"]})
    engine.pop("systems_paths")
    if version is None:
        engine.pop("backend_version")
    else:
        engine["backend_version"] = version
    worker = engine["workers"]["aggregated"]
    worker["timing"].pop("systems_paths")
    for name in ("n_a_nodes", "n_f_nodes"):
        worker["afd"].pop(name)
    raw["traffic"]["load"]["concurrency"] = {"choices": [1, 2, 4, 8]}
    raw["optimizer"].update(max_trials=4, seed=42)
    actual = ForwardPassEstimatorResolver.resolve_afd_version
    selections = []

    def resolve(resolver, sample, resolved):
        if selections:
            perf_database.set_systems_paths([str(alternate), str(hardware)])
        selected = actual(resolver, sample, resolved)
        selections.append((selected, sample["afd_selected_systems_paths"]["aggregated"]))
        return selected

    previous = perf_database.explicit_systems_paths()
    try:
        perf_database.set_systems_paths([str(timing), str(hardware)])
        monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_afd_version", resolve)
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(
            recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        )
    finally:
        perf_database.restore_systems_paths(previous)
    assert result.counts.feasible == 4, [record.reason for record in result.candidates]
    assert selections == [("0.5.23", [str(timing)])] + [("0.5.21", [str(alternate)])] * 3


@pytest.mark.parametrize("requested", [None, "current"])
@pytest.mark.parametrize("saved_system", [_SYSTEM, "unknown"])
def test_saved_alias_has_concrete_transfer_release_and_replays_export(
    tmp_path, synthetic_gemma_alias_data, requested, saved_system
):
    raw, hardware = _gemma_decode_request(tmp_path, "current", synthetic_observations=True, saved_system=saved_system)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    engine = raw["engine"]
    engine.update(context_length=512, systems_paths=[_ordinary_policy(tmp_path, "0.26.0")])
    engine["kv_transfer"]["bandwidth_gb_per_second"] = 0.05
    if requested is not None:
        engine["backend_version"] = requested
    raw["traffic"]["source"]["input_tokens"] = 384
    for worker in engine["workers"].values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == "0.32.0"
    assert candidate.config["forward_pass_estimators"]["decode"]["config"]["backend_version"] == "current"
    exported = CorePredictionConfig.model_validate(candidate.prediction_config)
    deployment = prediction_to_replay_spec(exported).backend_deployment
    # Independent byte count: two layers * K/V * eight heads * 128 * BF16.
    assert deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 8192
    assert deployment.decode_engine_args["timing_model"]["config"]["backend_version"] == "current"
    expected = deepcopy(candidate.prediction_config)
    expected["engine"]["kv_transfer"]["bytes_per_token"] = 8192
    control = _replay(expected)
    replay = _replay(exported)
    assert replay.metrics["completed_requests"] == control.metrics["completed_requests"] == 8
    assert replay.metrics["mean_ttft_ms"] == control.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    for worker in prediction["engine"]["workers"].values():
        worker["parallelism"].pop("preset")
    direct = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    assert direct.backend_version == "0.32.0"
    assert direct.prefill_engine_args["kv_transfer_bytes_per_token"] == 8192


@pytest.mark.parametrize("saved_role", ["prefill", "decode"])
@pytest.mark.parametrize("other_version", ["0.32.0", "0.30.0"])
@pytest.mark.parametrize("requested", [None, "0.32.0", "current", "next", "0.30.0"])
def test_mixed_snapshot_spellings_compare_worker_releases(
    tmp_path, synthetic_alias_data, saved_role, other_version, requested
):
    raw = _planner_request(None)
    engine = raw["engine"]
    engine["backend"] = "vllm"
    if requested is not None:
        engine["backend_version"] = requested
    for role in ("prefill", "decode"):
        folder = tmp_path / role
        folder.mkdir()
        saved = "current" if role == saved_role else other_version
        root = _hardware_policy(folder, "0.32.0" if role == saved_role else other_version)
        model = _planner(role, kinds=(role,), system=_SYSTEM, backend_version=saved, synthetic_observations=True)
        snapshot = _moved(model, folder, role, include_perf_db=False)
        engine["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [root], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
    if other_version != "0.32.0":
        with pytest.raises(ValueError, match="disagree on engine-wide settings"):
            recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        return
    if requested == "0.30.0":
        with pytest.raises(ValueError, match="engine.backend_version"):
            recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        return

    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == "0.32.0"
    assert candidate.config["forward_pass_estimators"][saved_role]["config"]["backend_version"] == "current"
    exported = CorePredictionConfig.model_validate(candidate.prediction_config)
    deployment = prediction_to_replay_spec(exported).backend_deployment
    assert deployment.backend_version == "0.32.0"
    assert getattr(deployment, f"{saved_role}_engine_args")["timing_model"]["config"]["backend_version"] == "current"
    actual = _replay(exported)
    assert actual.metrics["completed_requests"] == 8
    assert actual.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]
    prediction = {"engine": deepcopy(engine), "traffic": raw["traffic"]}
    for worker in prediction["engine"]["workers"].values():
        worker["parallelism"].pop("preset")
        worker["timing"].update(estimation_mode="fpm_regression", fallback_policy="deny")
    direct = _replay(CorePredictionConfig.model_validate(prediction))
    assert direct.metrics["completed_requests"] == 8


@pytest.mark.parametrize("drift", [None, "prefill", "decode"])
def test_snapshot_policies_agree_after_estimator_resolution(tmp_path, synthetic_alias_data, monkeypatch, drift):
    raw = _planner_request(None)
    engine = raw["engine"]
    engine.update(backend="vllm", backend_version="current")
    policies = {}
    for role in ("prefill", "decode"):
        folder = tmp_path / role
        folder.mkdir()
        root = str(shutil.copytree(synthetic_alias_data, folder / "policy"))
        policies[role] = Path(root) / "query_versions.yaml"
        model = _planner(role, kinds=(role,), system=_SYSTEM, backend_version="current", synthetic_observations=True)
        snapshot = _moved(model, folder, role, include_perf_db=False)
        engine["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [root], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
    from aisim.sweeper.search import Sweeper

    calls = []
    actual = ForwardPassEstimatorResolver.resolve_candidate

    def resolve(resolver, sample):
        calls.append(1)
        result = actual(resolver, sample)
        if drift:
            policies[drift].write_text("defaults: {vllm: {current: 0.30.0, previous: 0.32.0}}\n")
        return result

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_candidate", resolve)
    cfg = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(cfg)
    assert calls == [1]

    if drift:
        assert not result.selected_candidates
        [record] = result.candidates
        assert record.reason_category.value == "candidate_materialization", record.reason
    else:
        assert result.selected_candidates[0].metrics["completed_requests"] == 8


def test_saved_alias_compares_each_snapshot_policy(tmp_path, synthetic_alias_data):
    raw = _planner_request(None)
    engine = raw["engine"]
    engine.update(backend="vllm", backend_version="current")
    for role, version in (("prefill", "0.30.0"), ("decode", "0.32.0")):
        folder = tmp_path / role
        folder.mkdir()
        root = _hardware_policy(folder, version)
        model = _planner(role, kinds=(role,), system=_SYSTEM, backend_version="current", synthetic_observations=True)
        snapshot = _moved(model, folder, role, include_perf_db=False)
        engine["workers"][role].update(
            parallelism=deepcopy(_DECODE_SHAPE),
            timing={"systems_paths": [root], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
        )
    with pytest.raises(ValueError, match="disagree on engine-wide settings"):
        recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))


@pytest.mark.parametrize("frozen_role", ["prefill", "decode", "both", "neither"])
def test_shared_host_cache_requires_one_frozen_release(tmp_path, synthetic_alias_data, monkeypatch, frozen_role):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw = _planner_request(None)
    engine = raw["engine"]
    engine.update(backend_version="0.32.0", systems_paths=[str(synthetic_alias_data)])
    for role in ("prefill", "decode"):
        frozen = frozen_role in (role, "both")
        engine["workers"][role].update(
            parallelism={key: value for key, value in _DECODE_SHAPE.items() if key != "preset"},
            timing=_frozen_role_controls(tmp_path, role) if frozen else {"estimation_mode": "op_level"},
            kv_cache={
                "block_size": _BLOCK,
                "capacity": {"type": "fixed", "blocks": 1024},
                "bytes_per_token": 2048,
                "host_offload": {"num_host_blocks": 1024, "scope": "cluster_shared"},
            },
        )
    prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
    spec = prediction_to_replay_spec(prediction)
    deployment = spec.backend_deployment
    # Direct ReplaySpec callers can supply unresolved aliases. The standalone
    # forests have no operation roots, even when the other role has one.
    for role in ("prefill", "decode"):
        if frozen_role in (role, "both"):
            getattr(deployment, f"{role}_engine_args")["timing_model"]["config"]["systems_paths"] = []
    _switch_to_empty_cache(tmp_path, monkeypatch)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
        for args in (deployment.prefill_engine_args, deployment.decode_engine_args):
            args["timing_model"]["config"]["backend_version"] = "current"
        aliased = replace(spec, backend_deployment=replace(deployment, backend_version="current"))
        # A rootless frozen worker and an ordinary worker can agree on
        # current. Two rootless forests on different systems need not agree.
        assert runner.run(aliased).metrics["completed_requests"] == 8
        if frozen_role != "neither":
            frozen_args = deployment.prefill_engine_args if frozen_role == "prefill" else deployment.decode_engine_args
            frozen_args["aic_system"] = "a100_sxm"
            frozen_args["timing_model"]["config"]["system"] = "a100_sxm"
        else:
            args = deployment.prefill_engine_args["timing_model"]["config"]
            other = _hardware_policy(tmp_path, "0.30.0")
            shutil.copytree(Path(synthetic_alias_data) / "data", Path(other) / "data")
            args["systems_paths"] = [other]
        with pytest.raises(ValueError, match="split replay requires one concrete backend_version"):
            _materialize_engine_execution_spec(aliased, trace_block_size=_BLOCK, record_per_request=False)
    finally:
        runner.close()


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("companion_timing", ["fixed", "polynomial"])
@pytest.mark.parametrize(
    ("saved", "deployment", "timing_version", "fixed_blocks", "unlisted_release", "kv_load"),
    [
        ("0.32.0", {}, {"backend_version": "0.32.0"}, False, False, False),
        ("0.32.0", {"backend_version": None}, {}, True, False, False),
        ("0.32.0", {"backend_version": "current"}, {"backend_version": None}, True, False, False),
        ("0.32.0", {"backend_version": "0.32.0"}, {"backend_version": None}, False, False, False),
        ("0.32.0", {"backend_version": "0.32.0"}, {}, True, False, False),
        ("current", {}, {"backend_version": "current"}, False, False, False),
        ("current", {}, {"backend_version": None}, True, False, False),
        ("0.32.0", {"backend_version": "current"}, {"backend_version": "0.32.0"}, True, True, False),
        ("0.32.0", {"backend_version": "current"}, {"backend_version": "0.32.0"}, False, True, False),
        ("current", {"backend_version": "0.32.0"}, {"backend_version": "current"}, False, True, True),
        ("current", {"backend_version": "0.32.0"}, {"backend_version": "current"}, True, True, True),
        ("current", {}, {"backend_version": "current"}, False, False, True),
    ],
)
def test_external_snapshot_enumeration_sizes_both_orientations(
    tmp_path,
    synthetic_alias_data,
    role,
    companion_timing,
    saved,
    deployment,
    timing_version,
    fixed_blocks,
    unlisted_release,
    kv_load,
    monkeypatch,
):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.kv_estimate import resolve_backend_version
    from aisim.sweeper.search import Sweeper
    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.sdk.memory import KVCacheEstimator
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    # The deployment catalog differs from the external worker's policy.
    roots = [str(synthetic_alias_data)]
    _add_fleet_version(roots[0], "0.35.0")
    (synthetic_alias_data / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.35.0, previous: 0.32.0}}\n")
    assert resolve_backend_version(_SYSTEM, "vllm", systems_paths=roots) == "0.35.0"
    policy = _hardware_policy(tmp_path, "0.32.0")
    if unlisted_release:
        # Snapshot memory is valid even when its fixed/polynomial companion's
        # timing catalog does not admit the saved release.
        (synthetic_alias_data / "query_versions.yaml").write_text(
            "defaults: {vllm: {current: 0.35.0, previous: 0.30.0}}\n"
        )
        _add_fleet_version(policy, "0.32.0")
    fitted = _planner(
        role,
        kinds=(role,),
        system=_SYSTEM,
        backend_version=saved,
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
    )
    timing = _snapshot_config(_moved(fitted, tmp_path, role, include_perf_db=False))
    timing.pop("backend_version")
    timing.update(timing_version, systems_paths=[policy])
    companion = "decode" if role == "prefill" else "prefill"
    config = SmartSearchConfig(
        search_space={
            "model_name": _MODEL,
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            **deployment,
            "deployment_mode": ["disagg"],
            "gpu_budget": 2,
            "systems_paths": roots,
            f"{role}_timing_model": {"type": "external", "provider": "aic", "config": timing},
            f"{companion}_timing_model": {"type": companion_timing, "prefill_ms": 1.0, "decode_ms": 1.0},
            **({f"{role}_num_gpu_blocks": 1024} if fixed_blocks else {}),
            "prefill_block_size": _BLOCK,
            "decode_block_size": _BLOCK,
            "parallel_configs": [{"prefill": {"tp": 1}, "decode": {"tp": 1}}],
        },
        workload={
            "isl": 128,
            "osl": 16,
            "request_count": 8,
            **({"kv_load_ratio": 0.001} if kv_load else {"concurrency": 1}),
        },
        sweep={"max_trials": 1, "seed": 42},
    )
    versions = []
    capacity_roots = set()
    build = KVCacheEstimator.from_request

    def record(cls, model, system, backend, backend_version=None, **kwargs):
        versions.append(backend_version)
        capacity_roots.add(tuple(kwargs["systems_path"]))
        return build(model, system, backend, backend_version=backend_version, **kwargs)

    monkeypatch.setattr(KVCacheEstimator, "from_request", classmethod(record))
    [branch] = enumerate_branches(config)
    assert len(branch.parallel_configs) == 1
    assert set(versions) == {"0.32.0"}
    if not fixed_blocks:
        # Only the companion estimates capacity. The snapshot supplies its own recorded pool.
        assert capacity_roots == {tuple(roots)}
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["backend_version"] == "0.32.0"
    assert candidate.metrics["completed_requests"] == 8
    assert getattr(config.search_space, f"{role}_timing_model")["config"]["backend_version"] == saved
    assert set(versions) == {"0.32.0"}
    if kv_load:
        assert candidate.config[f"{role}_kv_capacity_tokens"] == 1024 * _BLOCK
        if role == "decode":
            assert candidate.config["kv_load_capacity_tokens"] == 16384
            assert candidate.config["kv_load_concurrency_capacity"] == 16384 // (128 + 16 // 2)
            assert candidate.config["concurrency"] == 1
    if unlisted_release:
        from aisim_core.sdk.perf_database import UnlistedQueryVersionError

        # Capacity admission for the custom companion cannot admit an ordinary
        # estimator at the same unlisted literal, including after cache reuse.
        with pytest.raises(UnlistedQueryVersionError, match="0.32.0"):
            KVCacheEstimator.from_request(
                _MODEL,
                _SYSTEM,
                "vllm",
                backend_version="0.32.0",
                systems_path=roots,
                max_num_tokens=512,
                max_batch_size=4,
            )
    if deployment.get("backend_version") == "current":
        # Ordinary timing must still resolve its own policy, even if it can
        # also run the external snapshot's concrete release.
        ordinary = config.model_copy(deep=True)
        setattr(ordinary.search_space, f"{companion}_timing_model", None)
        setattr(ordinary.search_space, f"{companion}_num_gpu_blocks", 1024)
        (synthetic_alias_data / "query_versions.yaml").write_text(
            "defaults: {vllm: {current: 0.30.0, previous: 0.32.0}}\n"
        )
        assert ordinary.search_space.for_deployment_mode("disagg").requested_backend_version("vllm") == "current"
        (Path(policy) / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.30.0}}\n")
        with pytest.raises(ValueError, match=f"current.*0.30.0.*{role}.*0.32.0"):
            enumerate_branches(config)


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize(
    ("saved", "snapshot_system", "roots_mode"),
    [
        ("0.32.0", _SYSTEM, "empty"),
        ("current", _SYSTEM, "empty"),
        ("current", "unknown", "explicit"),
    ],
)
def test_external_snapshot_replays_with_deployed_roots_and_hardware(
    tmp_path, synthetic_alias_data, monkeypatch, role, saved, snapshot_system, roots_mode
):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search import Sweeper
    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    fitted = _planner(
        role,
        kinds=(role,),
        system=snapshot_system,
        backend_version=saved,
        tp=1,
        pp=1,
        attention_dp=1,
        # Exercise whole-block rounding in both replay and load resolution.
        deployment_limits={**_LIMITS, "max_kv_tokens": 16391},
        synthetic_observations=True,
    )
    timing = _snapshot_config(_moved(fitted, tmp_path, role, include_perf_db=False))
    timing["systems_paths"] = [] if roots_mode == "empty" else [str(synthetic_alias_data)]
    companion = "decode" if role == "prefill" else "prefill"
    config = SmartSearchConfig(
        search_space={
            "model_name": _MODEL,
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            "backend_version": "0.32.0",
            "deployment_mode": ["disagg"],
            "gpu_budget": 2,
            "systems_paths": [str(synthetic_alias_data)],
            f"{role}_timing_model": {"type": "external", "provider": "aic", "config": timing},
            f"{companion}_timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            **({f"{role}_num_gpu_blocks": 1024} if snapshot_system == "unknown" else {}),
            "prefill_block_size": _BLOCK,
            "decode_block_size": _BLOCK,
            "parallel_configs": [{"prefill": {"tp": 1}, "decode": {"tp": 1}}],
        },
        workload={"isl": 128, "osl": 16, "request_count": 8, "kv_load_ratio": 0.001},
        sweep={"max_trials": 1, "seed": 42},
    )
    _switch_to_empty_cache(tmp_path, monkeypatch)
    assert len(enumerate_branches(config)) == 1
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    assert candidate.config[f"{role}_kv_capacity_tokens"] == 16384
    if role == "decode":
        assert candidate.config["concurrency"] == 1
    # Physical deployment context must not rewrite the snapshot identity.
    assert getattr(config.search_space, f"{role}_timing_model")["config"]["system"] == snapshot_system
    assert getattr(config.search_space, f"{role}_timing_model")["config"]["backend_version"] == saved


def test_external_frozen_workers_keep_rootless_alias(tmp_path, synthetic_alias_data, monkeypatch):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search import Sweeper

    workers = {}
    for role in ("prefill", "decode"):
        timing = ForwardPassPerfModelConfig(
            model=_MODEL,
            system=_SYSTEM,
            backend="vllm",
            backend_version="current",
            worker_type=role,
            tp=1,
            pp=1,
            attention_dp=1,
            kv_block_size=_BLOCK,
            **_frozen_role_controls(tmp_path, role),
        ).to_dict(resolve_systems_paths=False)
        workers[f"{role}_timing_model"] = {"type": "external", "provider": "aic", "config": timing}
    # The search needs the hardware definition. The two standalone forests
    # have explicit pools and no timing dataset or state snapshot to restore.
    _switch_to_empty_cache(tmp_path, monkeypatch)
    config = SmartSearchConfig(
        search_space={
            "model_name": _MODEL,
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            "backend_version": "current",
            "deployment_mode": ["disagg"],
            "gpu_budget": 2,
            "systems_paths": [_hardware_policy(tmp_path, "0.32.0")],
            "prefill_num_gpu_blocks": 1024,
            "decode_num_gpu_blocks": 1024,
            "prefill_block_size": _BLOCK,
            "decode_block_size": _BLOCK,
            "parallel_configs": [{"prefill": {"tp": 1}, "decode": {"tp": 1}}],
            **workers,
        },
        workload={"isl": 128, "osl": 16, "request_count": 8, "concurrency": 1},
        sweep={"max_trials": 1, "seed": 42},
    )
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["backend_version"] == "current"
    assert candidate.metrics["completed_requests"] == 8


@pytest.mark.parametrize("timing", [{}, {"config": None}, {"config": ["bad"]}, {"config": {}}])
@pytest.mark.parametrize("blocks", [None, 1024])
def test_external_aic_invalid_timing_config(synthetic_alias_data, timing, blocks):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search import Sweeper
    from aisim.sweeper.search_space import enumerate_branches

    config = SmartSearchConfig(
        search_space={
            "model_name": _MODEL,
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            "backend_version": "current",
            "deployment_mode": ["disagg"],
            "gpu_budget": 2,
            "systems_paths": [str(synthetic_alias_data)],
            "prefill_timing_model": {"type": "external", "provider": "aic", **timing},
            "decode_timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            "prefill_num_gpu_blocks": blocks,
            "decode_num_gpu_blocks": blocks,
            "prefill_block_size": _BLOCK,
            "decode_block_size": _BLOCK,
            "parallel_configs": [{"prefill": {"tp": 1}, "decode": {"tp": 1}}],
        },
        workload={"isl": 128, "osl": 16, "request_count": 8, "concurrency": 1},
        sweep={"max_trials": 1, "seed": 42},
    )
    assert len(enumerate_branches(config)) == 1
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 0
    [candidate] = result.candidates
    expected = "missing field `model`" if timing == {"config": {}} else "external AIC timing config must be a mapping"
    assert expected in candidate.reason


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("kind", ["snapshot", "op_level", "frozen"])
@pytest.mark.parametrize("requested", ["current", "0.32.0"])
def test_external_aic_selects_release_before_fixed_peer(tmp_path, synthetic_alias_data, role, kind, requested):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search import Sweeper
    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    peer = "decode" if role == "prefill" else "prefill"
    roots = [str(synthetic_alias_data)]
    policy = _hardware_policy(tmp_path, "0.32.0")
    (synthetic_alias_data / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.30.0, previous: 0.32.0}}\n")
    if kind == "snapshot":
        fitted = _planner(
            role,
            kinds=(role,),
            system=_SYSTEM,
            backend_version="0.32.0",
            tp=1,
            pp=1,
            attention_dp=1,
            synthetic_observations=True,
            deployment_limits={**_LIMITS, "max_kv_tokens": 16391},
        )
        timing = _snapshot_config(_moved(fitted, tmp_path, role, include_perf_db=False))
        # No operation tables at the fitted release in this worker's root.
        _add_fleet_version(policy, "0.35.0")
        slots = "current: 0.32.0, previous: 0.35.0" if requested == "current" else "current: 0.35.0"
        (Path(policy) / "query_versions.yaml").write_text(f"defaults: {{vllm: {{{slots}}}}}\n")
    else:
        for family in ("gemm", "attention"):
            shutil.copytree(
                synthetic_alias_data / f"data/{_SYSTEM}/{family}", Path(policy) / f"data/{_SYSTEM}/{family}"
            )
        timing = ForwardPassPerfModelConfig(
            model=_MODEL,
            system=_SYSTEM,
            backend="vllm",
            backend_version="current",
            worker_type=role,
            tp=1,
            pp=1,
            attention_dp=1,
            kv_block_size=_BLOCK,
            **(_frozen_role_controls(tmp_path, role) if kind == "frozen" else {"estimation_mode": "op_level"}),
        ).to_dict(resolve_systems_paths=False)
    timing["systems_paths"] = [policy]
    config = SmartSearchConfig(
        search_space={
            "model_name": _MODEL,
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            "backend_version": requested,
            "deployment_mode": ["disagg"],
            "gpu_budget": 2,
            "systems_paths": roots,
            f"{role}_timing_model": {"type": "external", "provider": "aic", "config": timing},
            f"{peer}_timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            **({f"{role}_num_gpu_blocks": 1024} if kind != "snapshot" else {}),
            "prefill_block_size": _BLOCK,
            "decode_block_size": _BLOCK,
            "parallel_configs": [{"prefill": {"tp": 1}, "decode": {"tp": 1}}],
        },
        workload={"isl": 128, "osl": 16, "request_count": 8, "kv_load_ratio": 0.001},
        sweep={"max_trials": 1, "seed": 42},
    )
    assert len(enumerate_branches(config)) == 1
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["backend_version"] == "0.32.0"
    assert candidate.metrics["completed_requests"] == 8
    if kind == "snapshot":
        # The 7 trailing tokens cannot form another 16-token scheduler block.
        assert candidate.config[f"{role}_kv_capacity_tokens"] == 16384
    if requested == "current":
        conflict = config.model_copy(deep=True)
        conflict.search_space.backend_version = "0.30.0"
        rejected = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(conflict)
        assert rejected.counts.feasible == 0
        assert any("conflicts with requested" in (record.reason or "") for record in rejected.candidates)


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("peer_kind", ["frozen", "ordinary"])
def test_snapshot_inherited_alias_reaches_peer_and_replay(tmp_path, synthetic_alias_data, role, peer_kind):
    saved = "current" if peer_kind == "ordinary" else "0.32.0"
    version = "0.30.0" if peer_kind == "ordinary" else "0.32.0"
    fitted = _planner(
        role,
        kinds=(role,),
        system=_SYSTEM,
        backend_version=saved,
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
    )
    snapshot = _moved(fitted, tmp_path, role, include_perf_db=False)
    raw = _planner_request(None)
    engine = raw["engine"]
    engine["systems_paths"] = [str(synthetic_alias_data)]
    engine.pop("backend_version", None)
    if peer_kind == "frozen":
        engine["backend_version"] = "current"
    for worker_role, worker in engine["workers"].items():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
        if worker_role == role:
            worker["timing"] = {
                "estimation_mode": "fpm_regression",
                "fallback_policy": "deny",
                "systems_paths": [_hardware_policy(tmp_path, version)],
                "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
            }
        elif peer_kind == "frozen":
            worker["timing"] = _frozen_role_controls(tmp_path, worker_role)
        else:
            worker["timing"] = {"estimation_mode": "op_level", "systems_paths": [str(synthetic_alias_data)]}
    if peer_kind == "frozen":
        peer = "decode" if role == "prefill" else "prefill"
        engine["workers"][peer]["timing"]["systems_paths"] = engine["workers"][role]["timing"]["systems_paths"]
    prediction_engine = deepcopy(engine)
    for worker in prediction_engine["workers"].values():
        worker["parallelism"].pop("preset", None)
    prediction = CorePredictionConfig.model_validate({"engine": prediction_engine, "traffic": raw["traffic"]})
    assert _replay(prediction).metrics["completed_requests"] == 8
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == version
    assert candidate.metrics["completed_requests"] == 8
    assert candidate.config["forward_pass_estimators"][role]["config"]["backend_version"] == saved
    if peer_kind == "ordinary":
        engine["backend_version"] = "current"
        explicit = _planner_run(raw)
        assert explicit.counts.feasible == 0
        assert any("inconsistent backend versions" in (record.reason or "") for record in explicit.candidates)


@pytest.mark.parametrize("block_size", [True, [True], [0, 1], [1, -23], [], "1", ["1"]])
def test_snapshot_block_size_validates_original_domain(tmp_path, block_size):
    fitted = _planner(
        "decode",
        kinds=("decode",),
        backend="sglang",
        kv_block_size=1,
        synthetic_observations=True,
        tp=1,
        pp=1,
        attention_dp=1,
    )
    snapshot = _moved(fitted, tmp_path, "decode-blocks", include_perf_db=False)
    fields = {
        "model_name": _MODEL,
        "hardware_sku": _SYSTEM,
        "backend": ["sglang"],
        "deployment_mode": ["disagg"],
        "gpu_budget": 2,
        "role_estimator_controls": {"decode": {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}},
    }
    assert SearchSpace(**fields, decode_block_size=[1, 16]).decode_block_size == 1
    with pytest.raises(ValidationError):
        SearchSpace(**fields, decode_block_size=block_size)


def test_saved_alias_and_literal_share_host_cache_layout(tmp_path, synthetic_alias_data):
    from aisim.runner import _materialize_engine_role

    raw = _planner_request(None)
    engine = raw["engine"]
    engine.update(backend="vllm", backend_version="0.32.0", systems_paths=[str(synthetic_alias_data)])
    for role, version in (("prefill", "current"), ("decode", "0.32.0")):
        model = _planner(role, kinds=(role,), system=_SYSTEM, backend_version=version, synthetic_observations=True)
        snapshot = _moved(model, tmp_path, role, include_perf_db=False)
        engine["workers"][role].update(
            parallelism={key: value for key, value in _DECODE_SHAPE.items() if key != "preset"},
            timing={
                "estimation_mode": "fpm_regression",
                "fallback_policy": "deny",
                "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
            },
            kv_cache={
                "block_size": _BLOCK,
                "capacity": {"type": "fixed", "blocks": 1024},
                "bytes_per_token": 2048,
                "host_offload": {"num_host_blocks": 1024, "scope": "cluster_shared"},
            },
        )
    prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
    deployment = prediction_to_replay_spec(prediction).backend_deployment
    layouts = []
    for role in ("prefill", "decode"):
        rank = _materialize_engine_role(
            "vllm", "0.32.0", deployment.parallel_config, getattr(deployment, f"{role}_engine_args"), role
        )["rank"]
        layouts.append(rank["native_host_offload"]["kv_layout_id"])
        assert json.loads(layouts[-1])["backend_version"] == "0.32.0"
    assert layouts[0] == layouts[1]
    unversioned = _materialize_engine_role(
        "vllm", "", deployment.parallel_config, deployment.prefill_engine_args, "prefill"
    )["rank"]
    assert json.loads(unversioned["native_host_offload"]["kv_layout_id"])["backend_version"] == "current"
    assert _replay(prediction).metrics["completed_requests"] == 8


@pytest.mark.parametrize("ordinary_role", ["prefill", "decode"])
@pytest.mark.parametrize("possible_fit", [False, True])
def test_unavailable_split_checks_ordinary_capacity_before_trial_budget(
    tmp_path, synthetic_gemma_alias_data, ordinary_role, possible_fit
):
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    engine = raw["engine"]
    engine.update(mode={"choices": ["aggregated", "disaggregated"]})
    workers = engine["workers"]
    workers["aggregated"] = deepcopy(workers["prefill"])
    workers["decode"]["timing"].update(estimation_mode="fpm_interpolation", fallback_policy="deny")
    workers["decode"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08 if possible_fit else 0.03002}
    if ordinary_role == "prefill":
        workers["prefill"], workers["decode"] = workers["decode"], workers["prefill"]
    raw["optimizer"].update(max_trials=1, seed=42)
    for version in ("current", "0.32.0"):
        engine["backend_version"] = version
        config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        modes = {branch.deployment_mode for branch in enumerate_branches(config)}
        # At 0.03002 the ordinary worker holds 19 * 16 = 304 tokens, below
        # the 512-token context, even though its fixed companion can fit.
        assert modes == ({"agg", "disagg"} if possible_fit else {"agg"})
        if not possible_fit:
            [candidate] = _planner_run(raw).selected_candidates
            assert candidate.config["deployment_mode"] == "agg"
            assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize(
    ("version", "search_pin", "fleet"),
    [
        ("current", False, False),
        ("current", True, False),
        ("0.32.0", False, False),
        ("0.32.0", True, False),
        (None, False, True),
        (None, False, False),
    ],
)
@pytest.mark.parametrize("fits", [False, True])
def test_unavailable_external_worker_capacity_filters_split(
    tmp_path, synthetic_gemma_alias_data, version, search_pin, fleet, fits
):
    from aisim.sweeper.search import Sweeper
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    if fleet:
        # GEMM alone identifies a release for sizing but cannot supply timing.
        _add_fleet_version(hardware, "0.32.0")
    engine = raw["engine"]
    engine.update(mode={"choices": ["aggregated", "disaggregated"]}, systems_paths=[ordinary])
    workers = engine["workers"]
    workers["aggregated"] = deepcopy(workers["prefill"])
    workers["decode"]["timing"] = {}
    workers["decode"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08 if fits else 0.03002}
    raw["optimizer"].update(max_trials=1, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    fields = config.search_space.model_dump()
    fields["backend_version"] = version if search_pin else None
    fields["role_estimator_controls"].pop("decode", None)
    timing = _external_op_config([str(hardware)], model=engine["model"], worker_type="decode", backend_version=version)
    fields["decode_timing_model"] = {"type": "external", "provider": "aic", "config": timing}
    config.search_space = SearchSpace.model_validate(fields)
    modes = {b.deployment_mode for b in enumerate_branches(config)}
    if version is None and not fleet:
        # Without a pin or discoverable release, a bound cannot rule out the split.
        assert modes == {"agg", "disagg"}
        return
    # The unavailable estimator cannot claim the one-trial budget when its
    # own release can hold only 304 of the required 512 tokens.
    if not fits:
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
        assert result.counts.feasible == 1, [c.reason for c in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.config["deployment_mode"] == "agg"
        assert candidate.metrics["completed_requests"] == 8
    assert modes == ({"agg", "disagg"} if fits else {"agg"})


@pytest.mark.parametrize("release,blocks", [("0.32.0", 19), ("0.26.0", 269)])
@pytest.mark.parametrize(("snapshot_role", "transfer"), [("prefill", False), ("decode", False), ("prefill", True)])
@pytest.mark.parametrize("saved_alias", [False, True])
def test_saved_alias_capacity_uses_snapshot_policy(
    tmp_path, synthetic_gemma_alias_data, release, blocks, snapshot_role, transfer, saved_alias
):
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search_space import enumerate_branches

    saved_version = "current" if saved_alias else release
    raw, hardware = _gemma_decode_request(tmp_path, saved_version, synthetic_observations=True)
    (hardware / "query_versions.yaml").write_text(f"defaults: {{vllm: {{current: {release}}}}}\n")
    other = "0.26.0" if release == "0.32.0" else "0.32.0"
    peer = _ordinary_policy(tmp_path, other)
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=512, systems_paths=[str(peer)])
    if not transfer:
        engine.pop("kv_transfer")
    raw["traffic"]["source"]["input_tokens"] = 384
    workers = engine["workers"]
    for worker in workers.values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"memory_fraction": 0.03002}}
    if snapshot_role == "prefill":
        fitted = _planner(
            "prefill",
            kinds=("prefill",),
            model=engine["model"],
            system=_SYSTEM,
            backend_version=saved_version,
            tp=1,
            pp=1,
            attention_dp=1,
            synthetic_observations=True,
        )
        snapshot = _moved(fitted, tmp_path, "prefill", include_perf_db=False)
        workers["prefill"]["timing"] = {
            "systems_paths": [str(hardware)],
            "estimation_mode": "fpm_regression",
            "fallback_policy": "deny",
            "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
        }
        workers["decode"]["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    workers[snapshot_role]["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 1024}
    companion_role = "decode" if snapshot_role == "prefill" else "prefill"
    config = CoreRecommendationConfig.model_validate(raw)
    prediction_engine = deepcopy(engine)
    for worker in prediction_engine["workers"].values():
        worker["parallelism"].pop("preset")
    prediction = CorePredictionConfig.model_validate({"engine": prediction_engine, "traffic": raw["traffic"]})
    deployment = prediction_to_replay_spec(prediction).backend_deployment
    assert deployment.backend_version == release
    if transfer:
        # Two layers * K/V * (eight or two) heads * 128 dimensions * BF16.
        assert deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == (8192 if release == "0.32.0" else 2048)
    snapshot_config = getattr(deployment, f"{snapshot_role}_engine_args")["timing_model"]["config"]
    assert snapshot_config["backend_version"] == saved_version
    assert getattr(deployment, f"{companion_role}_engine_args")["num_gpu_blocks"] == blocks
    if blocks * _BLOCK < 512:
        with pytest.raises(NoViableParallelConfig):
            enumerate_branches(recommendation_to_sweeper(config))
    else:
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.config["backend_version"] == release
        replay = _replay(candidate.prediction_config)
        assert replay.metrics["completed_requests"] == candidate.metrics["completed_requests"] == 8
        assert replay.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]


@pytest.mark.parametrize("larger_decode", [False, True])
def test_unavailable_split_keeps_capacity_roots_per_ordinary_role(tmp_path, synthetic_gemma_alias_data, larger_decode):
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    engine = raw["engine"]
    engine.update(backend_version="current", mode={"choices": ["aggregated", "disaggregated"]})
    workers = engine["workers"]
    workers["aggregated"] = deepcopy(workers["prefill"])
    prefill_roots = []
    for index in range(2):
        root = tmp_path / f"prefill-{index}"
        shutil.copytree(hardware, root)
        prefill_roots.append(str(root))
    workers["prefill"]["timing"] = {"systems_paths": prefill_roots, "estimation_mode": "op_level"}
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    workers["decode"]["timing"].update(
        systems_paths=[ordinary], estimation_mode="fpm_interpolation", fallback_policy="deny"
    )
    workers["decode"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    if larger_decode:
        path = Path(ordinary) / f"{_SYSTEM}.yaml"
        spec = yaml.safe_load(path.read_text())
        original_capacity = spec["gpu"]["mem_capacity"]
        spec["gpu"]["mem_capacity"] += 1 << 30
        # The ordinary profile is linked to the composed systems directory.
        if path.is_symlink():
            path.unlink()
        path.write_text(yaml.safe_dump(spec))
        default_spec = Path(default_systems_path()) / path.name
        assert yaml.safe_load(default_spec.read_text())["gpu"]["mem_capacity"] == original_capacity
    raw["optimizer"].update(max_trials=1, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    assert {branch.deployment_mode for branch in enumerate_branches(config)} == {"agg"}
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["deployment_mode"] == "agg"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("surface", ["predict", "sdk", "external", "external_offline"])
@pytest.mark.parametrize("requested", [None, "current"])
@pytest.mark.parametrize("swap_pools", [False, True], ids=["companion_only", "swap"])
def test_afd_policy_revision_includes_ordinary_companion(
    tmp_path, synthetic_alias_data, monkeypatch, surface, requested, swap_pools
):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    pools = tmp_path / "pools"
    shutil.copytree(timing, pools)
    for root in (timing, pools):
        for family in ("gemm", "attention", "moe"):
            source = root / f"data/{_SYSTEM}/{family}/sglang/0.5.23"
            shutil.copytree(source, source.with_name("0.5.25"))
    engine = raw["engine"]
    if requested is None:
        engine.pop("backend_version")
    engine["workers"]["prefill"]["timing"] = {
        "estimation_mode": "op_level",
        "systems_paths": [str(hardware), str(timing)],
    }
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(hardware), str(pools)]
    if surface != "predict":
        for name in ("n_a_nodes", "n_f_nodes"):
            engine["workers"]["decode"]["afd"].pop(name)
        [candidate] = _planner_run(raw).selected_candidates
        space = _space(raw)
        sample = deepcopy(candidate.config)
        if surface.startswith("external"):
            # The external worker owns its policy independently of the
            # deployment root and of the role-control spelling.
            fields = space.model_dump()
            fields["role_estimator_controls"].pop("prefill")
            config = _external_op_config(
                [str(timing)], model=engine["model"], backend="sglang", backend_version=requested, kv_block_size=1
            )
            fields["prefill_timing_model"] = {"type": "external", "provider": "aic", "config": config}
            if surface == "external_offline":
                fields["systems_paths"] = None
                _switch_to_empty_cache(tmp_path, monkeypatch)
            space = SearchSpace.model_validate(fields)
            sample["prefill_timing_model"] = space.prefill_timing_model
        resolver = ForwardPassEstimatorResolver(space)
    else:
        engine["workers"]["prefill"]["parallelism"].pop("preset")
        prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})

    def publish(root, version):
        path = root / "query_versions.yaml"
        replacement = root / "policy-replacement"
        replacement.write_text(f"defaults: {{sglang: {{current: {version}, previous: 0.5.21}}}}\n")
        replacement.replace(path)

    publish(timing, "0.5.23")
    publish(pools, "0.5.25" if swap_pools else "0.5.23")
    native = RustForwardPassPerfModel.best_available
    selections = []

    def promote_after_companion(request):
        model = native(request)
        fields = request if isinstance(request, dict) else vars(request)
        if fields.get("worker_type") == "prefill" and fields.get("afd_pool_role") is None and not selections:
            selections.append(model.diagnostics()["provenance"]["config"]["backend_version"])
            publish(timing, "0.5.25")
            if swap_pools:
                publish(pools, "0.5.23")
        return model

    if surface.startswith("external"):
        # Mutate between resolver phases. The prefill's release has already
        # been validated, so comparing the two selected literals is too late.
        resolved = resolver.resolve_candidate(sample)
        assert resolved["prefill"].backend_version == "0.5.23"
        publish(timing, "0.5.25")
        if swap_pools:
            publish(pools, "0.5.23")
        with pytest.raises(ValueError, match="policy changed while resolving AFD"):
            resolver.resolve_afd_version(sample, resolved)
        return

    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", staticmethod(promote_after_companion))
    with pytest.raises(ValueError, match="policy changed while resolving AFD"):
        if surface == "predict":
            prediction_to_replay_spec(prediction)
        else:
            resolved = resolver.resolve_candidate(sample)
            resolver.resolve_afd_version(sample, resolved)
    assert selections == ["0.5.23"]


@pytest.mark.parametrize("mode", ["agg", "disagg"])
@pytest.mark.parametrize("block_domain", [64, {"choices": [16, 64]}, {"range": {"min": 16, "max": 64, "scale": "log"}}])
def test_deferred_capacity_counts_whole_blocks(tmp_path, synthetic_gemma_alias_data, mode, block_domain):
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=300)
    role = "decode"
    if mode == "agg":
        aggregate = engine["workers"]["decode"]
        engine.update(mode="aggregated", workers={"aggregated": aggregate})
        role = "aggregated"
    worker = engine["workers"][role]
    worker["kv_cache"] = {"block_size": block_domain, "capacity": {"memory_fraction": 0.03002}}
    worker["scheduler"]["max_batched_tokens"] = {"choices": [8192, 16384]}
    raw["traffic"]["source"].update(input_tokens=270, output_tokens=16)
    raw["optimizer"].update(max_trials=12, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    # Raw capacity at 8192 is 308: four 64-token pages cannot hold the
    # 300-token context; nineteen 16-token pages can. At 16384 neither fits.
    if block_domain == 64:
        with pytest.raises(NoViableParallelConfig):
            enumerate_branches(config)
        return
    assert enumerate_branches(config)
    result = _planner_run(raw)
    assert result.counts.infeasible > 0
    assert result.selected_candidates, [record.reason for record in result.candidates]
    for candidate in result.selected_candidates:
        size = candidate.config[f"{mode if mode == 'agg' else 'decode'}_block_size"]
        assert 308 // size * size > 300
        assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("unavailable_role", ["agg", "decode"])
def test_empty_unused_root_keeps_capacity_pruning(tmp_path, synthetic_gemma_alias_data, unavailable_role):
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    engine = raw["engine"]
    engine.update(backend_version="current", mode={"choices": ["aggregated", "disaggregated"]})
    workers = engine["workers"]
    workers["aggregated"] = deepcopy(workers["prefill"])
    role = "aggregated" if unavailable_role == "agg" else unavailable_role
    empty = tmp_path / "empty-unused-root"
    empty.mkdir()
    workers[role]["timing"] = {
        "systems_paths": [str(hardware), ordinary, str(empty)],
        "estimation_mode": "fpm_interpolation",
        "fallback_policy": "deny",
    }
    workers[role]["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    raw["optimizer"].update(max_trials=1, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    expected = "disagg" if unavailable_role == "agg" else "agg"
    assert {branch.deployment_mode for branch in enumerate_branches(config)} == {expected}
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["deployment_mode"] == expected
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("timing_available", [False, True])
def test_deferred_explicit_pool_honors_sdk_capacity_resolver(tmp_path, synthetic_gemma_alias_data, timing_available):
    from aisim.sweeper.search import Sweeper

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    engine = raw["engine"]
    engine.update(backend_version="current", mode={"choices": ["aggregated", "disaggregated"]})
    workers = engine["workers"]
    workers["aggregated"] = deepcopy(workers["prefill"])
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    if not timing_available:
        workers["decode"]["timing"].update(estimation_mode="fpm_interpolation", fallback_policy="deny")
    raw["optimizer"].update(max_trials=1, seed=42)
    calls = []

    def capacity(backend, role, shape):
        calls.append(role)
        return 128 if role == "decode" else None

    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    result = Sweeper(
        runner_factory=EngineReplayRunnerFactory(), fixed_capacity_resolver=capacity, show_progress=False
    ).run(config)
    assert "decode" in calls
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    assert result.selected_candidates[0].config["deployment_mode"] == "agg"


@pytest.mark.parametrize("domain", ["choices", "range", "blocks", "scheduler", "scheduler_range"])
@pytest.mark.parametrize("fits", [False, True])
def test_aggregate_rechecks_sampled_capacity(tmp_path, synthetic_gemma_alias_data, domain, fits):
    from aisim.sweeper.search import Sweeper, make_branch_sampler

    raw, _, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    worker = engine["workers"]["decode"]
    worker["timing"] = {}
    choice = 0.08 if fits else 0.03002
    key = "agg_gpu_memory_utilization"
    worker["kv_cache"] = {"block_size": 64, "capacity": {"memory_fraction": {"choices": [0.03002, 0.08]}}}
    if domain == "range":
        worker["kv_cache"]["capacity"]["memory_fraction"] = {"range": {"min": 0.03002, "max": 0.08}}
    if domain in ("scheduler", "scheduler_range"):
        # At 8192 tokens the reservation leaves 308 raw tokens, only 256
        # usable with 64-token blocks. The 4096-token candidate still fits.
        key, choice = "agg_max_num_batched_tokens", 4096 if fits else 8192
        worker["kv_cache"]["capacity"]["memory_fraction"] = 0.03002
        worker["scheduler"]["max_batched_tokens"] = (
            {"choices": [4096, 8192]}
            if domain == "scheduler"
            else {"range": {"min": 4096, "max": 8192, "scale": "log"}}
        )
    if domain == "blocks":
        key, choice = "agg_block_size", 64 if fits else 16
        worker["kv_cache"] = {"block_size": {"choices": [16, 64]}, "capacity": {"type": "fixed", "blocks": 5}}
    engine.update(
        mode="aggregated",
        systems_paths=[ordinary],
        backend_version="current",
        context_length=300,
        workers={"aggregated": worker},
    )
    raw["traffic"]["source"].update(input_tokens=270, output_tokens=16)
    raw["optimizer"].update(max_trials=1, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))

    class Sampler:
        def __init__(self, *args, **kwargs):
            self.delegate = make_branch_sampler(*args, **kwargs)

        def suggest(self, n):
            [selected] = self.delegate.suggest(1)
            # Compare the same sampled value at a range endpoint and in a discrete list.
            selected.selection[key] = choice
            return [selected]

        def observe(self, *args):
            pass

        def observe_infeasible(self, *args):
            pass

    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), sampler_factory=Sampler, show_progress=False).run(
        config
    )
    item = result.selected_candidates[0] if result.selected_candidates else None
    assert result.counts.evaluated == 1
    if fits:
        assert result.counts.feasible == 1
        assert result.selected_candidates[0].metrics["completed_requests"] == 8
    else:
        assert result.counts.infeasible == 1, (
            result.counts,
            item.config.get(key) if item else None,
            item.metrics.get("completed_requests") if item else None,
        )
        assert result.candidates[0].reason_category.value == "kv_capacity"


def test_trial_recheck_keeps_sdk_capacity_resolver(tmp_path, synthetic_gemma_alias_data, monkeypatch):
    from aisim.sweeper.search import Sweeper

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    raw["engine"]["backend_version"] = "current"
    raw["engine"]["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    available = True
    original = ForwardPassEstimatorResolver.resolve_candidate

    def resolve(resolver, sample):
        nonlocal available
        result = original(resolver, sample)
        available = False
        return result

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_candidate", resolve)

    def capacity(backend, role, shape):
        return (1024 if available else 128) if role == "decode" else None

    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    result = Sweeper(
        runner_factory=EngineReplayRunnerFactory(), fixed_capacity_resolver=capacity, show_progress=False
    ).run(config)
    assert result.counts.infeasible == 1
    assert not result.selected_candidates
    assert result.candidates[0].reason_category.value == "kv_capacity"


@pytest.mark.parametrize("unavailable", [False, True])
def test_automatic_page_range_keeps_interior_fit(tmp_path, synthetic_gemma_alias_data, unavailable):
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=307)
    worker = engine["workers"]["decode"]
    worker["kv_cache"] = {"block_size": 16, "capacity": {"memory_fraction": 0.03002}}
    if unavailable:
        worker["timing"].update(estimation_mode="fpm_interpolation", fallback_policy="deny")
    # 308 raw tokens hold 304 at size 16, 256 at size 64, and 308 at size 22.
    for size in (16, 64):
        worker["kv_cache"]["block_size"] = size
        config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        with pytest.raises(NoViableParallelConfig):
            enumerate_branches(config)
    for domain in ({"choices": [16, 22, 64]}, {"range": {"min": 16, "max": 64, "scale": "log"}}):
        worker["kv_cache"]["block_size"] = domain
        config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        assert enumerate_branches(config)
    if not unavailable:
        worker["kv_cache"]["block_size"] = 22
        raw["traffic"]["source"].update(input_tokens=270, output_tokens=16)
        [candidate] = _planner_run(raw).selected_candidates
        assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def _external_sdk_search(timing, *, role="prefill", workload=None, **fields):
    from aisim.sweeper.config import SmartSearchConfig

    peer = "decode" if role == "prefill" else "prefill"
    return SmartSearchConfig(
        search_space={
            "model_name": _MODEL,
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            "backend_version": "current",
            "deployment_mode": ["disagg"],
            "gpu_budget": 2,
            f"{role}_timing_model": {"type": "external", "provider": "aic", "config": timing},
            f"{peer}_timing_model": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            "prefill_num_gpu_blocks": 1024,
            "decode_num_gpu_blocks": 1024,
            "prefill_block_size": _BLOCK,
            "decode_block_size": _BLOCK,
            "parallel_configs": [{"prefill": {"tp": 1}, "decode": {"tp": 1}}],
            **fields,
        },
        workload=workload or {"isl": 128, "osl": 16, "request_count": 8, "concurrency": 4},
        sweep={"max_trials": 1, "seed": 42},
    )


def _external_op_config(roots, **fields):
    return {
        "model": _MODEL,
        "system": _SYSTEM,
        "backend": "vllm",
        "worker_type": "prefill",
        "backend_version": "current",
        "estimation_mode": "op_level",
        "kv_block_size": _BLOCK,
        "systems_paths": roots,
        **fields,
    }


@pytest.mark.parametrize("release", ["current", "0.30.0"])
def test_repair_external_alias_uses_selected_root(tmp_path, synthetic_alias_data, release):
    from aisim.sweeper.search import Sweeper

    hardware = _hardware_policy(tmp_path, "0.30.0")
    timing = _external_op_config([hardware, str(synthetic_alias_data)], backend_version=release)
    config = _external_sdk_search(timing, systems_paths=[hardware, str(synthetic_alias_data)])
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    if release == "current":
        [candidate] = result.selected_candidates
        assert candidate.config["backend_version"] == "0.32.0"
        assert candidate.metrics["completed_requests"] == 8
    else:
        assert not result.selected_candidates
        assert any("conflicts with requested" in (record.reason or "") for record in result.candidates)


def _legacy_external_config(config):
    timing = dict(config)
    timing["model_path"] = timing.pop("model")
    timing["systems_path"] = timing.pop("systems_paths")[0]
    timing.update(tp_size=1, pp_size=1, attention_dp_size=1)
    timing.pop("worker_type")
    timing.pop("estimation_mode")
    return timing


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    "memory",
    [
        {"gpu_memory_utilization": 0.9},
        {"cuda_graph_reserved_bytes": 0},
        {"mem_fraction_static": 0.88, "free_gpu_memory_fraction": 0.9},
    ],
)
def test_repair_external_replay_config_adaptation(synthetic_alias_data, legacy, memory):
    from aisim.sweeper.search import Sweeper

    timing = _external_op_config([str(synthetic_alias_data)], **memory)
    if legacy:
        timing = _legacy_external_config(timing)
    config = _external_sdk_search(timing, systems_paths=[str(synthetic_alias_data)])
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    [candidate] = result.selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    assert all(config.search_space.prefill_timing_model["config"][name] == value for name, value in memory.items())
    assert all(candidate.config["prefill_timing_model"]["config"][name] == value for name, value in memory.items())


def test_repair_memory_choices_keep_single_root_aggregate(tmp_path, synthetic_gemma_alias_data):
    raw, _, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    worker = engine["workers"]["decode"]
    worker["timing"] = {}
    worker["kv_cache"] = {"block_size": 64, "capacity": {"memory_fraction": {"choices": [0.03002, 0.08]}}}
    engine.update(
        mode="aggregated",
        systems_paths=[ordinary],
        backend_version="current",
        context_length=300,
        workers={"aggregated": worker},
    )
    raw["traffic"]["source"].update(input_tokens=270, output_tokens=16)
    raw["optimizer"].update(max_trials=2, seed=42)
    result = _planner_run(raw)
    [candidate] = result.selected_candidates
    assert candidate.config["agg_gpu_memory_utilization"] == 0.08
    assert candidate.metrics["completed_requests"] == 8
    assert result.counts.infeasible == 1


@pytest.mark.parametrize(
    "domain,limit,context,expected",
    [
        ([16, 32], 24, 15, 16),
        ([32], 24, 15, None),
        ([16, 22, 64], 308, 307, 308),
        ([16, 64], 308, 307, None),
        ("range", 308, 307, 308),
    ],
)
def test_repair_recorded_capacity_page_domain(tmp_path, synthetic_alias_data, domain, limit, context, expected):
    from aisim.capacity import _recorded_kv_blocks
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search_space import _role_runtime, enumerate_branches
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    fitted = _planner(
        "prefill",
        kinds=("prefill",),
        system=_SYSTEM,
        backend_version="0.32.0",
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
        deployment_limits={**_LIMITS, "max_kv_tokens": limit},
    )
    timing = _snapshot_config(_moved(fitted, tmp_path, "recorded-pages", include_perf_db=False))
    timing["systems_paths"] = [str(synthetic_alias_data)]
    fields = {
        "prefill_num_gpu_blocks": None,
        "prefill_block_size": [16, 64] if domain == "range" else domain,
        "context_length": context,
    }
    if domain == "range":
        fields["engine_integer_log_ranges"] = {"prefill_block_size": [16, 64]}
    config = _external_sdk_search(timing, workload={"isl": 8, "osl": 2, "request_count": 8, "concurrency": 1}, **fields)
    assert _role_runtime(config.search_space, "vllm", "prefill")[3] == (expected or (0 if limit == 24 else 304))
    if expected is None:
        with pytest.raises(NoViableParallelConfig):
            enumerate_branches(config)
    else:
        assert enumerate_branches(config)
    # Exact trial sizing must continue to reject zero pages.
    with pytest.raises(ValueError, match="does not cover one scheduler block"):
        _recorded_kv_blocks(timing, {"block_size": limit + 1})


def test_repair_snapshot_replacement_requires_revalidation(tmp_path, synthetic_alias_data):
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    fitted = _planner(
        "decode",
        kinds=("decode",),
        system=_SYSTEM,
        backend_version="0.32.0",
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
    )
    timing = _snapshot_config(_moved(fitted, tmp_path, "replace", include_perf_db=False))
    config = _external_sdk_search(timing, role="decode", backend_version=None)
    space = config.search_space
    assert space.for_deployment_mode("disagg").requested_backend_version("vllm") == "0.32.0"
    space.decode_timing_model = {
        "type": "external",
        "provider": "aic",
        "config": {
            **_external_op_config([str(synthetic_alias_data)]),
            "worker_type": "decode",
            "backend_version": None,
        },
    }
    with pytest.raises(ValueError, match="snapshot reference changed; revalidate"):
        space.for_deployment_mode("disagg")
    refreshed = SearchSpace.model_validate(space.model_dump())
    assert refreshed.for_deployment_mode("disagg").requested_backend_version("vllm") is None


@pytest.mark.parametrize("saved", ["unknown", "0.5.23", "0.5.21"])
def test_repair_external_snapshot_with_afd(tmp_path, synthetic_alias_data, saved):
    from aisim.sweeper.sample import unroll_sample
    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    raw, _, timing_root = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version=saved)
    for name in ("n_a_nodes", "n_f_nodes"):
        del raw["engine"]["workers"]["decode"]["afd"][name]
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    space = config.search_space
    snapshot = space.state_snapshot_role("prefill")
    timing = _snapshot_config(snapshot.path)
    timing.update(backend_version=None, systems_paths=[str(timing_root)])
    # Direct SDK external timing uses the same saved estimator, outside role controls.
    space.role_estimator_controls.pop("prefill")
    space._state_snapshots.clear()
    space.prefill_timing_model = {"type": "external", "provider": "aic", "config": timing}
    branch = enumerate_branches(config)[0]
    selection = {"deployment_mode": "disagg", "backend": "sglang"}
    for name, choices in branch.knob_choices.items():
        selection[name] = choices[0]
    sample = unroll_sample(search_space=space, selection=selection, parallel_config=branch.parallel_configs[0])
    resolver = ForwardPassEstimatorResolver(space)
    if saved == "0.5.21":
        with pytest.raises(ValueError, match="snapshot records"):
            resolver.resolve_candidate(sample)
    else:
        resolved = resolver.resolve_candidate(sample)
        assert resolved["prefill"].backend_version == saved
        assert resolver.resolve_afd_version(sample, resolved) == "0.5.23"


@pytest.mark.parametrize("bound", ["resolver", "blocks", "unknown"])
def test_repair_missing_policy_keeps_explicit_capacity_bounds(tmp_path, synthetic_gemma_alias_data, bound):
    from aisim.sweeper.search import Sweeper
    from aisim.sweeper.search_space import enumerate_branches

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    engine = raw["engine"]
    engine.update(backend_version="current", mode={"choices": ["aggregated", "disaggregated"]})
    workers = engine["workers"]
    workers["aggregated"] = deepcopy(workers["prefill"])
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    workers["decode"]["timing"].update(estimation_mode="fpm_interpolation", fallback_policy="deny")
    if bound == "blocks":
        workers["decode"]["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 8}
    else:
        workers["decode"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    for root in (hardware, Path(ordinary)):
        (root / "query_versions.yaml").unlink()
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    calls = []

    def capacity(backend, role, shape):
        calls.append(role)
        return 128 if role == "decode" and bound == "resolver" else None

    branches = enumerate_branches(config, fixed_capacity_resolver=capacity)
    assert {branch.deployment_mode for branch in branches} == ({"agg", "disagg"} if bound == "unknown" else {"agg"})
    assert "decode" in calls
    if bound != "unknown":
        config.sweep.max_trials = 1
        result = Sweeper(
            runner_factory=EngineReplayRunnerFactory(), fixed_capacity_resolver=capacity, show_progress=False
        ).run(config)
        assert result.counts.feasible == 1
        assert result.selected_candidates[0].metrics["completed_requests"] == 8


@pytest.mark.parametrize("recovers", [False, True])
def test_repair_capacity_rejection_retries_same_suggestion(tmp_path, synthetic_gemma_alias_data, monkeypatch, recovers):
    from aisim.sweeper.sampler import Suggestion
    from aisim.sweeper.search import Sweeper

    raw, hardware, _ = _ordinary_companion_request(tmp_path, "fixed", multi_root=True)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    raw["engine"]["backend_version"] = "current"
    raw["engine"]["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    attempts = 0
    original = ForwardPassEstimatorResolver.resolve_candidate

    def resolve(resolver, sample):
        nonlocal attempts
        attempts += 1
        return original(resolver, sample)

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_candidate", resolve)

    def capacity(backend, role, shape):
        if role != "decode":
            return None
        return 1024 if attempts == 0 or (recovers and attempts > 1) else 128

    class RepeatingSampler:
        def __init__(self, branch, study_id, objectives=None, **kwargs):
            self.branch = branch

        def suggest(self, count):
            selection = {name: choices[0] for name, choices in self.branch.knob_choices.items()}
            selection.update(deployment_mode="disagg", backend="vllm")
            return [Suggestion(selection=selection, parallel_config=self.branch.parallel_configs[0], handle=None)]

        def observe(self, suggestion, metrics):
            pass

        def observe_infeasible(self, suggestion, reason):
            pass

    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    config.sweep.max_rounds = 2
    config.sweep.max_trials = 2
    config.sweep.candidates_per_round = 1
    result = Sweeper(
        runner_factory=EngineReplayRunnerFactory(),
        fixed_capacity_resolver=capacity,
        sampler_factory=RepeatingSampler,
        show_progress=False,
    ).run(config)
    assert attempts == 2
    assert result.counts.infeasible == (1 if recovers else 2)
    assert bool(result.selected_candidates) is recovers
    if recovers:
        assert result.selected_candidates[0].metrics["completed_requests"] == 8


@pytest.mark.parametrize("requested", ["previous", "current"])
def test_repair_external_native_snapshot_uses_authored_alias_policy(tmp_path, synthetic_alias_data, requested):
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    fitted = _calibrate(
        _native("prefill", systems_paths=[str(synthetic_alias_data)], backend_version="0.32.0"), "prefill"
    )
    timing = _snapshot_config(_moved(fitted, tmp_path, "native-alias", include_perf_db=True))
    hardware = _hardware_policy(tmp_path, "0.30.0")
    (Path(hardware) / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.30.0, previous: 0.32.0}}\n")
    timing["systems_paths"] = [hardware]
    config = _external_sdk_search(timing, backend_version=requested, systems_paths=[hardware])
    if requested == "current":
        with pytest.raises(ValueError, match=r"0\.30\.0.*0\.32\.0"):
            Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
        return
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.selected_candidates, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["backend_version"] == "0.32.0"
    assert candidate.metrics["completed_requests"] == 8


@pytest.mark.parametrize("saved", ["unknown", "0.5.23", "0.5.21"])
@pytest.mark.parametrize("omit", ["before", "after", "explicit"])
def test_external_afd_replay_preserves_snapshot_version(tmp_path, synthetic_alias_data, saved, omit):
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version=saved)
    (hardware / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.23}}\n")
    engine = raw["engine"]
    engine["systems_paths"] = [str(timing)]
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(timing)]
    prefill = engine["workers"]["prefill"]
    path = prefill["timing"]["estimator_config"]["state_snapshot"]["path"]
    prefill["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["decode"]["afd"].pop(name)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    identity = _snapshot_config(Path(path))
    identity["systems_paths"] = [str(timing)]
    if omit == "before":
        identity.pop("backend_version")
    changed = config.search_space.model_dump()
    changed["prefill_timing_model"] = {"type": "external", "provider": "aic", "config": identity}
    config.search_space = SearchSpace.model_validate(changed)
    if omit == "after":
        config.search_space.prefill_timing_model["config"].pop("backend_version")
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    reasons = [c.reason for c in result.candidates]
    if saved == "0.5.21":
        assert result.counts.feasible == 0, reasons
    else:
        assert result.counts.feasible == 1, reasons
        [candidate] = result.selected_candidates
        assert candidate.config["backend_version"] == "0.5.23"
        assert candidate.metrics["completed_requests"] == 8


def _replay_roots(tmp_path, synthetic_alias_data):
    import pyarrow as pa
    import pyarrow.parquet as pq

    first = shutil.copytree(synthetic_alias_data, tmp_path / "other")
    for family in ("gemm", "attention"):
        old = first / f"data/{_SYSTEM}/{family}/vllm/0.30.0"
        old.rename(old.with_name("0.27.0"))
        current = synthetic_alias_data / f"data/{_SYSTEM}/{family}/vllm/0.32.0"
        shutil.copytree(current, current.with_name("0.34.0"))
    (synthetic_alias_data / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.34.0, previous: 0.32.0}}\n")
    gemm = first / f"data/{_SYSTEM}/gemm/vllm/0.32.0/gemm_perf.parquet"
    table = pq.read_table(gemm).to_pydict()
    table["latency"] = [v * 10 for v in table["latency"]]
    pq.write_table(pa.table(table), gemm)
    return [str(first), str(synthetic_alias_data)]


def _operation_controls(mode):
    if mode == "fpm_interpolation":
        return {"estimation_mode": mode, "fallback_policy": "allow"}
    return {"estimation_mode": mode}


@pytest.mark.parametrize("mode", ["op_level", "auto", "fpm_interpolation"])
@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("snapshot_peer", [False, True])
def test_external_replay_inherits_requested_alias(tmp_path, synthetic_alias_data, role, snapshot_peer, mode):
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.replay import ReplaySpec
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    roots = _replay_roots(tmp_path, synthetic_alias_data)
    peer = "decode" if role == "prefill" else "prefill"
    overrides = {}
    if snapshot_peer:
        fitted = _planner(
            peer,
            kinds=(peer,),
            system=_SYSTEM,
            backend_version="0.32.0",
            tp=1,
            pp=1,
            attention_dp=1,
            synthetic_observations=True,
        )
        timing = _snapshot_config(_moved(fitted, tmp_path, peer, include_perf_db=False))
        timing["systems_paths"] = [roots[1]]
        overrides[f"{peer}_timing_model"] = {"type": "external", "provider": "aic", "config": timing}

    def run(inherit, *, first_only=False):
        version = "0.32.0" if first_only else "previous"
        model = _external_op_config(
            roots[:1] if first_only else roots, worker_type=role, backend_version=version, **_operation_controls(mode)
        )
        if inherit:
            model.pop("backend_version")
        config = _external_sdk_search(model, role=role, systems_paths=roots, backend_version=version, **overrides)
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
        assert result.counts.feasible == 1, [c.reason for c in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.metrics["completed_requests"] == 8
        spec = candidate.config["forward_pass_estimators"][role]
        assert spec["config"]["systems_paths"] == [roots[0] if first_only else roots[1]]
        # A saved sample must reproduce the scored replay without a live
        # estimator argument. Literal admission on the original list would
        # instead choose the synthetic 10x-slower first root.
        if snapshot_peer and inherit:
            # Rebuilding a saved score must not require an unused fallback.
            unused = Path(roots[0])
            unused.rename(tmp_path / "retired")
        try:
            deployment = build_backend_deployment(candidate.config, backend_version=candidate.config["backend_version"])
            timing = getattr(deployment, f"{role}_engine_args")["timing_model"]["config"]
            assert timing["systems_paths"] == spec["config"]["systems_paths"]
            assert timing["backend_version"] == spec["config"]["backend_version"]
            runner = EngineReplayRunnerFactory().create(0)
            try:
                replay = runner.run(
                    ReplaySpec(deployment, config.workload.model_dump(mode="json"), config.goal.model_dump(mode="json"))
                )
            finally:
                runner.close()
        finally:
            if snapshot_peer and inherit:
                (tmp_path / "retired").rename(unused)
        assert replay.metrics["completed_requests"] == 8
        for metric in ("mean_ttft_ms", "mean_tpot_ms"):
            assert replay.metrics[metric] == pytest.approx(candidate.metrics[metric])
        return candidate.metrics["mean_ttft_ms" if role == "prefill" else "mean_tpot_ms"]

    control = run(False)
    assert run(True) == pytest.approx(control)
    assert run(False, first_only=True) > control


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("blocks", [None, 1024])
@pytest.mark.parametrize(
    ("mode", "pin"),
    [("op_level", "0.32.0"), ("op_level", "previous"), ("auto", "0.32.0"), ("fpm_interpolation", "0.32.0")],
)
def test_external_worker_explicit_release_precedes_defaults(tmp_path, synthetic_alias_data, role, blocks, mode, pin):
    from aisim.sweeper.search import Sweeper

    first, second = _replay_roots(tmp_path, synthetic_alias_data)
    timing = _external_op_config([second], worker_type=role, backend_version=pin, **_operation_controls(mode))
    for requested in ("0.32.0", None):
        config = _external_sdk_search(
            timing, role=role, systems_paths=[first], backend_version=requested, **{f"{role}_num_gpu_blocks": blocks}
        )
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
        assert result.counts.feasible == 1, [c.reason for c in result.candidates]
        assert result.selected_candidates[0].metrics["completed_requests"] == 8


@pytest.mark.parametrize("release", ["0.26.0", "0.32.0"])
@pytest.mark.parametrize("leading", [True, False])
@pytest.mark.parametrize("mode", ["op_level", "auto", "fpm_interpolation"])
def test_aggregate_external_current_uses_measured_root(tmp_path, synthetic_gemma_alias_data, release, leading, mode):
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search import Sweeper

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    other = "0.26.0" if release == "0.32.0" else "0.32.0"
    for root, version in ((hardware, other), (ordinary, release)):
        (Path(root) / "query_versions.yaml").write_text(f"defaults: {{vllm: {{current: {version}}}}}\n")
    engine = raw["engine"]
    worker = engine["workers"]["decode"]
    worker["timing"] = {}
    worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"memory_fraction": 0.03002}}
    engine.update(
        mode="aggregated", systems_paths=[ordinary], backend_version="current", workers={"aggregated": worker}
    )
    raw["optimizer"].update(max_trials=1, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    roots = [str(hardware), ordinary] if leading else [ordinary]
    timing = _external_op_config(
        roots, model=config.search_space.model_name, worker_type="aggregated", **_operation_controls(mode)
    )
    fields = config.search_space.model_dump()
    fields["agg_timing_model"] = {"type": "external", "provider": "aic", "config": timing}
    config.search_space = SearchSpace.model_validate(fields)
    try:
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    except NoViableParallelConfig:
        assert release == "0.32.0"
        return
    if release == "0.32.0":
        assert result.counts.infeasible == 1, [c.metrics for c in result.selected_candidates]
    else:
        assert result.counts.feasible == 1, [c.reason for c in result.candidates]
        assert result.selected_candidates[0].metrics["completed_requests"] == 8


@pytest.mark.parametrize("pin", ["next", "0.32.0"])
@pytest.mark.parametrize("requested", [None, "0.32.0"])
def test_single_root_external_aggregate_honors_timing_release(tmp_path, synthetic_gemma_alias_data, pin, requested):
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search import Sweeper

    raw, _, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    external = tmp_path / "external"
    external.mkdir()
    root = _ordinary_policy(external, "0.26.0")
    engine = raw["engine"]
    worker = engine["workers"]["decode"]
    worker["timing"] = {}
    worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"memory_fraction": 0.03002}}
    engine.update(mode="aggregated", systems_paths=[ordinary], workers={"aggregated": worker})
    raw["optimizer"].update(max_trials=1, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    timing = _external_op_config(
        [root], model=config.search_space.model_name, worker_type="aggregated", backend_version=pin
    )
    fields = config.search_space.model_dump()
    fields["backend_version"] = requested
    fields["agg_timing_model"] = {"type": "external", "provider": "aic", "config": timing}
    config.search_space = SearchSpace.model_validate(fields)
    try:
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    except NoViableParallelConfig:
        return
    assert result.counts.infeasible == 1, [
        (c.config.get("backend_version"), c.config.get("agg_kv_capacity_tokens"), c.metrics["completed_requests"])
        for c in result.selected_candidates
    ]


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("blocks", [None, 1024])
@pytest.mark.parametrize("pin", [None, "current"])
def test_external_worker_selects_own_default_with_fixed_peer(tmp_path, synthetic_alias_data, role, blocks, pin):
    from aisim.sweeper.search import Sweeper

    first, second = _replay_roots(tmp_path, synthetic_alias_data)
    timing = _external_op_config([second], worker_type=role)
    if pin is None:
        timing.pop("backend_version")
    config = _external_sdk_search(
        timing, role=role, systems_paths=[first], backend_version=None, **{f"{role}_num_gpu_blocks": blocks}
    )
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [c.reason for c in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    assert candidate.config["backend_version"] == "0.34.0"


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("mode", ["op_level", "auto", "fpm_interpolation"])
def test_external_worker_inherits_search_roots(tmp_path, synthetic_alias_data, monkeypatch, role, mode):
    from aisim.sweeper.search import Sweeper

    first, second = _replay_roots(tmp_path, synthetic_alias_data)
    # The two roots agree on 0.32.0, but only the ambient one advertises 0.34.0.
    gemm = f"data/{_SYSTEM}/gemm/vllm/0.32.0/gemm_perf.parquet"
    shutil.copyfile(Path(first) / gemm, Path(second) / gemm)
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", second)

    def replay(root):
        timing = _external_op_config([root], worker_type=role, **_operation_controls(mode))
        timing.pop("backend_version")
        if root is None:
            timing.pop("systems_paths")
        config = _external_sdk_search(timing, role=role, systems_paths=[first], backend_version=None)
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
        assert result.counts.feasible == 1, [c.reason for c in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.metrics["completed_requests"] == 8
        metric = "mean_ttft_ms" if role == "prefill" else "mean_tpot_ms"
        assert candidate.config["forward_pass_estimators"][role]["config"]["systems_paths"] == [root or first]
        return candidate.config["backend_version"], candidate.metrics[metric]

    version, explicit = replay(first)
    assert version == "0.32.0"
    version, inherited = replay(None)
    assert version == "0.32.0"
    assert inherited == pytest.approx(explicit)
    version, override = replay(second)
    assert version == "0.34.0"
    assert override < explicit


@pytest.mark.parametrize("role", ["agg", "prefill", "decode"])
@pytest.mark.parametrize("pin", ["current", "0.32.0"])
def test_external_literal_capacity_uses_selected_root(tmp_path, synthetic_alias_data, role, pin):
    from aisim.sweeper.search import Sweeper

    hardware = _hardware_policy(tmp_path, "0.35.0", previous="0.33.0")
    measured = str(synthetic_alias_data)
    timing = _external_op_config(
        [hardware, measured], worker_type="aggregated" if role == "agg" else role, backend_version="0.32.0"
    )
    fields = {f"{role}_num_gpu_blocks": None}
    if role == "agg":
        fields.update(deployment_mode=["agg"], gpu_budget=1, parallel_configs=[{"tp": 1}], agg_block_size=_BLOCK)
    config = _external_sdk_search(timing, role=role, systems_paths=[measured], backend_version=pin, **fields)
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [c.reason for c in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["forward_pass_estimators"][role]["config"]["systems_paths"] == [measured]
    assert candidate.config["backend_version"] == "0.32.0"
    assert candidate.metrics["completed_requests"] == 8


@pytest.mark.parametrize(
    ("reservation_mib", "legacy", "pinned"),
    [(340, False, False), (340, True, False), (353, False, False), (340, False, True)],
)
@pytest.mark.parametrize("role", ["agg", "prefill", "decode"])
def test_external_cuda_graph_reservation_bounds_capacity(
    tmp_path, synthetic_gemma_alias_data, role, reservation_mib, legacy, pinned
):
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search import Sweeper
    from aisim.sweeper.search_space import enumerate_branches

    raw, _, measured = _ordinary_companion_request(tmp_path, "fixed")
    model = raw["engine"]["model"]
    timing = _external_op_config(
        [measured],
        model=model,
        worker_type="aggregated" if role == "agg" else role,
        cuda_graph_reserved_bytes=reservation_mib << 20,
    )
    if legacy:
        timing = _legacy_external_config(timing)
    fields = {
        "model_name": model,
        "context_length": 512,
        f"{role}_num_gpu_blocks": None,
        f"{role}_gpu_memory_utilization": [0.03002],
        f"{role}_max_num_batched_tokens": [4096] if pinned else [4096, 8192],
        f"{role}_max_num_seqs": [256],
    }
    if role == "agg":
        fields.update(deployment_mode=["agg"], gpu_budget=1, parallel_configs=[{"tp": 1}], agg_block_size=_BLOCK)
    config = _external_sdk_search(
        timing,
        role=role,
        systems_paths=[measured],
        workload={"isl": 384, "osl": 16, "request_count": 8, "kv_load_ratio": 0.1},
        **fields,
    )
    if reservation_mib == 353:
        # This synthetic two-layer Gemma budget has only 11 pages (176 tokens)
        # after graphs at the least scheduler reservation: no 512-token context fits.
        with pytest.raises(NoViableParallelConfig):
            enumerate_branches(config)
        return
    config.sweep.max_trials = 4
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.selected_candidates, [c.reason for c in result.candidates]
    for candidate in result.selected_candidates:
        assert candidate.metrics["completed_requests"] == 8
        deployment = build_backend_deployment(candidate.config, backend_version=candidate.config["backend_version"])
        args = getattr(deployment, f"{role}_engine_args")
        assert candidate.config[f"{role}_kv_capacity_tokens"] == args["num_gpu_blocks"] * _BLOCK
        # With 340 MiB reserved, 115 pages remain at 4096 batched tokens;
        # the unreserved 2835 pages would substantially overstate this load.
        if pinned:
            assert args["num_gpu_blocks"] == 115
        assert candidate.config[f"{role}_kv_capacity_tokens"] <= 1840


@pytest.mark.parametrize("role", ["prefill", "decode"])
@pytest.mark.parametrize("blocks", [None, 1024])
def test_external_strict_interpolation_inherits_search_root(tmp_path, synthetic_alias_data, monkeypatch, role, blocks):
    from aisim.sweeper.search import Sweeper
    from tests.unit.sdk.test_fpm_forward import _median_pair_request, _write_pair

    points = [
        ("prefill", 1, 128, 0, 13.25),
        ("prefill", 1, 256, 0, 26.5),
        ("decode", 1, 0, 64, 3.5625),
        ("decode", 1, 0, 128, 7.125),
        ("decode", 1, 0, 256, 14.25),
    ]
    base, rows, metadata = _median_pair_request(
        tmp_path, "vllm", model_path=_MODEL, version="0.32.0", tp=1, points=points
    )
    explicit = tmp_path / "systems"
    shutil.copytree(tmp_path / "measured", explicit / "data/gb300/vllm/0.32.0")
    (explicit / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    ambient = tmp_path / "ambient"
    shutil.copytree(explicit, ambient)
    (ambient / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.34.0, previous: 0.32.0}}\n")
    # Invented medians: the ambient next release costs ten times as much.
    slow = [{**row, "backend_version": "0.34.0", "latency_ms": row["latency_ms"] * 10} for row in rows]
    _write_pair(
        str(ambient / "data/gb300/vllm/0.34.0"), slow, sidecar_overrides={**metadata, "backend_version": "0.34.0"}
    )
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(ambient))
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)

    def run(worker_root, fallback="deny"):
        timing = base.to_dict()
        timing.update(
            worker_type=role,
            estimator_config={},
            fallback_policy=fallback,
        )
        timing.pop("backend_version")
        if worker_root is None:
            timing.pop("systems_paths")
        else:
            timing["systems_paths"] = worker_root
        config = _external_sdk_search(
            timing,
            role=role,
            systems_paths=[str(explicit)],
            backend_version=None,
            hardware_sku="gb300",
            workload={"isl": 128, "osl": 16, "request_count": 8, "concurrency": 1},
            **{f"{role}_num_gpu_blocks": blocks},
        )
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
        assert result.counts.feasible == 1, [c.reason for c in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.metrics["completed_requests"] == 8
        selected = candidate.config["forward_pass_estimators"][role]["config"]
        assert selected["systems_paths"] == (worker_root or [str(explicit)])
        return candidate.config["backend_version"], candidate.metrics[
            "mean_ttft_ms" if role == "prefill" else "mean_tpot_ms"
        ]

    explicit_result = run([str(explicit)])
    assert explicit_result[0] == "0.32.0"
    assert run(None) == explicit_result
    assert run(None, fallback="allow") == explicit_result
    version, latency = run([str(ambient)])
    assert version == "0.34.0"
    assert latency > explicit_result[1]


@pytest.mark.parametrize("requested", ["current", "0.5.23"])
@pytest.mark.parametrize("saved", ["unknown", "0.5.23"])
def test_afd_fitted_companion_without_operation_data(tmp_path, synthetic_alias_data, requested, saved):
    raw, hardware, _ = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version=saved)
    (hardware / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.23}}\n")
    engine = raw["engine"]
    engine["backend_version"] = requested
    worker = engine["workers"]["prefill"]
    worker["parallelism"].pop("preset")
    worker["timing"].update(estimation_mode="fpm_regression", fallback_policy="deny")
    prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
    assert prediction_to_replay_spec(prediction).backend_deployment.backend_version == "0.5.23"
    assert _replay(prediction).metrics["completed_requests"] == 8


@pytest.mark.parametrize("decode_version", ["0.35.0", "0.32.0"])
@pytest.mark.parametrize(("fixed_blocks", "same_sku"), [(False, False), (True, False), (True, True)])
def test_conflicting_external_releases_do_not_consume_branch_budget(
    tmp_path, synthetic_gemma_alias_data, decode_version, fixed_blocks, same_sku
):
    from aisim.sweeper.search import Sweeper
    from aisim.sweeper.search_space import enumerate_branches

    raw, _, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    other = tmp_path / "second"
    other.mkdir()
    system = "h100_sxm"
    spec = yaml.safe_load((Path(ordinary) / f"{_SYSTEM}.yaml").read_text())
    spec["data_dir"] = f"data/{system}"
    (other / f"{system}.yaml").write_text(yaml.safe_dump(spec))
    for family in ("gemm", "attention"):
        shutil.copytree(
            Path(ordinary) / f"data/{_SYSTEM}/{family}/vllm/0.32.0",
            other / f"data/{system}/{family}/vllm/{decode_version}",
        )
    (other / "query_versions.yaml").write_text(f"defaults: {{vllm: {{current: {decode_version}}}}}\n")
    if fixed_blocks:
        # Both workers can read their releases from one directory. Neither
        # needs memory estimation, but their releases must still agree.
        shutil.copy(Path(ordinary) / f"{_SYSTEM}.yaml", other)
        shutil.copytree(Path(ordinary) / f"data/{_SYSTEM}", other / f"data/{_SYSTEM}")
        (other / "query_versions.yaml").write_text(
            yaml.safe_dump(
                {
                    "defaults": {"vllm": {"current": "0.32.0"}},
                    "overrides": {system: {"vllm": {"current": decode_version}}},
                }
            )
        )
        ordinary = str(other)
    if same_sku:
        # Identical hardware and roots can still have conflicting literal
        # timing pins. Use the same tables for both measured releases.
        if decode_version != "0.32.0":
            for family in ("gemm", "attention"):
                source = other / f"data/{_SYSTEM}/{family}/vllm/0.32.0"
                shutil.copytree(source, source.with_name(decode_version))
            (other / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.35.0, previous: 0.32.0}}\n")
        system = _SYSTEM
    engine = raw["engine"]
    engine.update(mode={"choices": ["aggregated", "disaggregated"]}, systems_paths=[ordinary])
    workers = engine["workers"]
    workers["aggregated"] = deepcopy(workers["prefill"])
    for role in ("prefill", "decode"):
        workers[role]["timing"] = {}
        if not fixed_blocks:
            workers[role]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    expected = {"agg", "disagg"} if decode_version == "0.32.0" else {"agg"}
    raw["optimizer"].update(max_trials=len(expected), seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    fields = config.search_space.model_dump()
    fields.update(backend_version=None, decode_hardware_sku=system)
    for role, hw, path in (("prefill", _SYSTEM, ordinary), ("decode", system, str(other))):
        fields["role_estimator_controls"].pop(role, None)
        timing = _external_op_config([path], model=engine["model"], worker_type=role, system=hw)
        if same_sku:
            timing["backend_version"] = "0.32.0" if role == "prefill" else decode_version
        else:
            timing.pop("backend_version")
        fields[f"{role}_timing_model"] = {"type": "external", "provider": "aic", "config": timing}
    config.search_space = SearchSpace.model_validate(fields)
    sweeper = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False)
    if decode_version == "0.32.0":
        assert {branch.deployment_mode for branch in enumerate_branches(config)} == expected
        result = sweeper.run(config)
    else:
        with pytest.warns(UserWarning, match="conflicting vllm releases.*0.32.0.*0.35.0"):
            result = sweeper.run(config)
        assert [c.config["deployment_mode"] for c in result.candidates] == ["agg"]
    assert result.counts.feasible == len(expected)
    assert all(c.metrics["completed_requests"] == 8 for c in result.candidates)


@pytest.mark.parametrize("requested", [None, "current"])
@pytest.mark.parametrize("surface", ["predict", "recommend"])
def test_default_ignores_unrelated_null_slot(tmp_path, synthetic_gemma_alias_data, requested, surface):
    raw, _, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    # Prefill's private root also has measurements for a disabled pair.
    own = synthetic_gemma_alias_data
    spec = yaml.safe_load((own / f"{_SYSTEM}.yaml").read_text())
    spec["data_dir"] = "data/b200_sxm"
    (own / "b200_sxm.yaml").write_text(yaml.safe_dump(spec))
    shutil.copytree(own / f"data/{_SYSTEM}/gemm/vllm/0.32.0", own / "data/b200_sxm/gemm/sglang/0.5.23")
    (own / "query_versions.yaml").write_text(
        "defaults: {vllm: {current: 0.32.0}}\noverrides: {b200_sxm: {sglang: {current: null}}}\n"
    )
    with pytest.raises(ValueError, match="current.*sglang"):
        resolve_query_version("b200_sxm", "sglang", "current", systems_paths=[str(own)])
    engine = raw["engine"]
    engine["systems_paths"] = [ordinary]
    if requested is None:
        engine.pop("backend_version", None)
    else:
        engine["backend_version"] = requested
    workers = engine["workers"]
    workers["prefill"]["timing"] = {"systems_paths": [str(own)]}
    workers["decode"]["timing"] = {}
    if surface == "predict":
        for worker in workers.values():
            worker["parallelism"].pop("preset", None)
        prediction = {"engine": engine, "traffic": raw["traffic"]}
    else:
        [candidate] = _planner_run(raw).selected_candidates
        assert candidate.metrics["completed_requests"] == 8
        prediction = candidate.prediction_config
    assert _replay(prediction).metrics["completed_requests"] == 8


def _external_fp8_gemma(tmp_path, measured, role, legacy, reservation_mib=0):
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw, _ = _gemma_decode_request(tmp_path, "unknown", synthetic_observations=True)
    for path in (measured / f"data/{_SYSTEM}/attention/vllm/0.32.0").glob("*_attention_perf.parquet"):
        table = pq.read_table(path).to_pydict()
        table["kv_cache_dtype"] = ["fp8"] * len(table["latency"])
        pq.write_table(pa.table(table), path)
    model = raw["engine"]["model"]
    timing = _external_op_config(
        [str(measured)],
        model=model,
        worker_type="aggregated" if role == "agg" else role,
        cuda_graph_reserved_bytes=reservation_mib << 20,
    )
    if legacy:
        timing = _legacy_external_config(timing)
        timing["kv_cache_dtype"] = "fp8"
    else:
        timing["kvcache_quant_mode"] = "fp8"
    return model, timing


@pytest.mark.parametrize("blocks", [None, 1024])
@pytest.mark.parametrize("legacy", [False, True])
def test_saved_external_fp8_transfer_matches_scoring(tmp_path, synthetic_gemma_alias_data, blocks, legacy):
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.replay import ReplaySpec
    from aisim.sweeper.search import Sweeper

    model, timing = _external_fp8_gemma(tmp_path, synthetic_gemma_alias_data, "prefill", legacy)
    config = _external_sdk_search(
        timing,
        model_name=model,
        systems_paths=[str(synthetic_gemma_alias_data)],
        context_length=512,
        prefill_num_gpu_blocks=blocks,
        kv_transfer_bytes_per_token="auto",
        kv_transfer_bandwidth=1.0,
        workload={"isl": 384, "osl": 16, "request_count": 8, "concurrency": 4},
    )
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    saved = json.loads(json.dumps(candidate.config))
    deployment = build_backend_deployment(saved, backend_version=saved["backend_version"])
    runner = EngineReplayRunnerFactory().create(0)
    try:
        replay = runner.run(
            ReplaySpec(
                deployment,
                config.workload.model_dump(mode="json"),
                config.goal.model_dump(mode="json"),
                concurrency=saved["concurrency"],
            )
        )
    finally:
        runner.close()
    assert replay.metrics["completed_requests"] == 8
    assert replay.metrics["mean_ttft_ms"] == pytest.approx(candidate.metrics["mean_ttft_ms"])
    # Two layers, K and V, eight heads, 128 dimensions and one FP8 byte.
    for args in (deployment.prefill_engine_args, deployment.decode_engine_args):
        assert args["kv_transfer_bytes_per_token"] == 4096


@pytest.mark.parametrize("role", ["agg", "prefill", "decode"])
@pytest.mark.parametrize(("legacy", "reservation_mib"), [(False, 0), (True, 0), (False, 340)])
def test_external_fp8_capacity_matches_deployment(tmp_path, synthetic_gemma_alias_data, role, legacy, reservation_mib):
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.search import Sweeper

    measured = synthetic_gemma_alias_data
    model, timing = _external_fp8_gemma(tmp_path, measured, role, legacy, reservation_mib)
    fields = {
        "model_name": model,
        "context_length": 2048 if reservation_mib else 512,
        f"{role}_num_gpu_blocks": None,
        f"{role}_gpu_memory_utilization": [0.03002],
        f"{role}_max_num_batched_tokens": [4096],
        f"{role}_max_num_seqs": [256],
    }
    if role == "agg":
        fields.update(deployment_mode=["agg"], gpu_budget=1, parallel_configs=[{"tp": 1}], agg_block_size=_BLOCK)
    config = _external_sdk_search(
        timing,
        role=role,
        systems_paths=[str(measured)],
        workload={"isl": 384, "osl": 16, "request_count": 8, "kv_load_ratio": 0.01},
        **fields,
    )
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [candidate.reason for candidate in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    deployment = build_backend_deployment(candidate.config, backend_version=candidate.config["backend_version"])
    blocks = getattr(deployment, f"{role}_engine_args")["num_gpu_blocks"]
    assert candidate.config[f"{role}_kv_capacity_tokens"] == blocks * _BLOCK
    # Two layers x K/V x 8 heads x 128 x 1 byte = 4096 bytes/token.
    # The 4096-token scheduler leaves 90,728 raw tokens. Reserving 340 MiB
    # removes 87,040 tokens. Floor each budget to whole 16-token pages.
    assert blocks == (230 if reservation_mib else 5670)


@pytest.mark.parametrize("publish", [False, True])
def test_afd_reused_resolver_refreshes_skipped_hardware(tmp_path, synthetic_alias_data, publish):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    worker = engine["workers"]["decode"]
    engine.update(mode="aggregated", workers={"aggregated": worker})
    for name in ("n_a_nodes", "n_f_nodes"):
        worker["afd"].pop(name)
    raw["optimizer"].update(max_trials=1, seed=42)
    shutil.copytree(timing / "data" / _SYSTEM, hardware / "waiting")
    [candidate] = _planner_run(raw).selected_candidates
    space = _space(raw)
    resolver = ForwardPassEstimatorResolver(space)

    def selected(check):
        sample = deepcopy(candidate.config)
        resolved = check.resolve_candidate(sample)
        assert check.resolve_afd_version(sample, resolved) == "0.5.23"
        return sample["afd_selected_systems_paths"]["aggregated"]

    assert selected(resolver) == [str(timing)]
    path = hardware / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    if publish:
        # New tables become available without a hardware or policy edit.
        shutil.copytree(hardware / "waiting", hardware / spec["data_dir"], dirs_exist_ok=True)
    else:
        spec["data_dir"] = "waiting"
        path.write_text(yaml.safe_dump(spec))
    assert selected(ForwardPassEstimatorResolver(space)) == [str(hardware)]
    assert selected(resolver) == [str(hardware)]


def _ordinary_prefill_snapshot_decode(tmp_path, release):
    raw, hardware = _mixed_fixed_aggregate_request(tmp_path, "fixed")
    ordinary = _ordinary_policy(tmp_path, release)
    workers = raw["engine"]["workers"]
    workers["prefill"]["timing"] = {"estimation_mode": "op_level", "systems_paths": [str(hardware), ordinary]}
    for role in ("aggregated", "prefill"):
        workers[role]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    return raw


@pytest.mark.parametrize("release", ["0.26.0", "0.32.0"])
@pytest.mark.parametrize("capacity_settled", ["multi_root", "single_root", "fixed_blocks"])
def test_known_snapshot_conflict_pruned_before_branch_budget(
    tmp_path, synthetic_gemma_alias_data, release, capacity_settled
):
    raw = _ordinary_prefill_snapshot_decode(tmp_path, release)
    prefill = raw["engine"]["workers"]["prefill"]
    if capacity_settled == "single_root":
        prefill["timing"]["systems_paths"].pop(0)
    elif capacity_settled == "fixed_blocks":
        prefill["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 1024}
    expected = {"agg", "disagg"} if release == "0.26.0" else {"agg"}
    raw["optimizer"].update(max_trials=len(expected), seed=42)
    result = _planner_run(raw)
    assert {c.config["deployment_mode"] for c in result.candidates} == expected
    assert all(c.metrics["completed_requests"] == 8 for c in result.candidates)


@pytest.mark.parametrize("publish", [False, True])
def test_ordinary_reused_resolver_refreshes_skipped_hardware(tmp_path, synthetic_gemma_alias_data, publish):
    raw = _ordinary_prefill_snapshot_decode(tmp_path, "0.26.0")
    worker = raw["engine"]["workers"]["prefill"]
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    path = earlier / f"{_SYSTEM}.yaml"
    shutil.copy(synthetic_gemma_alias_data / path.name, path)
    (earlier / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    shutil.copytree(synthetic_gemma_alias_data / "data" / _SYSTEM, earlier / "waiting")
    worker["timing"]["systems_paths"][0] = str(earlier)
    result = _planner_run(raw)
    sample = next(c.config for c in result.candidates if c.config["deployment_mode"] == "disagg")
    space = _space(raw)
    resolver = ForwardPassEstimatorResolver(space)
    assert resolver.resolve_candidate(sample)["prefill"].backend_version == "0.26.0"
    spec = yaml.safe_load(path.read_text())
    if publish:
        # New tables become available without a hardware or policy edit.
        shutil.copytree(earlier / "waiting", earlier / spec["data_dir"], dirs_exist_ok=True)
    else:
        spec["data_dir"] = "waiting"
        path.write_text(yaml.safe_dump(spec))
    for check in (ForwardPassEstimatorResolver(space), resolver):
        with pytest.raises(ForwardPassEstimatorResolutionError, match="inconsistent backend versions"):
            check.resolve_candidate(sample)


@pytest.mark.parametrize("legacy", [False, True])
def test_external_fp8_weights_use_the_same_capacity_for_load_and_deployment(
    tmp_path, synthetic_gemma_alias_data, legacy
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.search import Sweeper

    raw, _ = _gemma_decode_request(tmp_path, "unknown", synthetic_observations=True)
    measured = synthetic_gemma_alias_data
    gemm = measured / f"data/{_SYSTEM}/gemm/vllm/0.32.0/gemm_perf.parquet"
    table = pq.read_table(gemm).to_pydict()
    table["gemm_dtype"] = ["fp8"] * len(table["latency"])
    pq.write_table(pa.table(table), gemm)
    timing = _external_op_config(
        [str(measured)], model=raw["engine"]["model"], worker_type="aggregated", cuda_graph_reserved_bytes=340 << 20
    )
    if legacy:
        timing = _legacy_external_config(timing)
        timing["gemm_dtype"] = "fp8"
    else:
        timing["gemm_quant_mode"] = "fp8"
    config = _external_sdk_search(
        timing,
        role="agg",
        model_name=raw["engine"]["model"],
        deployment_mode=["agg"],
        gpu_budget=1,
        parallel_configs=[{"tp": 1}],
        systems_paths=[str(measured)],
        context_length=2048,
        agg_num_gpu_blocks=None,
        agg_block_size=_BLOCK,
        agg_gpu_memory_utilization=[0.03002],
        agg_max_num_batched_tokens=[4096],
        agg_max_num_seqs=[256],
        workload={"isl": 1920, "osl": 16, "request_count": 8, "kv_load_ratio": 1.0},
    )
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [c.reason for c in result.candidates]
    [candidate] = result.selected_candidates
    deployment = build_backend_deployment(candidate.config, backend_version=candidate.config["backend_version"])
    # FP8 GEMM halves the two-layer fixture's matrix weights. The extra
    # 20 MiB holds 2,560 BF16 KV tokens (8,192 bytes/token), lifting the
    # 1,840-token BF16 budget to 4,400 whole-page tokens.
    assert candidate.config["agg_kv_capacity_tokens"] == deployment.agg_engine_args["num_gpu_blocks"] * _BLOCK == 4400
    assert candidate.config["concurrency"] == 2
    assert candidate.metrics["completed_requests"] == 8


@pytest.mark.parametrize("packed,policy_memory", [(False, None), (True, None), (True, 136), (True, 144)])
@pytest.mark.parametrize("explicit_pin", [False, True])
def test_external_fp8_snapshot_memory_controls_survive_preflight(
    tmp_path, synthetic_gemma_alias_data, monkeypatch, packed, policy_memory, explicit_pin
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    raw, _ = _gemma_decode_request(tmp_path, "unknown", synthetic_observations=True)
    model = raw["engine"]["model"]
    for path in (synthetic_gemma_alias_data / f"data/{_SYSTEM}/attention/vllm/0.32.0").glob("*_attention_perf.parquet"):
        table = pq.read_table(path).to_pydict()
        table["kv_cache_dtype"] = ["fp8"] * len(table["latency"])
        pq.write_table(pa.table(table), path)
    fitted = _calibrate(
        _native(
            "aggregated",
            model=model,
            backend_version="0.32.0",
            kvcache_quant_mode="fp8",
            systems_paths=(str(synthetic_gemma_alias_data),),
        ),
        "aggregated",
    )
    snapshot = _moved(fitted, tmp_path, "fp8-aggregate", include_perf_db=packed)
    policy_root = str(synthetic_gemma_alias_data)
    if policy_memory is not None:
        # Caller policy names the saved release as previous. The packed
        # systems directory names it as current and owns the hardware size.
        policy_root = _hardware_policy(tmp_path, "0.30.0")
        (Path(policy_root) / "query_versions.yaml").write_text(
            "defaults: {vllm: {current: 0.30.0, previous: 0.32.0}}\n"
        )
        path = Path(policy_root) / f"{_SYSTEM}.yaml"
        hardware = yaml.safe_load(path.read_text())
        hardware["gpu"]["mem_capacity"] = policy_memory * (1 << 30)
        path.write_text(yaml.safe_dump(hardware))
    timing = {
        **_snapshot_config(snapshot),
        "systems_paths": [policy_root],
        "cuda_graph_reserved_bytes": 340 << 20,
    }
    if explicit_pin:
        # This verified publication has only vLLM 1.0. Snapshot capacity and
        # replay must keep their saved hardware and 0.32.0 operation data.
        monkeypatch.setenv("AISIM_DATA_LOCAL", str(tmp_path / "native-published"))
        monkeypatch.setenv("AISIM_DATA_CATEGORIES", "op-latency")
    config = _external_sdk_search(
        timing,
        role="agg",
        model_name=model,
        deployment_mode=["agg"],
        gpu_budget=1,
        parallel_configs=[{"tp": 1}],
        systems_paths=[policy_root],
        backend_version="previous" if policy_memory is not None else "current",
        context_length=4096 if policy_memory == 144 else 2048,
        agg_num_gpu_blocks=None,
        agg_block_size=_BLOCK,
        agg_gpu_memory_utilization=[0.03002],
        agg_max_num_batched_tokens=[4096],
        agg_max_num_seqs=[256],
        workload={"isl": 1920, "osl": 16, "request_count": 8, "kv_load_ratio": 1.0},
    )
    if policy_memory == 144:
        from aisim.sweeper.model_hw import NoViableParallelConfig

        # Packed hardware holds 3,680 usable tokens, even when the caller's
        # policy root advertises enough memory for a 4,096-token context.
        with pytest.raises(NoViableParallelConfig):
            Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
        return
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [c.reason for c in result.candidates]
    [candidate] = result.selected_candidates
    deployment = build_backend_deployment(candidate.config, backend_version=candidate.config["backend_version"])
    # Same two-layer FP8 KV oracle as test_external_fp8_capacity_matches_deployment.
    assert candidate.config["agg_kv_capacity_tokens"] == deployment.agg_engine_args["num_gpu_blocks"] * _BLOCK == 3680
    assert candidate.metrics["completed_requests"] == 8


def _aggregate_afd(raw):
    engine = raw["engine"]
    worker = engine["workers"]["decode"]
    engine.update(mode="aggregated", workers={"aggregated": worker})
    for name in ("n_a_nodes", "n_f_nodes"):
        worker["afd"].pop(name)
    raw["optimizer"].update(max_trials=1, seed=42)
    return worker


@pytest.mark.parametrize("requested", ["current", "0.5.23"])
@pytest.mark.parametrize("paths", ["single", "multiple", "different_policy", "default"])
def test_afd_dataset_selection_survives_export_and_pin_changes(
    tmp_path, synthetic_alias_data, monkeypatch, requested, paths
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tests.unit.data.test_op_publish import _build

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    _widen_afd_fixture(raw, timing)
    path = timing / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["node"]["num_gpus_per_node"] = 8
    path.write_text(yaml.safe_dump(spec))
    worker["afd"].update(a_batch_size=18, num_microbatches=3)
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 16
    worker["timing"]["systems_paths"] = [str(timing), str(hardware)]
    raw["engine"]["backend_version"] = requested
    first, second = tmp_path / "first-afd-publish", tmp_path / "second-afd-publish"
    shutil.copy(synthetic_alias_data / "perf_data_reuse_manifest.yaml", timing)
    (timing / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {sglang: {current: 0.5.23, previous: 0.5.21}}\noverrides: {}\n"
    )
    _build(timing, first)
    gemm = timing / f"data/{_SYSTEM}/gemm/sglang/0.5.23/gemm_perf.parquet"
    table = pq.read_table(gemm).to_pydict()
    table["latency"] = [10 * value for value in table["latency"]]
    pq.write_table(pa.table(table), gemm)
    _build(timing, second)
    if paths != "multiple":
        worker["timing"]["systems_paths"] = [str(timing)]
    if paths == "different_policy":
        (timing / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.21, previous: 0.5.23}}\n")
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL")
    monkeypatch.delenv("AISIM_DATASET", raising=False)
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(first))
    [candidate] = _planner_run(raw).selected_candidates
    # Predict from authored roots must use the same pin as Recommend and its
    # export, even when local tables or their alias policy have since changed.
    prediction = deepcopy(candidate.prediction_config)
    prediction["engine"]["backend_version"] = requested
    prediction["engine"]["workers"]["aggregated"]["timing"]["systems_paths"] = worker["timing"]["systems_paths"]
    if paths == "default":
        # The complete local pin supplies the pools. The authored default
        # would require a separate, unavailable dataset on this offline host.
        prediction["engine"]["workers"]["aggregated"]["timing"]["systems_paths"] = ["default"]
        monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cold-default"))
    direct = _replay(prediction)
    assert direct.metrics["completed_requests"] == candidate.metrics["completed_requests"] == 8
    assert direct.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]
    sample = deepcopy(candidate.config)
    resolver = ForwardPassEstimatorResolver(_space(raw))

    def select(check):
        assert check.resolve_afd_version(sample, check.resolve_candidate(sample)) == "0.5.23"
        return sample["afd_selected_systems_paths"]["aggregated"]

    initial = select(resolver)
    assert select(resolver) == initial
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(second))
    changed = select(resolver)
    assert changed != initial
    assert select(ForwardPassEstimatorResolver(_space(raw))) == changed
    [updated] = _planner_run(raw).selected_candidates
    exported = _replay(updated.prediction_config)
    assert exported.metrics["completed_requests"] == updated.metrics["completed_requests"] == 8
    assert exported.metrics["mean_tpot_ms"] == updated.metrics["mean_tpot_ms"]
    assert updated.metrics["mean_tpot_ms"] > candidate.metrics["mean_tpot_ms"]


@pytest.mark.parametrize(
    ("tp", "limit", "reverse"),
    [(2, 10000, False), (1, 1, False), ([1, 8], 10000, False), (2, 10000, True), ([1, 8], 10000, True)],
)
def test_afd_unused_widths_do_not_abort_selectable_layouts(tmp_path, synthetic_alias_data, tp, limit, reverse):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    path = timing / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["node"]["num_gpus_per_node"] = 8
    path.write_text(yaml.safe_dump(spec))
    worker["timing"]["systems_paths"] = [str(timing), str(hardware)]
    if reverse:
        worker["timing"]["systems_paths"].reverse()
    _widen_afd_fixture(raw, timing)
    worker["afd"].update(tp_a={"choices": tp} if isinstance(tp, list) else tp, a_batch_size=18, num_microbatches=3)
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 16
    raw["optimizer"].update(max_trials=4 if isinstance(tp, list) else 1)
    raw["optimization"]["max_topology_candidates"] = limit
    result = _planner_run(raw)
    assert result.selected_candidates, [c.reason for c in result.candidates]
    assert all(c.metrics["completed_requests"] == 8 for c in result.selected_candidates)
    assert all(c.config["afd_roles"]["aggregated"]["gpus_per_node"] == 8 for c in result.selected_candidates)


@pytest.mark.parametrize("case", ["log_tp", "unreadable"])
def test_afd_widths_follow_measured_hardware(tmp_path, synthetic_alias_data, monkeypatch, case):
    from aisim.sweeper.search import Sweeper
    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.sdk import perf_database

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    _widen_afd_fixture(raw, timing)
    path = timing / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["node"]["num_gpus_per_node"] = 8
    path.write_text(yaml.safe_dump(spec))
    worker["timing"]["systems_paths"] = [str(timing), str(hardware)]
    worker["afd"].update(tp_a=2, a_batch_size=18, num_microbatches=3)
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 16
    if case == "log_tp":
        worker["timing"]["systems_paths"].reverse()
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    denied = []
    if case == "log_tp":
        space = config.search_space
        space.afd_roles["aggregated"]["afd"].pop("tp_a", None)
        space.parallel_independent_by_mode.setdefault("agg", {})["tp"] = None
        space.parallel_custom_configs_by_mode.get("agg", {}).pop("agg", None)
        space.parallel_independent_log_ranges_by_mode.setdefault("agg", {})["tp"] = (2, 8)
        config.search_space = SearchSpace.model_validate(space.model_dump())

        [branch] = enumerate_branches(config)
        assert {topology.a_tp_size for topology in branch.parallel_configs} == {2, 4, 8}
    else:
        read = perf_database._read_system_spec_from_paths

        def read_spec(roots, name):
            if roots == (str(hardware),):
                denied.append(name)
                raise PermissionError(str(hardware))
            return read(roots, name)

        monkeypatch.setattr(perf_database, "_read_system_spec_from_paths", read_spec)
    [candidate] = (
        Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config).selected_candidates
    )
    assert candidate.metrics["completed_requests"] == 8
    assert candidate.config["afd_roles"]["aggregated"]["gpus_per_node"] == 8
    assert candidate.config["afd_roles"]["aggregated"]["a_tp_size"] in (2, 4, 8)
    if case == "unreadable":
        assert denied


def test_afd_skips_unready_tp_but_keeps_measured_sibling(tmp_path, synthetic_alias_data, monkeypatch):
    from types import SimpleNamespace

    from aisim.sweeper.search import Sweeper

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    _widen_afd_fixture(raw, timing)
    for root, width in ((hardware, 4), (timing, 8)):
        path = root / f"{_SYSTEM}.yaml"
        spec = yaml.safe_load(path.read_text())
        spec["node"]["num_gpus_per_node"] = width
        path.write_text(yaml.safe_dump(spec))
    worker["timing"]["systems_paths"] = [str(hardware), str(timing)]
    worker["afd"].update(tp_a={"choices": [1, 8]}, a_batch_size=18, num_microbatches=3)
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 16
    native = RustForwardPassPerfModel.best_available
    refused = []

    def without_eight(request, *args, **kwargs):
        if request.afd_pool_role == "a" and request.tp == 8:
            refused.append(request.tp)
            return SimpleNamespace(diagnostics=lambda: {"readiness": "unready", "provenance": {}}, close=lambda: None)
        return native(request, *args, **kwargs)

    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", staticmethod(without_eight))
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    [candidate] = (
        Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config).selected_candidates
    )
    assert refused
    assert candidate.metrics["completed_requests"] == 8
    assert candidate.config["afd_roles"]["aggregated"]["gpus_per_node"] == 8
    assert candidate.config["afd_roles"]["aggregated"]["a_tp_size"] == 1


def test_afd_resolver_does_not_store_mismatched_revision(tmp_path, synthetic_alias_data, monkeypatch):
    from aisim.sweeper import forward_pass_estimator as fpe

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    _aggregate_afd(raw)
    shutil.copytree(timing / "data" / _SYSTEM, hardware / "waiting")
    [candidate] = _planner_run(raw).selected_candidates
    resolver = ForwardPassEstimatorResolver(_space(raw))
    path = hardware / f"{_SYSTEM}.yaml"
    original = path.read_bytes()
    spec = yaml.safe_load(original)
    spec["data_dir"] = "waiting"
    native = fpe.resolve_afd_selection

    def change_before_resolution(*args, **kwargs):
        path.write_text(yaml.safe_dump(spec))
        return native(*args, **kwargs)

    def selected():
        sample = deepcopy(candidate.config)
        assert resolver.resolve_afd_version(sample, resolver.resolve_candidate(sample)) == "0.5.23"
        return sample["afd_selected_systems_paths"]["aggregated"]

    with monkeypatch.context() as m:
        m.setattr(fpe, "resolve_afd_selection", change_before_resolution)
        assert selected() == [str(hardware)]
    path.write_bytes(original)
    assert selected() == [str(timing)]


def test_afd_width_discovery_refreshes_between_plans(tmp_path, synthetic_alias_data):
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk.perf_database import load_system_spec

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    _widen_afd_fixture(raw, timing)
    worker["timing"]["systems_paths"] = [str(timing), str(hardware)]
    path = timing / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["node"]["num_gpus_per_node"] = 2
    path.write_text(yaml.safe_dump(spec))
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 4
    assert load_system_spec(_SYSTEM, systems_paths=[str(timing)])["node"]["num_gpus_per_node"] == 2

    def run():
        config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        return Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)

    assert run().selected_candidates[0].metrics["completed_requests"] == 8
    spec["node"]["num_gpus_per_node"] = 1
    path.write_text(yaml.safe_dump(spec))
    other = yaml.safe_load((hardware / path.name).read_text())
    other["node"]["num_gpus_per_node"] = 4
    (hardware / path.name).write_text(yaml.safe_dump(other))
    [candidate] = run().selected_candidates
    assert candidate.config["afd_roles"]["aggregated"]["gpus_per_node"] == 1
    assert candidate.metrics["completed_requests"] == 8


def test_unreadable_unused_hardware_bypasses_resolver_cache(tmp_path, synthetic_gemma_alias_data, monkeypatch):
    raw = _ordinary_prefill_snapshot_decode(tmp_path, "0.32.0")
    # Use ordinary aggregate timing only, with a working primary and an
    # unreadable fallback. Core never needs to open that fallback.
    engine = raw["engine"]
    worker = engine["workers"]["prefill"]
    roots = worker["timing"]["systems_paths"]
    worker["timing"]["systems_paths"] = roots[::-1]
    engine.update(mode="aggregated", workers={"aggregated": worker})
    engine.pop("kv_transfer", None)
    raw["optimizer"].update(max_trials=1, seed=42)
    fallback = Path(roots[0]) / f"{_SYSTEM}.yaml"
    original = Path.read_bytes

    def read(path):
        if path == fallback:
            raise PermissionError(str(path))
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    result = _planner_run(raw)
    [candidate] = result.selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    resolver = ForwardPassEstimatorResolver(_space(raw))
    for _ in range(2):
        assert resolver.resolve_candidate(deepcopy(candidate.config))["agg"].backend_version == "0.32.0"
        assert not resolver._resolved


def test_afd_mutable_dataset_pin_does_not_cache_selection(tmp_path, synthetic_alias_data, monkeypatch):
    from aisim.sweeper import forward_pass_estimator as fpe
    from aisim_core import data
    from aisim_core.data.ensure import DataPin

    raw, _, _ = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    _aggregate_afd(raw)
    [candidate] = _planner_run(raw).selected_candidates
    resolver = ForwardPassEstimatorResolver(_space(raw))
    pin_from_environment = data.ensure.pin_from_environment
    native_select = fpe.resolve_afd_selection
    selections = []

    def select(*args, **kwargs):
        # A mutable remote ref cannot identify a reusable local selection.
        # Keep the actual native probes on the offline synthetic publication.
        with monkeypatch.context() as context:
            context.setattr(data.ensure, "pin_from_environment", pin_from_environment)
            result = native_select(*args, **kwargs)
        selections.append(result)
        return result

    monkeypatch.setattr(data.ensure, "pin_from_environment", lambda: DataPin(repo="test/data", revision="main"))
    monkeypatch.setattr(fpe, "resolve_afd_selection", select)
    for _ in range(2):
        sample = deepcopy(candidate.config)
        assert resolver.resolve_afd_version(sample, {}) == "0.5.23"
        assert not resolver._afd_versions
    assert len(selections) == 2


def _widen_afd_fixture(raw, timing):
    """Enough attention heads and experts for the 1/2/4/8-GPU test layouts."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    model = Path(raw["engine"]["model"])
    wider = model.with_name("wide-moe")
    shutil.copytree(model, wider)
    raw["engine"]["model"] = str(wider)
    path = wider / "config.json"
    config = json.loads(path.read_text())
    config.update(hidden_size=32, num_attention_heads=8, num_key_value_heads=8, num_experts=8)
    path.write_text(json.dumps(config))
    raw["engine"]["workers"]["aggregated"]["afd"]["f_moe_ep_size"] = "f_gpu_count"
    moe = timing / f"data/{_SYSTEM}/moe/sglang/0.5.23/moe_perf.parquet"
    rows = pq.read_table(moe).to_pylist()
    pq.write_table(
        pa.Table.from_pylist(
            [{**row, "hidden_size": 32, "num_experts": 8, "moe_ep_size": ep} for row in rows for ep in (1, 2, 4, 8)]
        ),
        moe,
    )
    spec = yaml.safe_load((timing / f"{_SYSTEM}.yaml").read_text())
    nccl = timing / f"data/{_SYSTEM}/comm/nccl/{spec['misc']['nccl_version']}/nccl_perf.parquet"
    nccl.parent.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"nccl_dtype": "half", "op_name": op, "num_gpus": width, "message_size": size, "latency": 0.001}
                for op in ("all_reduce", "all_gather", "reduce_scatter", "alltoall")
                for width in (2, 4, 8)
                for size in (1, 1 << 20)
            ]
        ),
        nccl,
    )
    custom = timing / f"data/{_SYSTEM}/comm/sglang/0.5.23/custom_allreduce_perf.parquet"
    custom.parent.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"num_gpus": width, "message_size": size, "latency": 0.001}
                for width in (2, 4, 8)
                for size in (1, 1 << 20)
            ]
        ),
        custom,
    )


@pytest.mark.parametrize("requested", ["current", "0.5.23"])
@pytest.mark.parametrize("single_layout", [False, True])
def test_afd_real_incompatible_tp_keeps_viable_sibling(tmp_path, synthetic_alias_data, requested, single_layout):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    _widen_afd_fixture(raw, timing)
    model = Path(raw["engine"]["model"])
    config = json.loads((model / "config.json").read_text())
    config.update(num_attention_heads=2, num_key_value_heads=2, head_dim=4)
    (model / "config.json").write_text(json.dumps(config))
    path = timing / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["node"]["num_gpus_per_node"] = 8
    path.write_text(yaml.safe_dump(spec))
    worker["timing"]["systems_paths"] = [str(timing)] if single_layout else [str(timing), str(hardware)]
    raw["optimization"]["max_topology_candidates"] = 1
    worker["afd"].update(a_batch_size=18, num_microbatches=3, tp_a=1)
    raw["engine"]["backend_version"] = requested
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 16
    # Prove that the production constructor, rather than a mocked readiness
    # result, rejects this shape on the measured root.
    with pytest.raises(ValueError, match="num_heads 2 should be divisible by tp_size 8"):
        RustForwardPassPerfModel.best_available(
            ForwardPassPerfModelConfig(
                model=str(model),
                system=_SYSTEM,
                backend="sglang",
                backend_version="0.5.23",
                worker_type="aggregated",
                tp=8,
                afd_pool_role="a",
                afd_routing_location="a",
                estimation_mode="op_level",
                systems_paths=(str(timing),),
            )
        )
    result = _planner_run(raw)
    assert result.selected_candidates, [candidate.reason for candidate in result.candidates]
    [control] = result.selected_candidates
    worker["afd"]["tp_a"] = {"choices": [1, 8]}
    result = _planner_run(raw)
    assert result.selected_candidates, [candidate.reason for candidate in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["afd_roles"]["aggregated"]["a_tp_size"] == 1
    assert candidate.metrics["completed_requests"] == control.metrics["completed_requests"] == 8
    assert candidate.metrics["mean_tpot_ms"] == control.metrics["mean_tpot_ms"]
    # A malformed policy on the selected root must still fail, not disappear
    # behind topology pruning.
    (timing / "query_versions.yaml").write_text("defaults: {sglang: {current: current}}\n")
    if single_layout:
        # With no competing layout, policy validation occurs during candidate
        # construction or replay. The public planner reports the refusal there.
        result = _planner_run(raw)
        assert not result.selected_candidates
        [rejected] = result.candidates
        assert "invalid version policy" in rejected.reason
    else:
        with pytest.raises((ValueError, RuntimeError), match="invalid.*(version policy|current slot)"):
            _planner_run(raw)


@pytest.mark.parametrize("source", ["sdk_defaults", "pin"])
def test_afd_layouts_use_effective_roots(tmp_path, synthetic_alias_data, monkeypatch, source):
    from aisim.recommend import _candidate_prediction
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk import perf_database
    from tests.unit.data.test_op_publish import _build

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    _widen_afd_fixture(raw, timing)
    path = timing / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["node"]["num_gpus_per_node"] = 8
    path.write_text(yaml.safe_dump(spec))
    worker["afd"].update(tp_a=2, a_batch_size=18, num_microbatches=3)
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 16
    raw["engine"]["backend_version"] = "current"
    if source == "sdk_defaults":
        previous = perf_database.explicit_systems_paths()
        perf_database.set_systems_paths([str(hardware), str(timing)])
        worker["timing"].pop("systems_paths")
        raw["engine"].pop("systems_paths")
    else:
        shutil.copy(synthetic_alias_data / "perf_data_reuse_manifest.yaml", timing)
        (timing / "query_versions.yaml").write_text(
            "schema_version: 1\ndefaults: {sglang: {current: 0.5.23, previous: 0.5.21}}\noverrides: {}\n"
        )
        published = tmp_path / "layout-publish"
        _build(timing, published)
        spec["node"]["num_gpus_per_node"] = 2
        path.write_text(yaml.safe_dump(spec))
        worker["timing"]["systems_paths"] = [str(hardware), str(timing)]
        monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL")
        monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    try:
        # Exercise the in-process SDK that owns set_systems_paths. The supervised
        # public entry point starts a separate interpreter with its own defaults.
        public = CoreRecommendationConfig.model_validate(raw)
        config = recommendation_to_sweeper(public)
        result = Sweeper(
            runner_factory=EngineReplayRunnerFactory(),
            show_progress=False,
            prediction_config_factory=lambda sample, spec: _candidate_prediction(
                public, sample, spec, adapter_sections={}
            ),
        ).run(config)
    finally:
        if source == "sdk_defaults":
            perf_database.restore_systems_paths(previous)
    assert result.selected_candidates, [candidate.reason for candidate in result.candidates]
    [candidate] = result.selected_candidates
    topology = candidate.config["afd_roles"]["aggregated"]
    assert topology["gpus_per_node"] == topology["f_gpus_per_node"] == 8
    assert candidate.metrics["completed_requests"] == 8
    assert _replay(candidate.prediction_config).metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]


def _ordinary_aggregate_sample(roots):
    space = SearchSpace(
        model_name=_MODEL,
        hardware_sku=_SYSTEM,
        backend=["vllm"],
        backend_version="0.32.0",
        deployment_mode=["agg"],
        gpu_budget=1,
        systems_paths=[str(root) for root in roots],
        estimation_mode="op_level",
    )
    sample = dict(
        deployment_mode="agg",
        backend="vllm",
        hardware_sku=_SYSTEM,
        tp=1,
        pp=1,
        attention_dp=1,
        moe_tp=1,
        moe_ep=1,
        agg_block_size=_BLOCK,
    )
    return space, sample


def _resolved_aggregate_replay(spec):
    raw = _request(None)
    raw["engine"].update(
        model=_MODEL,
        backend="vllm",
        backend_version=spec.backend_version,
        systems_paths=spec.config["systems_paths"],
    )
    raw["engine"]["workers"]["aggregated"].update(
        parallelism={name: value for name, value in _DECODE_SHAPE.items() if name != "preset"},
        timing={"estimation_mode": "op_level"},
        kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
    )
    return _replay({"engine": raw["engine"], "traffic": raw["traffic"]})


@pytest.mark.parametrize("admitted", [False, True])
def test_literal_resolver_refreshes_root_admission(tmp_path, synthetic_alias_data, admitted):
    import pyarrow as pa
    import pyarrow.parquet as pq

    first = tmp_path / "first-literal"
    shutil.copytree(synthetic_alias_data, first)
    gemm = first / f"data/{_SYSTEM}/gemm/vllm/0.32.0/gemm_perf.parquet"
    data = pq.read_table(gemm).to_pydict()
    data["latency"] = [10 * value for value in data["latency"]]
    pq.write_table(pa.table(data), gemm)
    policy = first / "query_versions.yaml"

    def admit(value):
        policy.write_text(f"defaults: {{vllm: {{current: {'0.32.0' if value else '0.34.0'}}}}}\n")

    space, sample = _ordinary_aggregate_sample([first, synthetic_alias_data])
    resolver = ForwardPassEstimatorResolver(space)
    admit(admitted)
    before = resolver.resolve_candidate(sample)["agg"]
    assert before.config["systems_paths"] == [str(first if admitted else synthetic_alias_data)]
    initial = _resolved_aggregate_replay(before)
    admit(not admitted)
    fresh = ForwardPassEstimatorResolver(space).resolve_candidate(sample)["agg"]
    warm = resolver.resolve_candidate(sample)["agg"]
    assert warm.config == fresh.config
    assert warm.config["systems_paths"] == [str(synthetic_alias_data if admitted else first)]
    changed = _resolved_aggregate_replay(warm)
    assert initial.metrics["completed_requests"] == changed.metrics["completed_requests"] == 8
    before, after = initial.metrics["mean_tpot_ms"], changed.metrics["mean_tpot_ms"]
    if admitted:
        assert after < before
    else:
        assert after > before


@pytest.mark.parametrize("requested", ["current", "0.32.0"])
def test_resolver_refreshes_fleet_dependent_backward_fill(tmp_path, synthetic_alias_data, requested, monkeypatch):
    from aisim_core.sdk import perf_database

    first = tmp_path / "backward-fill"
    shutil.copytree(synthetic_alias_data, first)
    for family in ("gemm", "attention"):
        shutil.rmtree(first / f"data/{_SYSTEM}/{family}/vllm/0.32.0")
    space, sample = _ordinary_aggregate_sample([first, synthetic_alias_data])
    space.backend_version = requested
    resolver = ForwardPassEstimatorResolver(space)
    scan = perf_database._scan_fleet_next
    scans = []

    def counted(*args, **kwargs):
        scans.append(args)
        return scan(*args, **kwargs)

    monkeypatch.setattr(perf_database, "_scan_fleet_next", counted)
    before = resolver.resolve_candidate(sample)["agg"]
    assert before.config["systems_paths"] == [str(first)]
    count = len(scans)
    for _ in range(10):
        assert resolver.resolve_candidate(sample)["agg"].config == before.config
    assert len(scans) == count  # Warm shapes reuse observed fleet dependencies.
    other = yaml.safe_load((first / f"{_SYSTEM}.yaml").read_text())
    other["data_dir"] = "data/other-sku"
    (first / "other-sku.yaml").write_text(yaml.safe_dump(other))
    folder = first / "data/other-sku/gemm/vllm/0.34.0"
    folder.mkdir(parents=True)
    shutil.copy(synthetic_alias_data / f"data/{_SYSTEM}/gemm/vllm/0.32.0/gemm_perf.parquet", folder)
    fresh = ForwardPassEstimatorResolver(space).resolve_candidate(sample)["agg"]
    warm = resolver.resolve_candidate(sample)["agg"]
    assert warm.config == fresh.config
    assert warm.config["systems_paths"] == [str(synthetic_alias_data)]
    assert _resolved_aggregate_replay(warm).metrics["completed_requests"] == 8


def _hide_newer_fleet_drop(patch, root, backend, local_version, newer_version):
    import os

    other = yaml.safe_load((root / f"{_SYSTEM}.yaml").read_text())
    other["data_dir"] = "data/other-sku"
    (root / "other-sku.yaml").write_text(yaml.safe_dump(other))
    sibling = root / f"data/other-sku/gemm/{backend}/{newer_version}"
    shutil.copytree(root / f"data/{_SYSTEM}/gemm/{backend}/{local_version}", sibling)
    listdir = os.listdir

    def hidden(path):
        if Path(path) == sibling:
            raise PermissionError(str(path))
        return listdir(path)

    patch.setattr(os, "listdir", hidden)


def test_next_resolver_retries_after_incomplete_fleet_scan(synthetic_alias_data, monkeypatch):
    root = synthetic_alias_data
    for family in ("gemm", "attention"):
        local = root / f"data/{_SYSTEM}/{family}/vllm/0.32.0"
        shutil.copytree(local, local.with_name("0.34.0"))

    space, sample = _ordinary_aggregate_sample([root])
    space.backend_version = "next"
    resolver = ForwardPassEstimatorResolver(space)
    with monkeypatch.context() as patch:
        _hide_newer_fleet_drop(patch, root, "vllm", "0.34.0", "0.36.0")
        assert resolver.resolve_candidate(sample)["agg"].backend_version == "0.34.0"

    # Nothing on the requested SKU changed. Recovery of the sibling alone
    # must make this resolver agree with a fresh selection and native replay.
    warm = resolver.resolve_candidate(sample)["agg"]
    fresh = ForwardPassEstimatorResolver(space).resolve_candidate(sample)["agg"]
    assert warm.backend_version == fresh.backend_version == "0.36.0"
    assert _resolved_aggregate_replay(warm).metrics["completed_requests"] == 8

    def unexpected_probe(*args, **kwargs):
        pytest.fail("the admitted next selection should be reused")

    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", staticmethod(unexpected_probe))
    assert resolver.resolve_candidate(sample)["agg"].config == warm.config


def test_direct_afd_next_retries_after_incomplete_fleet_scan(tmp_path, synthetic_alias_data, monkeypatch):
    raw, _, root = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    raw["engine"].update(backend_version="current", systems_paths=[str(root)])
    worker["timing"]["systems_paths"] = [str(root)]
    [candidate] = _planner_run(raw).selected_candidates
    space = _space(raw)
    space.backend_version = "next"
    resolver = ForwardPassEstimatorResolver(space)

    def release(resolver):
        sample = deepcopy(candidate.config)
        return resolver.resolve_afd_version(sample, resolver.resolve_candidate(sample))

    with monkeypatch.context() as patch:
        _hide_newer_fleet_drop(patch, root, "sglang", "0.5.23", "0.5.25")
        assert release(resolver) == "0.5.23"
    assert release(resolver) == release(ForwardPassEstimatorResolver(space)) == "0.5.25"


@pytest.mark.parametrize("include_fallback", [False, True])
def test_next_ignores_unused_fallback_until_selected(tmp_path, synthetic_alias_data, include_fallback):
    from aisim_core.sdk.perf_database import resolve_query_version

    fallback = tmp_path / "unselected"
    shutil.copytree(synthetic_alias_data, fallback)
    roots = [synthetic_alias_data, fallback] if include_fallback else [synthetic_alias_data]
    space, sample = _ordinary_aggregate_sample(roots)
    space.backend_version = "next"
    before = ForwardPassEstimatorResolver(space).resolve_candidate(sample)["agg"]
    assert before.config["systems_paths"] == [str(synthetic_alias_data)]
    assert before.backend_version == "0.32.0"
    for root in (synthetic_alias_data, fallback):
        for family in ("gemm", "attention"):
            base = root / f"data/{_SYSTEM}/{family}/vllm"
            shutil.copytree(base / "0.32.0", base / "0.34.0")

    # Only a selected root should keep its explicit next admission.
    assert resolve_query_version(_SYSTEM, "vllm", "next", systems_paths=[str(synthetic_alias_data)]) == "0.32.0"
    assert resolve_query_version(_SYSTEM, "vllm", "next", systems_paths=[str(fallback)]) == "0.34.0"


@pytest.mark.parametrize("fixed_blocks", [False, True])
def test_review_afd_companion_previous_selects_before_sizing(tmp_path, synthetic_alias_data, fixed_blocks):
    from aisim.sweeper.search import Sweeper

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    (hardware / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.21}}\n")
    (timing / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.25, previous: 0.5.23}}\n")
    engine = raw["engine"]
    engine.update(backend_version="previous", systems_paths=[str(timing)])
    prefill = engine["workers"]["prefill"]
    prefill["timing"] = {"estimation_mode": "op_level", "systems_paths": [str(hardware), str(timing)]}
    if not fixed_blocks:
        prefill["kv_cache"]["capacity"] = {"memory_fraction": 0.88}
    decode = engine["workers"]["decode"]
    decode["timing"]["systems_paths"] = [str(timing)]
    for name in ("n_a_nodes", "n_f_nodes"):
        decode["afd"].pop(name)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    sdk = config.search_space.model_dump()
    sdk["prefill_timing_model"] = {
        "type": "external",
        "provider": "aic",
        "config": {
            "model": engine["model"],
            "system": _SYSTEM,
            "backend": "sglang",
            "backend_version": "previous",
            "worker_type": "prefill",
            "kv_block_size": 1,
            "estimation_mode": "op_level",
            "systems_paths": [str(hardware), str(timing)],
        },
    }
    sdk["role_estimator_controls"].pop("prefill")
    config.search_space = SearchSpace.model_validate(sdk)
    [candidate] = (
        Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config).selected_candidates
    )
    assert candidate.config["backend_version"] == "0.5.23"
    assert candidate.config["forward_pass_estimators"]["prefill"]["config"]["systems_paths"] == [str(timing)]
    assert candidate.metrics["completed_requests"] == 8


@pytest.mark.parametrize("publish", [False, True])
def test_review_literal_local_directory_tracks_fleet(tmp_path, synthetic_alias_data, monkeypatch, publish):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.sdk import perf_database

    first = tmp_path / "fleet-literal"
    shutil.copytree(synthetic_alias_data, first)
    (first / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.30.0}}\n")
    gemm = first / f"data/{_SYSTEM}/gemm/vllm/0.32.0/gemm_perf.parquet"
    rows = pq.read_table(gemm).to_pydict()
    rows["latency"] = [10 * n for n in rows["latency"]]
    pq.write_table(pa.table(rows), gemm)
    other = yaml.safe_load((first / f"{_SYSTEM}.yaml").read_text())
    other["data_dir"] = "data/other-sku"
    (first / "other-sku.yaml").write_text(yaml.safe_dump(other))
    folder = first / f"data/other-sku/gemm/vllm/{'0.32.0' if publish else '0.34.0'}"

    def add():
        folder.mkdir(parents=True)
        shutil.copy(gemm, folder)

    if not publish:
        add()
    else:
        # A reuse marker counts as a directory, but does not advertise a
        # measured next. Adding a different SKU's data must invalidate it.
        for family in ("gemm", "attention"):
            folder32 = first / f"data/{_SYSTEM}/{family}/vllm/0.32.0"
            shutil.rmtree(folder32)
            folder32.mkdir()
            (folder32 / "SHARED_LAYER_REUSE.txt").write_text("Synthetic backward-fill fixture\n")
    space, sample = _ordinary_aggregate_sample([first, synthetic_alias_data])
    resolver = ForwardPassEstimatorResolver(space)
    before = resolver.resolve_candidate(sample)["agg"]
    assert before.config["systems_paths"] == [str(synthetic_alias_data)]
    scan = perf_database._scan_fleet_next
    scans = []

    def counted(*args, **kwargs):
        scans.append(args)
        return scan(*args, **kwargs)

    monkeypatch.setattr(perf_database, "_scan_fleet_next", counted)
    for _ in range(10):
        assert resolver.resolve_candidate(sample)["agg"].config == before.config
    assert not scans  # A rejected higher-priority root must not rescan per shape.
    initial = _resolved_aggregate_replay(before)
    if publish:
        # Use genuine measurements from the other root beside the marker.
        folder.mkdir(parents=True)
        shutil.copy(synthetic_alias_data / f"data/{_SYSTEM}/gemm/vllm/0.32.0/gemm_perf.parquet", folder)
    else:
        shutil.rmtree(folder)
    # Ask the reused resolver first so a fresh resolver cannot repair its cache.
    warm = resolver.resolve_candidate(sample)["agg"]
    fresh = ForwardPassEstimatorResolver(space).resolve_candidate(sample)["agg"]
    assert warm.config == fresh.config
    assert warm.config["systems_paths"] == [str(first)]
    changed = _resolved_aggregate_replay(warm)
    assert initial.metrics["completed_requests"] == changed.metrics["completed_requests"] == 8
    if not publish:
        assert changed.metrics["mean_tpot_ms"] > initial.metrics["mean_tpot_ms"]
    count = len(scans)
    for _ in range(10):
        assert resolver.resolve_candidate(sample)["agg"].config == warm.config
    assert len(scans) == count


@pytest.mark.parametrize("requested", [None, "current"])
def test_review_ordinary_pd_with_afd_alternative_rechecks_own_capacity(tmp_path, synthetic_alias_data, requested):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data)
    (timing / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.23}}\n")
    engine = raw["engine"]
    engine.update(mode={"choices": ["aggregated", "disaggregated"]}, systems_paths=[str(timing)])
    if requested is None:
        engine.pop("backend_version")
    else:
        engine["backend_version"] = requested
    workers = engine["workers"]
    workers["aggregated"] = workers["decode"]
    for name in ("n_a_nodes", "n_f_nodes"):
        workers["aggregated"]["afd"].pop(name)
    workers["aggregated"]["timing"]["systems_paths"] = [str(timing)]
    workers["decode"] = {
        "parallelism": deepcopy(_DECODE_SHAPE),
        "timing": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        "kv_cache": {"block_size": 1, "capacity": {"memory_fraction": {"choices": [0.88, 0.90]}}},
    }
    workers["prefill"]["timing"]["systems_paths"] = [str(hardware)]
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 2
    raw["optimizer"].update(max_trials=3, seed=42)
    result = _planner_run(raw)
    assert {c.config["deployment_mode"] for c in result.candidates if c.metrics} == {"agg", "disagg"}
    assert result.counts.feasible == 3, [c.reason for c in result.candidates]
    for candidate in result.selected_candidates:
        assert candidate.metrics["completed_requests"] == 8
        assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_review_predict_refreshes_selected_afd_hardware(tmp_path, synthetic_alias_data):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    _widen_afd_fixture(raw, timing)
    worker["afd"].update(n_a_nodes=1, n_f_nodes=1)
    worker["afd"].pop("f_moe_ep_size")
    worker["timing"]["systems_paths"] = [str(timing)]
    path = timing / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["node"]["num_gpus_per_node"] = 2
    path.write_text(yaml.safe_dump(spec))
    prediction = {"engine": raw["engine"], "traffic": raw["traffic"]}
    prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    spec["node"]["num_gpus_per_node"] = 1
    path.write_text(yaml.safe_dump(spec))
    worker["timing"]["systems_paths"] = [str(timing), str(hardware)]
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    topology = deployment.performance_model_metadata["aggregated"]["config"]
    assert topology["a_gpu_count"] == topology["f_gpu_count"] == 1
    assert _replay(prediction).metrics["completed_requests"] == 8


@pytest.mark.parametrize("role", ["aggregated", "decode"])
def test_review_packed_snapshot_export_pins_engine_default(tmp_path, synthetic_alias_data, monkeypatch, role):
    model = _calibrate(_native(role, backend_version="0.32.0"), role)
    snapshot = _moved(model, tmp_path, "packed-default", include_perf_db=True)
    raw = _request(snapshot, mode="aggregated" if role == "aggregated" else "disaggregated", role=role)
    engine = raw["engine"]
    engine.update(backend="vllm", backend_version="current", systems_paths=["default"])
    for worker in engine["workers"].values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    [candidate] = _planner_run(raw).selected_candidates
    assert "default" not in candidate.prediction_config["engine"]["systems_paths"]
    _switch_to_empty_cache(tmp_path, monkeypatch)
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize(
    "bad_yaml",
    [
        "gpu: [broken",
        "- invalid",
        "gpu: {}",
        "node: {num_gpus_per_node: broken}",
        "node: {num_gpus_per_node: null}",
        "node: {num_gpus_per_node: 0}",
    ],
)
def test_review_afd_ignores_malformed_unused_hardware(tmp_path, synthetic_alias_data, bad_yaml):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    worker["timing"]["systems_paths"] = [str(timing), str(hardware)]
    path = hardware / f"{_SYSTEM}.yaml"
    path.write_text(bad_yaml + "\n")
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8
    if bad_yaml == "gpu: [broken":
        # If the corrupt root becomes required, keep its diagnostic.
        prediction = deepcopy(candidate.prediction_config)
        prediction["engine"]["workers"]["aggregated"]["timing"]["systems_paths"] = [str(hardware)]
        with pytest.raises(ValueError, match="invalid hardware YAML"):
            prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))


@pytest.mark.parametrize("requested", ["current", "0.5.23"])
@pytest.mark.parametrize("route", ["predict", "recommend"])
@pytest.mark.parametrize("variant", ["single", "fallback", "split", "explicit"])
def test_afd_transfer_uses_selected_prefill_attention(
    tmp_path, synthetic_alias_data, monkeypatch, route, variant, requested
):
    from aisim import compiler
    from aisim.sweeper import deploy
    from aisim.sweeper.search import Sweeper

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    workers = engine["workers"]
    workers["prefill"], workers["decode"] = workers["decode"], workers["prefill"]
    workers["decode"]["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    engine["backend_version"] = requested
    engine["systems_paths"] = [str(timing)]
    (hardware / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.23, previous: 0.5.21}}\n")
    engine["kv_transfer"] = {"bandwidth_gb_per_second": 50, "bytes_per_token": "auto"}
    if variant == "explicit":
        engine["kv_transfer"]["bytes_per_token"] = 64
    if variant == "single":
        workers["prefill"]["timing"]["systems_paths"] = [str(timing)]
    if variant == "split":
        # A feed-forward source can precede the chosen attention source.
        family = f"data/{_SYSTEM}/moe"
        shutil.copytree(timing / family, hardware / family)
    module = compiler if route == "predict" else deploy
    seen = []
    estimate = module.estimate_kv_bytes_per_token

    def measure(*args, **kwargs):
        if kwargs.get("moe_ep_size") == 1:
            seen.append(tuple(kwargs.get("systems_paths") or ()))
        return estimate(*args, **kwargs)

    monkeypatch.setattr(module, "estimate_kv_bytes_per_token", measure)
    if route == "predict":
        workers["decode"]["parallelism"].pop("preset", None)
        config = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
        deployment = prediction_to_replay_spec(config).backend_deployment
        selected = deployment.performance_model_metadata["prefill"]["estimator"]["systems_paths"]
    else:
        for key in ("n_a_nodes", "n_f_nodes"):
            workers["prefill"]["afd"].pop(key)
        raw["optimizer"].update(max_trials=1, seed=42)
        config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
        assert result.selected_candidates, [c.reason for c in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.metrics["completed_requests"] == 8
        selected = candidate.config.get("afd_selected_systems_paths", {}).get("prefill", [])
    if variant == "split":
        assert selected == [str(hardware), str(timing)], selected
    elif variant != "single":
        assert selected[0] == str(timing), selected
    if variant == "explicit":
        assert not seen
    else:
        assert seen and all(paths and paths[0] == str(timing) for paths in seen), seen


@pytest.mark.parametrize("enabled", [False, True, None])
def test_predict_afd_pin_respects_shared_layer(tmp_path, synthetic_alias_data, monkeypatch, enabled):
    from aisim_core.data.ensure import MissingDataError
    from tests.unit.data.test_op_publish import _build

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    _widen_afd_fixture(raw, timing)
    worker["afd"].update(n_a_nodes=1, n_f_nodes=1, f_moe_ep_size=8, a_batch_size=18, num_microbatches=3)
    spec_path = timing / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    spec["node"]["num_gpus_per_node"] = 8
    spec_path.write_text(yaml.safe_dump(spec))
    worker["timing"]["systems_paths"] = [str(timing)]
    if enabled is not None:
        raw["engine"]["enable_shared_layer"] = enabled
    shutil.copy(synthetic_alias_data / "perf_data_reuse_manifest.yaml", timing)
    (timing / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {sglang: {current: 0.5.23, previous: 0.5.21}}\noverrides: {}\n"
    )
    gemm = timing / f"data/{_SYSTEM}/gemm/sglang"
    shutil.copytree(gemm / "0.5.23", gemm / "0.5.21")
    published = tmp_path / "pinned"
    _build(timing, published)
    # Keep the older version in the catalog but make its donor files unavailable.
    sparse = tmp_path / "offline"
    shutil.copytree(published, sparse, ignore=shutil.ignore_patterns("0.5.21"))
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL")
    monkeypatch.delenv("AISIM_DATASET", raising=False)
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(sparse))
    prediction = {"engine": raw["engine"], "traffic": raw["traffic"]}
    if enabled is False:
        assert _replay(prediction).metrics["completed_requests"] == 8
    else:
        with pytest.raises(MissingDataError, match=r"0\.5\.21"):
            _replay(prediction)


@pytest.mark.parametrize("publish", [False, True])
def test_direct_afd_omitted_refreshes_catalog(tmp_path, synthetic_alias_data, publish):
    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    root = tmp_path / "unversioned"
    shutil.copytree(timing, root, ignore=shutil.ignore_patterns("query_versions.yaml"))
    raw["engine"].pop("backend_version")
    raw["engine"]["systems_paths"] = [str(root)]
    worker["timing"]["systems_paths"] = [str(root)]
    [candidate] = _planner_run(raw).selected_candidates
    space = _space(raw)

    def release(resolver):
        sample = deepcopy(candidate.config)
        return resolver.resolve_afd_version(sample, resolver.resolve_candidate(sample))

    warm = ForwardPassEstimatorResolver(space)
    assert release(warm) == "0.5.23"
    if publish:
        for family in ("gemm", "attention", "moe"):
            src = root / f"data/{_SYSTEM}/{family}/sglang/0.5.23"
            shutil.copytree(src, src.with_name("0.5.25"))
    expected = "0.5.25" if publish else "0.5.23"
    from aisim.sweeper.forward_pass_estimator import resolve_afd_backend_version

    assert resolve_afd_backend_version("sglang", None, ((_SYSTEM, (str(root),)),)) == expected
    assert release(ForwardPassEstimatorResolver(space)) == expected
    assert release(warm) == expected


@pytest.mark.parametrize("variant", ["mixed", "single", "agree", "pinned"])
def test_external_split_release_conflict_scope(tmp_path, synthetic_alias_data, variant):
    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    def saved(role, version):
        fitted = _planner(
            role,
            kinds=(role,),
            system=_SYSTEM,
            backend_version=version,
            tp=1,
            pp=1,
            attention_dp=1,
            synthetic_observations=True,
        )
        config = _snapshot_config(_moved(fitted, tmp_path, role, include_perf_db=False))
        config["systems_paths"] = [str(synthetic_alias_data)]
        return config

    config = _external_sdk_search(
        saved("prefill", "0.32.0"),
        decode_timing_model={
            "type": "external",
            "provider": "aic",
            "config": saved("decode", "0.32.0" if variant == "agree" else "0.35.0"),
        },
        systems_paths=[str(synthetic_alias_data)],
        backend_version=None,
        deployment_mode=["disagg"] if variant == "single" else ["agg", "disagg"],
        parallel_configs=[],
        parallel_configs_by_mode={"disagg": [{"prefill": {"tp": 1}, "decode": {"tp": 1}}]}
        if variant == "pinned"
        else {},
        agg_timing_model={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        agg_num_gpu_blocks=1024,
        agg_block_size=_BLOCK,
    )
    conflict = r"0\.32\.0.*0\.35\.0"
    if variant == "mixed":
        with pytest.warns(UserWarning, match=conflict):
            branches = enumerate_branches(config)
        assert [branch.deployment_mode for branch in branches] == ["agg"]
    elif variant == "agree":
        assert config.search_space.for_deployment_mode("disagg").requested_backend_version("vllm") == "0.32.0"
        assert {b.deployment_mode for b in enumerate_branches(config)} == {"agg", "disagg"}
    else:
        with pytest.raises(ValueError, match=conflict):
            enumerate_branches(config)


@pytest.mark.parametrize("conflict", [False, True])
def test_afd_rejects_only_conflicting_pool_pair(tmp_path, synthetic_alias_data, monkeypatch, conflict):
    from types import SimpleNamespace

    from aisim.sweeper.search import Sweeper

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.21")
    worker = _aggregate_afd(raw)
    _widen_afd_fixture(raw, timing)
    for root, width in ((hardware, 4), (timing, 8)):
        path = root / f"{_SYSTEM}.yaml"
        spec = yaml.safe_load(path.read_text())
        spec["node"]["num_gpus_per_node"] = width
        path.write_text(yaml.safe_dump(spec))
    worker["timing"]["systems_paths"] = [str(hardware), str(timing)]
    worker["afd"].update(tp_a={"choices": [1, 8]} if conflict else 1, a_batch_size=18, num_microbatches=3)
    raw["optimization"]["constraints"]["max_candidate_gpus"] = 16
    native = RustForwardPassPerfModel.best_available
    probes = []

    def split(request, *args, **kwargs):
        if request.afd_pool_role == "a" and request.tp == 8 and conflict:
            probes.append(request.tp)
            fields = {"backend_version": "0.5.21", "systems_paths": [str(hardware)]}
            return SimpleNamespace(
                diagnostics=lambda: {"readiness": "ready", "provenance": {"config": fields}}, close=lambda: None
            )
        return native(request, *args, **kwargs)

    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", staticmethod(split))
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    [candidate] = (
        Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config).selected_candidates
    )
    if conflict:
        assert probes and candidate.config["afd_roles"]["aggregated"]["a_tp_size"] == 1
    assert candidate.metrics["completed_requests"] == 8


@pytest.mark.parametrize("fitted_role", ["prefill", "decode"])
def test_unknown_snapshot_uses_peer_cluster_layout(tmp_path, synthetic_alias_data, fitted_role):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw = _planner_request(None)
    engine = raw["engine"]
    engine.update(backend="vllm", backend_version="0.30.0", systems_paths=[str(synthetic_alias_data)])
    fitted = _planner(
        fitted_role,
        kinds=(fitted_role,),
        system=_SYSTEM,
        backend_version="unknown",
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
    )
    snapshot = _moved(fitted, tmp_path, fitted_role, include_perf_db=False)
    for role in ("prefill", "decode"):
        engine["workers"][role].update(
            parallelism={key: value for key, value in _DECODE_SHAPE.items() if key != "preset"},
            timing={
                "estimation_mode": "fpm_regression",
                "fallback_policy": "deny",
                "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
            }
            if role == fitted_role
            else {"estimation_mode": "op_level"},
            kv_cache={
                "block_size": _BLOCK,
                "capacity": {"type": "fixed", "blocks": 1024},
                "bytes_per_token": 2048,
                "host_offload": {"num_host_blocks": 1024, "scope": "cluster_shared"},
            },
        )
    prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
    spec = prediction_to_replay_spec(prediction)
    deployment = spec.backend_deployment
    aliased = replace(spec, backend_deployment=replace(deployment, backend_version="previous"))
    materialized = _materialize_engine_execution_spec(aliased, trace_block_size=_BLOCK, record_per_request=False)
    ranks = materialized.get("spec", materialized)["engine"]
    assert ranks[fitted_role]["rank"]["timing_model"]["config"]["backend_version"] == "unknown"
    layouts = [ranks[role]["rank"]["native_host_offload"]["kv_layout_id"] for role in ("prefill", "decode")]
    assert layouts[0] == layouts[1]
    assert json.loads(layouts[0])["backend_version"] == "0.30.0"

    def with_explicit_layout(role, layout):
        field = f"{role}_engine_args"
        args = deepcopy(getattr(deployment, field))
        args["native_host_offload"]["kv_layout_id"] = layout
        return replace(aliased, backend_deployment=replace(aliased.backend_deployment, **{field: args}))

    peer = "decode" if fitted_role == "prefill" else "prefill"
    explicit_peer = with_explicit_layout(peer, layouts[0])
    materialized = _materialize_engine_execution_spec(explicit_peer, trace_block_size=_BLOCK, record_per_request=False)
    ranks = materialized.get("spec", materialized)["engine"]
    assert ranks[fitted_role]["rank"]["timing_model"]["config"]["backend_version"] == "unknown"
    assert ranks[fitted_role]["rank"]["native_host_offload"]["kv_layout_id"] == layouts[0]
    assert ranks[peer]["rank"]["native_host_offload"]["kv_layout_id"] == layouts[0]

    # Already materialized nested ranks keep their IDs and contribute a release.
    field = f"{peer}_engine_args"
    nested = replace(
        aliased, backend_deployment=replace(aliased.backend_deployment, **{field: {"rank": ranks[peer]["rank"]}})
    )
    nested_spec = _materialize_engine_execution_spec(nested, trace_block_size=_BLOCK, record_per_request=False)
    nested_ranks = nested_spec.get("spec", nested_spec)["engine"]
    for role in (peer, fitted_role):
        assert nested_ranks[role]["rank"]["native_host_offload"]["kv_layout_id"] == layouts[0]

    # A user-supplied ID on either side must never be regenerated.
    for role in (peer, fitted_role):
        custom = with_explicit_layout(role, "explicit-pool")
        materialized = _materialize_engine_execution_spec(custom, trace_block_size=_BLOCK, record_per_request=False)
        ranks = materialized.get("spec", materialized)["engine"]
        assert ranks[role]["rank"]["native_host_offload"]["kv_layout_id"] == "explicit-pool"

    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(aliased).metrics["completed_requests"] == 8
        assert runner.run(explicit_peer).metrics["completed_requests"] == 8
        assert runner.run(nested).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize(
    ("mode", "version"),
    [("fpm_regression", None), ("fpm_regression", "current"), ("fpm_regression", "0.5.23"), ("fpm_learned", None)],
)
def test_afd_unversioned_companion_is_offline(tmp_path, synthetic_alias_data, monkeypatch, version, mode):
    from aisim_core.sdk import perf_database

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="unknown")
    engine = raw["engine"]
    engine["backend_version"] = version
    engine.pop("systems_paths")
    prefill = engine["workers"]["prefill"]
    prefill["parallelism"].pop("preset")
    prefill["timing"].pop("systems_paths", None)
    if mode == "fpm_learned":
        prefill["timing"] = _frozen_role_controls(tmp_path, "prefill")
    else:
        prefill["timing"].update(estimation_mode=mode, fallback_policy="deny")
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(timing)]
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    for name in ("AISIM_DATASET", "AISIM_DATA_LOCAL", "AICONFIGURATOR_SYSTEMS_PATH"):
        monkeypatch.delenv(name, raising=False)
    previous = perf_database.explicit_systems_paths()
    try:
        perf_database.restore_systems_paths(None)
        if mode == "fpm_regression":
            recommendation = deepcopy(raw)
            recommendation["engine"]["workers"]["prefill"]["parallelism"]["preset"] = False
            for name in ("n_a_nodes", "n_f_nodes"):
                recommendation["engine"]["workers"]["decode"]["afd"].pop(name)
            [candidate] = _planner_run(recommendation).selected_candidates
            assert candidate.metrics["completed_requests"] == 8
        _switch_to_empty_cache(tmp_path, monkeypatch)
        assert _replay(prediction).metrics["completed_requests"] == 8
        if mode == "fpm_regression":
            assert candidate.prediction_config["engine"]["backend_version"] == "0.5.23"
            replay = _replay(candidate.prediction_config)
            assert replay.metrics["completed_requests"] == 8
            assert replay.metrics["mean_ttft_ms"] == candidate.metrics["mean_ttft_ms"]
    finally:
        perf_database.restore_systems_paths(previous)


@pytest.mark.parametrize("consumer", ["capacity", "timing", "sdk"])
@pytest.mark.parametrize("requested", ["current", "0.32.0"])
def test_external_legacy_default_directory_preserves_timing(
    tmp_path, synthetic_alias_data, monkeypatch, consumer, requested
):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim.sweeper.forward_pass_estimator import resolve_systems_paths
    from aisim.sweeper.search import Sweeper

    local = tmp_path / "default"
    shutil.copytree(synthetic_alias_data, local)
    for path in local.glob("data/*/gemm/*/*/gemm_perf.parquet"):
        rows = pq.read_table(path).to_pydict()
        rows["latency"] = [10 * value for value in rows["latency"]]
        pq.write_table(pa.table(rows), path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("aisim_core.data.default_systems.default_systems_path", lambda: str(synthetic_alias_data))
    results = []
    for paths in ({"systems_path": "default"}, {"systems_path": "./default"}, {"systems_paths": ["default"]}):
        timing = _legacy_external_config(_external_op_config([str(local)], backend_version=requested))
        timing.pop("systems_path")
        timing.update(paths)
        config = _external_sdk_search(timing, systems_paths=[str(synthetic_alias_data)])
        expected = synthetic_alias_data if "systems_paths" in paths else local
        if consumer == "capacity":
            assert resolve_systems_paths(config.search_space.systems_paths_for("prefill")) == (str(expected),)
            continue
        if consumer == "sdk":
            normalized = RustForwardPassPerfModel.normalize_replay_config(timing, "prefill")
            model = RustForwardPassPerfModel.best_available(normalized)
            results.append(model.predict_prefill_latency(1, 128))
            continue
        [candidate] = (
            Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config).selected_candidates
        )
        assert candidate.metrics["completed_requests"] == 8
        results.append(candidate.metrics["mean_ttft_ms"])
    # Both legacy spellings select the authored slow tables. Only the plural
    # token selects the composed fixture; these are synthetic selection checks.
    if consumer in ("timing", "sdk"):
        assert results[0] == results[1]
        assert results[0] > results[2]


@pytest.mark.parametrize("requested", ["current", "0.5.23"])
@pytest.mark.parametrize("fits", [False, True])
@pytest.mark.parametrize(
    "timing_kind,available", [("default", False), ("default", True), ("fixed", True), ("polynomial", True)]
)
def test_afd_ordinary_capacity_precedes_trial_budget(
    tmp_path, synthetic_alias_data, requested, fits, available, timing_kind
):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    engine.update(
        mode={"choices": ["aggregated", "disaggregated"]},
        backend_version=requested,
        systems_paths=[str(timing)],
    )
    workers = engine["workers"]
    workers["aggregated"] = {
        "parallelism": deepcopy(_DECODE_SHAPE),
        "timing": {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        "kv_cache": {"block_size": 1, "capacity": {"type": "fixed", "blocks": 16384}},
    }
    prefill = workers["prefill"]
    ordinary = tmp_path / "ordinary"
    shutil.copytree(timing, ordinary)
    prefill["timing"] = {"systems_paths": [str(ordinary), str(hardware)], "estimation_mode": "op_level"}
    if not available:
        prefill["timing"].update(estimation_mode="fpm_interpolation", fallback_policy="deny")
    if timing_kind != "default":
        prefill["timing"] = {
            "type": timing_kind,
            **({"prefill_ms": 1.0, "decode_ms": 1.0} if timing_kind == "fixed" else {}),
        }
        engine["systems_paths"] = [str(hardware)]
    prefill["kv_cache"] = {
        "block_size": 1,
        "capacity": {"memory_fraction": 0.88 if fits else 0.2},
    }
    # A synthetic small memory budget cannot hold the context at 20%,
    # while 88% fits this tiny model and the workload.
    for root in (ordinary, hardware):
        path = root / f"{_SYSTEM}.yaml"
        spec = yaml.safe_load(path.read_text())
        spec["gpu"]["mem_capacity"] = 48_000
        spec["misc"]["other_mem"] = 0
        path.write_text(yaml.safe_dump(spec))
    for name in ("n_a_nodes", "n_f_nodes"):
        workers["decode"]["afd"].pop(name)
    workers["decode"]["timing"]["systems_paths"] = [str(timing)]
    raw["optimizer"].update(max_trials=2 if fits else 1, seed=42)
    result = _planner_run(raw)
    assert result.counts.feasible == (2 if fits and available else 1), [c.reason for c in result.candidates]
    assert {c.config["deployment_mode"] for c in result.candidates} == ({"agg", "disagg"} if fits else {"agg"})
    for candidate in result.selected_candidates:
        assert candidate.metrics["completed_requests"] == 8
        assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_afd_precision_probe_refreshes_hardware(tmp_path, synthetic_alias_data):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim.sweeper.search import Sweeper

    def run():
        config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        return Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    worker["timing"]["systems_paths"] = [str(timing), str(hardware)]
    gemm = timing / f"data/{_SYSTEM}/gemm/sglang/0.5.23/gemm_perf.parquet"
    rows = pq.read_table(gemm).to_pylist()
    pq.write_table(pa.Table.from_pylist(rows + [{**row, "gemm_dtype": "fp8"} for row in rows]), gemm)
    path = timing / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    fp8 = spec["gpu"].pop("fp8_tc_flops")
    path.write_text(yaml.safe_dump(spec))
    assert run().selected_candidates[0].metrics["completed_requests"] == 8
    spec["gpu"]["fp8_tc_flops"] = fp8
    path.write_text(yaml.safe_dump(spec))
    raw["engine"]["gemm_quant_mode"] = "fp8"
    [candidate] = run().selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    # The opposite edit must also reject a newly unsupported precision.
    spec["gpu"].pop("fp8_tc_flops")
    path.write_text(yaml.safe_dump(spec))
    result = run()
    assert not result.selected_candidates
    assert any("fp8_tc_flops" in (c.reason or "") for c in result.candidates)


@pytest.mark.parametrize(
    ("recorded", "supplied", "fits"), [(128, None, False), (1024, None, True), (128, 1024, True), (1024, 128, False)]
)
def test_afd_ordinary_keeps_recorded_capacity_before_selection(
    tmp_path, synthetic_alias_data, monkeypatch, recorded, supplied, fits
):
    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolutionError
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search_space import _ordinary_afd_configs, _role_runtime

    timing = _external_op_config(
        [str(synthetic_alias_data)],
        **_frozen_role_controls(tmp_path, "prefill"),
        deployment_limits={**_LIMITS, "max_kv_tokens": recorded},
    )
    space = _external_sdk_search(timing, prefill_num_gpu_blocks=None).search_space
    assert _role_runtime(space, "vllm", "prefill", for_capacity=True)[3] == recorded
    probes = []

    def unavailable(*args, **kwargs):
        probes.append(1)
        raise ForwardPassEstimatorResolutionError("no timing source")

    monkeypatch.setattr(ForwardPassEstimatorResolver, "_resolve", unavailable)

    def candidates():
        return _ordinary_afd_configs(space, "prefill", "vllm", 512, None, lambda *_: supplied)

    if fits:
        assert candidates()
        assert probes
    else:
        with pytest.raises(NoViableParallelConfig):
            candidates()
        assert not probes


def test_external_sdk_plural_default_without_local_directory(tmp_path, synthetic_alias_data, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("aisim_core.data.default_systems.default_systems_path", lambda: str(synthetic_alias_data))
    timing = _external_op_config(["default"])
    normalized = RustForwardPassPerfModel.normalize_replay_config(timing, "prefill")
    assert normalized["systems_paths"] == ["default"]
    model = RustForwardPassPerfModel.best_available(normalized)
    explicit = RustForwardPassPerfModel.best_available(_external_op_config([str(synthetic_alias_data)]))
    assert model.predict_prefill_latency(1, 128) == explicit.predict_prefill_latency(1, 128)


def test_mixed_decode_afd_does_not_pin_aggregate_to_prefill_snapshot(tmp_path, synthetic_alias_data):
    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data)
    engine = raw["engine"]
    engine.pop("backend_version")
    engine.update(mode={"choices": ["aggregated", "disaggregated"]}, systems_paths=[str(timing)])
    engine["workers"]["aggregated"] = {
        "parallelism": deepcopy(_DECODE_SHAPE),
        "timing": {"systems_paths": [str(timing)], "estimation_mode": "op_level"},
        "kv_cache": {"block_size": 1, "capacity": {"type": "fixed", "blocks": 16384}},
    }
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["decode"]["afd"].pop(name)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    assert config.search_space.for_deployment_mode("agg").requested_backend_version("sglang") is None
    raw["optimizer"].update(max_trials=2, seed=42)
    result = _planner_run(raw)
    [candidate] = [c for c in result.selected_candidates if c.config["deployment_mode"] == "agg"]
    assert candidate.config["backend_version"] == "0.5.23"
    assert candidate.metrics["completed_requests"] == 8
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_afd_supplied_capacity_reaches_enumeration_and_replay(tmp_path, synthetic_alias_data):
    from aisim.sweeper.search import Sweeper

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    for name in ("n_a_nodes", "n_f_nodes"):
        raw["engine"]["workers"]["decode"]["afd"].pop(name)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    fields = config.search_space.model_dump(mode="json")
    fields["role_estimator_controls"].pop("prefill")
    fields["prefill_num_gpu_blocks"] = None
    fields["prefill_timing_model"] = {
        "type": "external",
        "provider": "aic",
        "config": _external_op_config(
            [str(timing)],
            model=raw["engine"]["model"],
            backend="sglang",
            kv_block_size=1,
            **_frozen_role_controls(tmp_path, "prefill"),
            deployment_limits={**_LIMITS, "max_kv_tokens": 192},
        ),
    }
    config.search_space = SearchSpace.model_validate(fields)
    calls = []

    def capacity(backend, role, shape):
        calls.append((backend, role, shape))
        return 1024 if role == "prefill" else None

    result = Sweeper(
        runner_factory=EngineReplayRunnerFactory(), fixed_capacity_resolver=capacity, show_progress=False
    ).run(config)
    assert calls and all(backend == "sglang" for backend, _, _ in calls)
    [candidate] = result.selected_candidates
    assert candidate.metrics["completed_requests"] == 8


@pytest.mark.parametrize("available", [False, True])
def test_ordinary_peer_probe_reused_across_replica_pairs(synthetic_alias_data, monkeypatch, available):
    from aisim.sweeper.search_space import enumerate_branches

    timing = _external_op_config(
        [str(synthetic_alias_data)],
        estimation_mode="op_level" if available else "fpm_interpolation",
        fallback_policy="deny",
    )
    config = _external_sdk_search(
        timing,
        systems_paths=[str(synthetic_alias_data)],
        gpu_budget=32,
        parallel_configs=[],
        parallel_independent_by_mode={"disagg": {"prefill_tp": [1], "decode_tp": [1]}},
    )
    calls = []
    probes = []
    original = RustForwardPassPerfModel.best_available
    resolve = ForwardPassEstimatorResolver._resolve

    def counted(request):
        calls.append(request)
        return original(request)

    def counted_probe(self, *args, **kwargs):
        probes.append(1)
        return resolve(self, *args, **kwargs)

    monkeypatch.setattr(RustForwardPassPerfModel, "best_available", staticmethod(counted))
    monkeypatch.setattr(ForwardPassEstimatorResolver, "_resolve", counted_probe)
    [branch] = enumerate_branches(config)
    assert len(branch.parallel_configs) == 496  # All positive P/D replica pairs summing to at most 32.
    assert len(calls) == 1  # One shape, one selection attempt, including unavailability.
    assert len(probes) == 1  # Successful cached constructions also avoid repeated normalization and discovery.


@pytest.mark.parametrize("local_default", [False, True])
def test_afd_pool_default_token_uses_normalized_hardware(tmp_path, synthetic_alias_data, monkeypatch, local_default):
    from aisim_core.sdk.engine import compile_engine

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("aisim_core.sdk.perf_database._default_systems_path", lambda: str(timing))
    if local_default:
        local = tmp_path / "default"
        shutil.copytree(timing, local)
        path = local / f"{_SYSTEM}.yaml"
        spec = yaml.safe_load(path.read_text())
        spec["gpu"].pop("fp8_tc_flops", None)
        path.write_text(yaml.safe_dump(spec))
    # The default fixture supports FP8. A cwd-relative impostor does not;
    # both this read and the remaining compilation must select the fixture.
    result = compile_engine(
        raw["engine"]["model"],
        _SYSTEM,
        "sglang",
        "0.5.23",
        systems_path="default",
        afd_pool_role="a",
        gemm_quant_mode="fp8",
    )
    assert result


@pytest.mark.parametrize("version", ["0.32.0", "0.30.0"])
def test_split_replay_resolves_both_roles_without_offload(tmp_path, synthetic_alias_data, version):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw = _planner_request(None)
    engine = raw["engine"]
    engine.update(backend="vllm", backend_version="0.32.0", systems_paths=[str(synthetic_alias_data)])
    for role in ("prefill", "decode"):
        engine["workers"][role].update(
            parallelism={key: value for key, value in _DECODE_SHAPE.items() if key != "preset"},
            timing={"estimation_mode": "op_level"},
            kv_cache={"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    deployment = spec.backend_deployment
    aliased = replace(spec, backend_deployment=replace(deployment, backend_version="current"))
    for args in (deployment.prefill_engine_args, deployment.decode_engine_args):
        args["timing_model"]["config"]["backend_version"] = "current"
    other = _hardware_policy(tmp_path, version)
    shutil.copytree(synthetic_alias_data / "data", Path(other) / "data")
    deployment.prefill_engine_args["timing_model"]["config"]["systems_paths"] = [other]
    if version != "0.32.0":
        with pytest.raises(ValueError, match=r"split replay requires one concrete backend_version.*0\.30\.0.*0\.32\.0"):
            _materialize_engine_execution_spec(aliased, trace_block_size=_BLOCK, record_per_request=False)
    else:
        runner = EngineReplayRunnerFactory().create(0)
        try:
            assert runner.run(aliased).metrics["completed_requests"] == 8
        finally:
            runner.close()


def test_direct_afd_alias_rechecks_hardware_and_data(tmp_path, synthetic_alias_data):
    raw, _, root = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    raw["engine"].update(backend_version="current", systems_paths=[str(root)])
    worker["timing"]["systems_paths"] = [str(root)]
    [candidate] = _planner_run(raw).selected_candidates
    space = _space(raw)

    def release(resolver):
        sample = deepcopy(candidate.config)
        return resolver.resolve_afd_version(sample, resolver.resolve_candidate(sample))

    warm = ForwardPassEstimatorResolver(space)
    assert release(warm) == release(warm) == "0.5.23"
    path = root / f"{_SYSTEM}.yaml"
    original = path.read_text()
    hardware = yaml.safe_load(original)
    hardware["data_dir"] = "empty"
    path.write_text(yaml.safe_dump(hardware))
    for resolver in (ForwardPassEstimatorResolver(space), warm):
        with pytest.raises(ValueError, match="no queryable versions.*current"):
            release(resolver)
    path.write_text(original)
    assert release(warm) == "0.5.23"


def test_reassigned_unknown_snapshot_requires_new_binding(tmp_path, synthetic_alias_data):
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    def timing(version):
        fitted = _planner(
            "decode",
            kinds=("decode",),
            system=_SYSTEM,
            backend_version=version,
            tp=1,
            pp=1,
            attention_dp=1,
            synthetic_observations=True,
        )
        return _snapshot_config(_moved(fitted, tmp_path, version, include_perf_db=False))

    space = _external_sdk_search(timing("unknown"), role="decode", backend_version=None).search_space
    assert space.for_deployment_mode("disagg").requested_backend_version("vllm") is None
    space.decode_timing_model = {"type": "external", "provider": "aic", "config": timing("0.32.0")}
    with pytest.raises(ValueError, match="snapshot reference changed; revalidate"):
        space.for_deployment_mode("disagg")
    refreshed = SearchSpace.model_validate(space.model_dump())
    assert refreshed.for_deployment_mode("disagg").requested_backend_version("vllm") == "0.32.0"


def test_sglang_mla_reuses_afd_hardware(tmp_path, synthetic_alias_data, monkeypatch):
    from aisim_core.sdk import engine
    from aisim_core.sdk.models import afd

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    monkeypatch.setattr(engine, "_literal_backend_version", lambda *_: "0.5.14")
    observed = []
    quantization = afd._resolve_afd_execution_quantization

    def capture(model, path, hardware, **kwargs):
        observed.append(hardware)
        return quantization(model, path, hardware, **kwargs)

    class Resolved(Exception):
        pass

    def mla(*args):
        assert args[-1] is observed[0]
        raise Resolved

    monkeypatch.setattr(afd, "_resolve_afd_execution_quantization", capture)
    monkeypatch.setattr(engine, "resolve_sglang_mla_compute", mla)
    with pytest.raises(Resolved):
        engine.compile_engine(
            raw["engine"]["model"],
            _SYSTEM,
            "sglang",
            "0.5.23",
            systems_path=str(timing),
            afd_pool_role="a",
            gemm_quant_mode="fp8",
        )


def test_saved_matching_alias_validates_policy_at_startup(tmp_path, synthetic_alias_data):
    raw = _planner_request(None)
    hardware = _hardware_policy(tmp_path, "0.32.0", previous="0.30.0")
    engine = raw["engine"]
    engine.update(backend="vllm", backend_version="previous", systems_paths=[hardware])
    fitted = _planner(
        "decode", kinds=("decode",), system=_SYSTEM, backend_version="previous", synthetic_observations=True
    )
    snapshot = _moved(fitted, tmp_path, "saved", include_perf_db=False)
    engine["workers"]["decode"].update(
        parallelism=deepcopy(_DECODE_SHAPE),
        timing={"systems_paths": [hardware], "estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
    )
    space = _space(raw)
    ForwardPassEstimatorResolver(space)
    (Path(hardware) / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    with pytest.raises(ValueError, match="previous"):
        ForwardPassEstimatorResolver(space)
    with pytest.raises(ValueError, match="previous"):
        _space(raw)


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("load", ["concurrency", "kv_capacity_fraction"])
def test_prefill_automatic_capacity_with_hardware_only_snapshot(tmp_path, synthetic_gemma_alias_data, frozen, load):
    release = "0.32.0" if frozen else "0.26.0"
    raw, hardware = _gemma_decode_request(tmp_path, release if frozen else "unknown", synthetic_observations=True)
    engine = raw["engine"]
    workers = engine["workers"]
    prefill = workers["prefill"]
    engine.update(backend_version="current", context_length=512)
    if frozen:
        engine["systems_paths"] = [str(hardware)]
        prefill["timing"] = _frozen_role_controls(tmp_path, "prefill")
    else:
        # Only prefill knows current. Decode has fixed blocks and no saved release.
        (hardware / "query_versions.yaml").unlink()
        engine["systems_paths"] = [_hardware_policy(tmp_path, release)]
        engine["kv_transfer"]["bytes_per_token"] = "auto"
    for worker in workers.values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    prefill["kv_cache"]["capacity"] = {"memory_fraction": 0.08 if frozen else 0.03002}
    prediction = {"engine": deepcopy(engine), "traffic": raw["traffic"]}
    for worker in prediction["engine"]["workers"].values():
        worker["parallelism"].pop("preset", None)
    assert _replay(prediction).metrics["completed_requests"] == 8
    if load == "kv_capacity_fraction":
        raw["traffic"]["load"] = {"type": load, "fraction": 0.01}
    if not frozen:
        engine["mode"] = {"choices": ["aggregated", "disaggregated"]}
        workers["aggregated"] = deepcopy(prefill)
        raw["optimizer"]["max_trials"] = 2
    result = _planner_run(raw)
    assert result.counts.feasible == (1 if frozen else 2), [c.reason for c in result.candidates]
    for candidate in result.candidates:
        assert candidate.config["backend_version"] == release
        assert candidate.metrics["completed_requests"] == 8
        assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("offload", [False, True])
def test_unknown_decode_auto_transfer_uses_prefill_policy(tmp_path, synthetic_alias_data, offload):
    from aisim.sweeper.search import Sweeper
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    hardware = _hardware_policy(tmp_path, "0.32.0", previous="0.30.0")
    folder = tmp_path / "decode"
    folder.mkdir()
    other = _hardware_policy(folder, "0.32.0")
    fitted = _planner(
        "decode",
        kinds=("decode",),
        system=_SYSTEM,
        backend_version="unknown",
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
    )
    snapshot = _moved(fitted, tmp_path, "saved", include_perf_db=False)
    timing = _snapshot_config(snapshot)
    timing["systems_paths"] = [other]
    cfg = _external_sdk_search(
        timing,
        role="decode",
        backend_version="previous",
        systems_paths=[hardware],
        kv_transfer_bytes_per_token="auto",
        decode_enable_prefix_caching=True,
        decode_kv_bytes_per_token=2048 if offload else "auto",
        decode_native_host_offload={"num_host_blocks": 4096} if offload else None,
    )
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(cfg)
    assert result.counts.feasible == 1, [c.reason for c in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.config["backend_version"] == "0.30.0"
    raw = _planner_request(snapshot)
    engine = raw["engine"]
    engine.update(backend_version="previous", systems_paths=[hardware])
    engine["workers"]["decode"]["timing"].update(estimation_mode="fpm_regression", fallback_policy="deny")
    engine["workers"]["prefill"]["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    engine["kv_transfer"] = {"bytes_per_token": "auto"}
    for role, worker in engine["workers"].items():
        worker["kv_cache"].update(capacity={"type": "fixed", "blocks": 1024})
        if role == "decode":
            worker["timing"]["systems_paths"] = [other]
            worker["kv_cache"].update(prefix_caching=True, bytes_per_token=2048 if offload else "auto")
            if offload:
                worker["kv_cache"]["host_offload"] = {"num_host_blocks": 4096}
    prediction = {"engine": deepcopy(engine), "traffic": raw["traffic"]}
    for worker in prediction["engine"]["workers"].values():
        worker["parallelism"].pop("preset", None)
    assert _replay(prediction).metrics["completed_requests"] == 8
    [recommended] = _planner_run(raw).selected_candidates
    assert recommended.metrics["completed_requests"] == 8
    assert _replay(recommended.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("role", ["agg", "prefill", "decode"])
@pytest.mark.parametrize("legacy", [False, True])
def test_saved_external_fp8_host_geometry_matches_scoring(tmp_path, synthetic_gemma_alias_data, role, legacy):
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.replay import ReplaySpec
    from aisim.sweeper.search import Sweeper

    model, timing = _external_fp8_gemma(tmp_path, synthetic_gemma_alias_data, role, legacy)
    trace = tmp_path / "prefixes.jsonl"
    trace.write_text(
        "\n".join(
            json.dumps(
                {
                    "timestamp": index * 1000,
                    "input_length": 384,
                    "output_length": 16,
                    "hash_ids": [100 * (index % 3) + block for block in range(24)],
                }
            )
            for index in range(12)
        )
    )
    fields = {
        "model_name": model,
        "context_length": 512,
        f"{role}_num_gpu_blocks": 40,
        f"{role}_enable_prefix_caching": True,
        f"{role}_kv_bytes_per_token": "auto",
        f"{role}_native_host_offload": {
            "num_host_blocks": 4096,
            "h2d_bandwidth_gbps": 1.0,
            "d2h_bandwidth_gbps": 1.0,
        },
    }
    if role == "agg":
        fields.update(deployment_mode=["agg"], gpu_budget=1, parallel_configs=[{"tp": 1}], agg_block_size=_BLOCK)
    config = _external_sdk_search(
        timing,
        role=role,
        systems_paths=[str(synthetic_gemma_alias_data)],
        workload={"trace_path": str(trace), "trace_block_size": _BLOCK},
        **fields,
    )
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    saved = json.loads(json.dumps(candidate.config))
    # Two layers x K/V x eight heads x 128 dimensions x one FP8 byte.
    assert saved[f"{role}_kv_bytes_per_token"] == 4096
    deployment = build_backend_deployment(saved, backend_version=saved["backend_version"])
    assert getattr(deployment, f"{role}_engine_args")["kv_cache_bytes_per_token"] == 4096
    runner = EngineReplayRunnerFactory().create(0)
    try:
        replay = runner.run(
            ReplaySpec(deployment, config.workload.model_dump(mode="json"), config.goal.model_dump(mode="json"))
        )
    finally:
        runner.close()
    assert replay.metrics["completed_requests"] == candidate.metrics["completed_requests"] == 12
    assert replay.metrics["mean_ttft_ms"] == pytest.approx(candidate.metrics["mean_ttft_ms"])


def test_saved_afd_roots_skip_unused_default(tmp_path, synthetic_alias_data, monkeypatch):
    from aisim.sweeper.deploy import build_backend_deployment
    from aisim.sweeper.replay import ReplaySpec

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    worker["timing"]["systems_paths"] = [str(timing), "default"]
    [candidate] = _planner_run(raw).selected_candidates
    saved = json.loads(json.dumps(candidate.config))
    assert saved["afd_selected_systems_paths"]["aggregated"] == [str(timing)]

    def unused():
        pytest.fail("saved AFD roots must be applied before expanding an unused default")

    monkeypatch.setattr("aisim_core.data.default_systems.default_systems_path", unused)
    monkeypatch.setattr("aisim_core.sdk.perf_database._default_systems_path", unused)
    deployment = build_backend_deployment(saved, backend_version=saved["backend_version"])
    runner = EngineReplayRunnerFactory().create(0)
    try:
        replay = runner.run(ReplaySpec(deployment, {"isl": 128, "osl": 16, "request_count": 8, "concurrency": 4}, {}))
    finally:
        runner.close()
    assert replay.metrics["completed_requests"] == 8
    assert replay.metrics["mean_tpot_ms"] == pytest.approx(candidate.metrics["mean_tpot_ms"])


def test_afd_export_keeps_companion_capacity_roots(tmp_path, synthetic_alias_data, monkeypatch):
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim.recommend import _run_recommendation
    from tests.unit.data.test_op_publish import _build

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    workers = raw["engine"]["workers"]
    workers["prefill"], workers["decode"] = workers["decode"], workers["prefill"]
    fitted = _planner(
        "decode",
        kinds=("decode",),
        model=raw["engine"]["model"],
        system=_SYSTEM,
        backend="sglang",
        backend_version="0.5.23",
        tp=1,
        pp=1,
        attention_dp=1,
        kv_block_size=1,
        synthetic_observations=True,
    )
    snapshot = _moved(fitted, tmp_path, "afd-decode", include_perf_db=False)
    workers["decode"]["timing"] = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
    raw["engine"]["systems_paths"] = ["default"]
    raw["engine"]["workers"]["prefill"]["timing"].pop("systems_paths")
    published = tmp_path / "afd-published"
    shutil.copy(synthetic_alias_data / "perf_data_reuse_manifest.yaml", timing)
    policy = timing / "query_versions.yaml"
    policy.write_text(yaml.safe_dump({**yaml.safe_load(policy.read_text()), "schema_version": 1, "overrides": {}}))
    _build(timing, published)
    monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", str(published))
    shutil.copytree(timing / "data", hardware / "data")
    raw["engine"]["workers"]["decode"]["kv_cache"]["capacity"] = {"type": "default", "memory_fraction": 0.01}
    path = hardware / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["gpu"]["mem_capacity"] //= 2
    path.write_text(yaml.safe_dump(spec))
    monkeypatch.setattr("aisim_core.data.default_systems.default_systems_path", lambda: str(hardware))
    monkeypatch.setattr("aisim_core.sdk.perf_database._default_systems_path", lambda: str(hardware))
    prediction = {"engine": deepcopy(raw["engine"]), "traffic": raw["traffic"]}
    worker = prediction["engine"]["workers"]["decode"]
    worker["parallelism"].pop("preset", None)
    worker["timing"].update(estimation_mode="fpm_regression", fallback_policy="deny")
    direct = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    for field in ("n_a_nodes", "n_f_nodes"):
        del raw["engine"]["workers"]["prefill"]["afd"][field]
    # Exercise the recommendation worker in process so its test-local default
    # hardware root is the same one used by the direct Predict compilation.
    [candidate] = _run_recommendation(
        CoreRecommendationConfig.model_validate(raw),
        stack="engine",
        runner_factory=EngineReplayRunnerFactory(),
        show_progress=False,
    ).selected_candidates
    exported = candidate.prediction_config
    assert (
        exported["engine"]["workers"]["prefill"]["timing"]["systems_paths"]
        == candidate.config["afd_selected_systems_paths"]["prefill"]
    )
    assert exported["engine"]["systems_paths"] == [str(hardware)]
    restored = prediction_to_replay_spec(CorePredictionConfig.model_validate(exported))
    assert (
        restored.backend_deployment.decode_engine_args["num_gpu_blocks"]
        == materialize_aic_num_gpu_blocks(direct.backend_deployment.decode_engine_args)["num_gpu_blocks"]
    )
    replay = _replay(exported)
    assert replay.metrics["completed_requests"] == 8
    assert replay.metrics["mean_tpot_ms"] == pytest.approx(candidate.metrics["mean_tpot_ms"])


def test_next_resolver_and_fresh_candidate_keep_pin_after_eviction(synthetic_alias_data, monkeypatch):
    from aisim_core.sdk import perf_database as pdb

    root = synthetic_alias_data
    space, sample = _ordinary_aggregate_sample([root])
    space.backend_version = "next"
    resolver = ForwardPassEstimatorResolver(space)
    assert resolver.resolve_candidate(sample)["agg"].backend_version == "0.32.0"
    with monkeypatch.context() as patch:
        _hide_newer_fleet_drop(patch, root, "vllm", "0.32.0", "0.34.0")
    policy = pdb._version_policy_revision([str(root)])
    for index in range(300):
        pdb._derive_fleet_next((), f"backend-{index}", "0.32.0", policy=policy)
    warm = resolver.resolve_candidate(sample)["agg"]
    fresh = ForwardPassEstimatorResolver(space).resolve_candidate(sample)["agg"]
    assert warm.backend_version == fresh.backend_version == "0.32.0"
    assert _resolved_aggregate_replay(fresh).metrics["completed_requests"] == 8


def test_predict_snapshot_retries_failed_file_metadata(tmp_path, synthetic_alias_data, monkeypatch):
    from aisim_core.sdk import perf_database as pdb

    fitted = _planner(
        "decode",
        kinds=("decode",),
        system=_SYSTEM,
        backend_version="0.32.0",
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
    )
    snapshot = _moved(fitted, tmp_path, "metadata-decode", include_perf_db=False)
    raw = _planner_request(snapshot)
    raw["engine"].update(backend_version="next", systems_paths=[str(synthetic_alias_data)])
    raw["engine"]["workers"]["decode"]["timing"].update(estimation_mode="fpm_regression", fallback_policy="deny")
    for worker in raw["engine"]["workers"].values():
        worker["kv_cache"]["capacity"] = {"type": "fixed", "blocks": 1024}
    raw["engine"]["workers"]["prefill"]["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    with monkeypatch.context() as patch:
        _hide_newer_fleet_drop(patch, synthetic_alias_data, "vllm", "0.32.0", "0.34.0")
    raw = {"engine": raw["engine"], "traffic": raw["traffic"]}
    for worker in raw["engine"]["workers"].values():
        worker["parallelism"].pop("preset", None)
    hidden = synthetic_alias_data / "data/other-sku/gemm/vllm/0.34.0/gemm_perf.parquet"
    stat = pdb.os.stat

    def inaccessible(path, *args, **kwargs):
        if Path(path) == hidden:
            raise PermissionError(str(path))
        return stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pdb.os, "stat", inaccessible)
        assert _replay(raw).metrics["completed_requests"] == 8
    with pytest.raises(ValueError, match=r"0\.34\.0.*0\.32\.0"):
        _replay(raw)


@pytest.mark.parametrize("saved", ["0.32.0", "0.30.0"])
def test_rootless_snapshot_policy_needs_no_measurements(tmp_path, synthetic_alias_data, monkeypatch, saved):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.state_snapshot import resolve_snapshot_version
    from aisim_core.data.default_systems import resolved_default_systems_path
    from aisim_core.sdk import perf_database

    _switch_to_empty_cache(tmp_path, monkeypatch)
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    previous = perf_database.explicit_systems_paths()
    perf_database.set_systems_paths(None)
    try:
        assert resolved_default_systems_path() is None

        def check():
            return resolve_snapshot_version("current", saved, system=_SYSTEM, backend="vllm", roots=None, role="agg")

        if saved == "0.32.0":
            assert check() == saved
        else:
            with pytest.raises(ValueError, match="0.30.0"):
                check()
        space = SmartSearchConfig(
            search_space={
                "model_name": _MODEL,
                "hardware_sku": _SYSTEM,
                "backend": ["vllm"],
                "deployment_mode": ["agg"],
                "gpu_budget": 1,
            },
            workload={"trace_path": "trace.json"},
            sweep={"max_trials": 1},
            goal={"target": "throughput"},
        ).search_space
        assert space.systems_paths is None or not space.systems_paths
        resolver = ForwardPassEstimatorResolver(space)
        sample = {"deployment_mode": "agg", "hardware_sku": _SYSTEM, "backend": "vllm"}
        assert resolver.resolve_deployment_alias(sample, "current", roles=("agg",)) == "0.32.0"
        assert resolved_default_systems_path() is None
    finally:
        perf_database.restore_systems_paths(previous)


@pytest.mark.parametrize("policy_error", [False, True])
def test_ordinary_fallback_respects_release_admission(tmp_path, synthetic_gemma_alias_data, monkeypatch, policy_error):
    from types import SimpleNamespace

    from aisim.sweeper import kv_estimate
    from aisim.sweeper.parallel_enum import ParallelShape
    from aisim.sweeper.search_space import _companion_capacity_check
    from aisim_core.sdk.perf_database import InvalidVersionPolicyError, _CompanionRelease

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    aggregate = engine["workers"]["prefill"]
    aggregate["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    aggregate["timing"] = {
        "systems_paths": [str(hardware), ordinary],
        "estimation_mode": "fpm_interpolation",
        "fallback_policy": "deny",
    }
    engine.update(
        mode="aggregated",
        workers={"aggregated": aggregate},
        systems_paths=[ordinary],
        backend_version="0.77.0" if not policy_error else "current",
        context_length=512,
    )
    space = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw)).search_space
    checked = []
    estimate = kv_estimate.estimate_kv_tokens

    def record(*args, **kwargs):
        checked.append(kwargs["backend_version"])
        return estimate(*args, **kwargs)

    monkeypatch.setattr(kv_estimate, "estimate_kv_tokens", record)
    fits = _companion_capacity_check(space, "vllm", 512, ("agg",), None, mode="agg")
    shape = SimpleNamespace(shape=ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1))
    if policy_error:
        for root in (hardware, Path(ordinary)):
            (root / "query_versions.yaml").write_text("defaults: [")
        with pytest.raises(InvalidVersionPolicyError):
            fits(shape)
    else:
        assert fits(shape)
        assert checked and all(v == "0.77.0" and not isinstance(v, _CompanionRelease) for v in checked)


def _external_companion_config(tmp_path, roots, timing_version):
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    fitted = _planner(
        "prefill",
        kinds=("prefill",),
        system=_SYSTEM,
        backend_version="0.32.0",
        tp=1,
        pp=1,
        attention_dp=1,
        synthetic_observations=True,
    )
    timing = _snapshot_config(_moved(fitted, tmp_path, "prefill", include_perf_db=False))
    timing["systems_paths"] = [_hardware_policy(tmp_path, "0.32.0")]
    if timing_version == "omitted":
        timing.pop("backend_version")
    else:
        timing["backend_version"] = timing_version
    return _external_sdk_search(
        timing,
        systems_paths=[str(root) for root in roots],
        backend_version="0.32.0",
        decode_num_gpu_blocks=None,
        workload={"isl": 128, "osl": 16, "request_count": 8, "kv_load_ratio": 0.001},
    )


@pytest.mark.parametrize("timing_version", ["omitted", None, "0.32.0"])
def test_external_companion_capacity_restores_saved_release(tmp_path, synthetic_alias_data, timing_version):
    from aisim.sweeper import build_backend_deployment
    from aisim.sweeper.replay import ForwardPassEstimatorSpec
    from aisim.sweeper.search import Sweeper

    root = synthetic_alias_data
    (root / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.35.0, previous: 0.30.0}}\n")
    config = _external_companion_config(tmp_path, [root], timing_version)
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    assert result.counts.feasible == 1, [record.reason for record in result.candidates]
    [candidate] = result.selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    assert candidate.config["backend_version"] == "0.32.0"
    assert candidate.config["decode_kv_capacity_tokens"] > 0
    # Rebuild with the original external timing and with or without live estimators.
    saved = json.loads(json.dumps(candidate.config))
    authored = saved["prefill_timing_model"]["config"]
    if timing_version == "omitted":
        authored.pop("backend_version", None)
    else:
        authored["backend_version"] = timing_version
    measured = saved.pop("forward_pass_estimators")
    estimators = {role: ForwardPassEstimatorSpec(**spec) for role, spec in measured.items()}
    for live in (estimators, None):
        deployment = build_backend_deployment(saved, backend_version="0.32.0", forward_pass_estimators=live)
        assert deployment.decode_engine_args["num_gpu_blocks"] * _BLOCK == candidate.config["decode_kv_capacity_tokens"]


def test_companion_kv_load_follows_newly_measured_root(tmp_path, synthetic_alias_data):
    from aisim.sweeper.kv_load import _per_rank_capacity_tokens
    from aisim.sweeper.search import Sweeper

    later = synthetic_alias_data
    first = tmp_path / "first"
    shutil.copytree(later, first, ignore=shutil.ignore_patterns("0.32.0"))
    path = first / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["gpu"]["mem_capacity"] //= 2
    path.write_text(yaml.safe_dump(spec))
    config = _external_companion_config(tmp_path, [first, later], "0.32.0")

    def size():
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        [candidate] = result.selected_candidates
        return candidate.config["decode_kv_capacity_tokens"], candidate.config["concurrency"]

    before = size()
    for family in ("gemm", "attention"):
        source = Path(f"data/{_SYSTEM}/{family}/vllm/0.32.0")
        shutil.copytree(later / source, first / source)
    warm = size()
    _per_rank_capacity_tokens.cache_clear()
    cold = size()
    assert cold[0] < before[0] and cold[1] < before[1]
    assert warm == cold


def _repeat_aggregate(config, after_first, supplied_capacity=False):
    from aisim.sweeper.sampler import Suggestion
    from aisim.sweeper.search import Sweeper

    config.sweep.max_trials = 2
    config.sweep.max_rounds = 2
    config.sweep.candidates_per_round = 1
    observed = []

    class RepeatSampler:
        def __init__(self, branch, *args, **kwargs):
            self.branch = branch

        def suggest(self, count):
            return [
                Suggestion(
                    selection={
                        "deployment_mode": "agg",
                        "backend": "vllm",
                        "agg_max_num_batched_tokens": 8192,
                        "agg_max_num_seqs": 256,
                    },
                    parallel_config=self.branch.parallel_configs[0],
                    handle=None,
                )
                for _ in range(count)
            ]

        def observe(self, suggestion, metrics):
            observed.append(metrics)
            if len(observed) == 1:
                after_first()

        def observe_infeasible(self, suggestion, reason):
            observed.append(reason)

    result = Sweeper(
        runner_factory=EngineReplayRunnerFactory(),
        sampler_factory=RepeatSampler,
        show_progress=False,
        fixed_capacity_resolver=(lambda *_: 16384) if supplied_capacity else None,
    ).run(config, top_n=None)
    assert len(observed) == 2
    return result, observed


def _slow_gemm(path, factor):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = pq.read_table(path).to_pydict()
    rows["latency"] = [factor * value for value in rows["latency"]]
    pq.write_table(pa.table(rows), path)


@pytest.mark.parametrize("supplied_capacity", [False, True])
@pytest.mark.parametrize("change", ["unchanged", "release", "hardware", "reset"])
def test_repeated_suggestion_uses_current_replay_identity(tmp_path, synthetic_alias_data, supplied_capacity, change):
    from aisim_core.sdk import perf_database

    root = synthetic_alias_data
    _slow_gemm(root / f"data/{_SYSTEM}/gemm/vllm/0.30.0/gemm_perf.parquet", 3)
    config = _external_sdk_search(
        _external_op_config([str(root)], worker_type="aggregated"),
        role="agg",
        systems_paths=[str(root)],
        deployment_mode=["agg"],
        gpu_budget=1,
        parallel_configs=[{"tp": 1}],
        agg_num_gpu_blocks=1024,
        agg_block_size=_BLOCK,
        agg_max_num_batched_tokens=[8192],
        agg_max_num_seqs=[256],
    )

    def after_first():
        if change == "release":
            (root / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.30.0, previous: 0.32.0}}\n")
        elif change == "hardware":
            path = root / f"{_SYSTEM}.yaml"
            spec = yaml.safe_load(path.read_text())
            shutil.copytree(root / spec["data_dir"], root / "slower")
            _slow_gemm(root / "slower/gemm/vllm/0.32.0/gemm_perf.parquet", 3)
            spec["data_dir"] = "slower"
            path.write_text(yaml.safe_dump(spec))
        elif change == "reset":
            perf_database.restore_systems_paths(perf_database.explicit_systems_paths())

    result, observed = _repeat_aggregate(config, after_first, supplied_capacity)
    assert result.counts.feasible == (1 if change == "unchanged" else 2)
    assert result.counts.cache_hits == (1 if change == "unchanged" else 0)
    versions = [candidate.config["backend_version"] for candidate in result.selected_candidates]
    assert set(versions) == ({"0.32.0", "0.30.0"} if change == "release" else {"0.32.0"})
    if change in ("release", "hardware"):
        before, after = result.candidates
        assert after.metrics["mean_ttft_ms"] > before.metrics["mean_ttft_ms"]
        assert observed[0] != observed[1]
    else:
        assert observed[0] == observed[1]


@pytest.mark.parametrize("change", ["unchanged", "release", "hardware"])
@pytest.mark.parametrize("timing", ["op_level", "fixed", "polynomial"])
def test_repeated_suggestion_rechecks_scalar_capacity(tmp_path, synthetic_gemma_alias_data, change, timing):
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.result import ReasonCategory
    from aisim.sweeper.search_space import enumerate_branches

    root = synthetic_gemma_alias_data
    raw, _ = _gemma_decode_request(tmp_path, "unknown", synthetic_observations=True)
    policy = root / "query_versions.yaml"
    policy.write_text("defaults: {vllm: {current: 0.26.0}}\n")
    _slow_gemm(root / f"data/{_SYSTEM}/gemm/vllm/0.26.0/gemm_perf.parquet", 5)
    config = SmartSearchConfig(
        search_space={
            "model_name": raw["engine"]["model"],
            "hardware_sku": _SYSTEM,
            "backend": ["vllm"],
            "backend_version": "current",
            "estimation_mode": "op_level",
            "systems_paths": [str(root)],
            "context_length": 512,
            "deployment_mode": ["agg"],
            "gpu_budget": 1,
            "parallel_configs": [{"tp": 1}],
            "agg_block_size": _BLOCK,
            "agg_gpu_memory_utilization": 0.03002,
            "agg_max_num_batched_tokens": [8192],
            "agg_max_num_seqs": [256],
        },
        workload={"isl": 128, "osl": 16, "request_count": 8, "concurrency": 4},
        sweep={"max_trials": 2, "seed": 42},
    )
    if timing != "op_level":
        config.search_space.agg_timing_model = (
            {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0} if timing == "fixed" else {"type": "polynomial"}
        )

    def after_first():
        if change == "release":
            policy.write_text("defaults: {vllm: {current: 0.32.0}}\n")
        elif change == "hardware":
            path = root / f"{_SYSTEM}.yaml"
            spec = yaml.safe_load(path.read_text())
            spec["gpu"]["mem_capacity"] //= 2
            path.write_text(yaml.safe_dump(spec))

    result, observed = _repeat_aggregate(config, after_first)
    if change != "unchanged":
        # Either change invalidates the 512-token capacity check. The 0.32
        # geometry fits this short workload with just 19 full 16-token pages.
        with pytest.raises(NoViableParallelConfig):
            enumerate_branches(config)
        assert result.candidates[-1].reason_category == ReasonCategory.KV_CAPACITY
    else:
        assert observed[0] == observed[1]
    assert result.counts.cache_hits == int(change == "unchanged")
    [winner] = result.selected_candidates
    assert winner.config["backend_version"] == "0.26.0"
    assert winner.metrics["completed_requests"] == 8


def test_cold_default_dataset_policy_matches_warm_predict_and_recommend(
    tmp_path, synthetic_gemma_alias_data, monkeypatch
):
    from aisim_core.data import default_systems as ds
    from tests.unit.data.test_op_publish import _build

    release = "0.26.0"
    root = synthetic_gemma_alias_data
    (root / "query_versions.yaml").write_text(
        f"schema_version: 1\ndefaults: {{vllm: {{current: {release}, previous: null}}}}\noverrides: {{}}\n"
    )
    publication = tmp_path / "custom-policy-publication"
    _build(root, publication)
    monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", str(publication))
    ds.clear_default_systems_cache()
    raw, _ = _gemma_decode_request(tmp_path, release, synthetic_observations=True)
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=8192)
    engine.pop("systems_paths", None)
    engine["kv_transfer"] = {"bandwidth_gb_per_second": 0.05}
    saved_timing = deepcopy(engine["workers"]["decode"]["timing"])
    saved_timing.pop("systems_paths", None)
    for worker in engine["workers"].values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["parallelism"].pop("preset", None)
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
        worker["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    raw["traffic"]["source"].update(input_tokens=4096, output_tokens=16)
    prediction = {"engine": deepcopy(engine), "traffic": raw["traffic"]}
    cold = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    assert ds.resolved_default_systems_path() is None  # Policy lookup fetched no operation tables.
    ds.default_systems_path()
    warm = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    literal = deepcopy(prediction)
    literal["engine"]["backend_version"] = release
    control = prediction_to_replay_spec(CorePredictionConfig.model_validate(literal)).backend_deployment
    # Two layers x K/V x two heads x 128 dimensions x two BF16 bytes.
    expected = 2048
    assert cold.prefill_engine_args["kv_transfer_bytes_per_token"] == expected
    assert warm.prefill_engine_args["kv_transfer_bytes_per_token"] == expected
    assert control.prefill_engine_args["kv_transfer_bytes_per_token"] == expected
    assert _replay(prediction).metrics["mean_ttft_ms"] == _replay(literal).metrics["mean_ttft_ms"]

    # The same cold policy must admit a matching snapshot at Recommend startup.
    engine["workers"]["decode"]["timing"] = saved_timing
    for worker in engine["workers"].values():
        worker["parallelism"]["preset"] = False
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "fresh-recommend-cache"))
    ds.clear_default_systems_cache()
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == release
    assert candidate.metrics["completed_requests"] == 8


def test_predict_saved_source_stages_each_afd_hardware(tmp_path, synthetic_alias_data, monkeypatch):
    from aisim_core.data import default_systems as ds
    from aisim_core.data.config import InitConfig, save_config
    from tests.unit.data.test_default_systems import SHA, DirTransport
    from tests.unit.data.test_op_publish import _build

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    worker = _aggregate_afd(raw)
    _widen_afd_fixture(raw, timing)
    worker["afd"].update(
        n_a_nodes=1,
        n_f_nodes=1,
        f_moe_ep_size=8,
        a_system=_SYSTEM,
        f_system="h100_sxm",
        a_batch_size=18,
        num_microbatches=3,
    )
    shutil.copytree(timing / f"data/{_SYSTEM}", timing / "data/h100_sxm")
    # The two packaged SKUs name different NCCL releases. Both fixtures carry
    # the same authored synthetic communication rows at their own release.
    (timing / "data/h100_sxm/comm/nccl/2.26.2").rename(timing / "data/h100_sxm/comm/nccl/2.27.3")
    shutil.copy(synthetic_alias_data / "perf_data_reuse_manifest.yaml", timing)
    (timing / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {sglang: {current: 0.5.23, previous: 0.5.21}}\noverrides: {}\n"
    )
    published = tmp_path / "mixed-hardware-publication"
    _build(timing, published)
    # Populate a private, offline cache exactly as a downloaded publication.
    ds._fetch_all("o/n", SHA, ds.Cache(), offline=False, max_bytes=10_000_000, transport=DirTransport(published))
    monkeypatch.delenv("AISIM_DATASET", raising=False)
    monkeypatch.delenv("AISIM_DATA_LOCAL", raising=False)
    save_config(InitConfig(repo="o/n", revision=SHA))
    engine = raw["engine"]
    engine.pop("systems_paths", None)
    worker["timing"].pop("systems_paths", None)
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    saved_source = _replay(prediction)
    monkeypatch.setenv("AISIM_DATASET", f"o/n@{SHA}")
    explicit_pin = _replay(prediction)
    assert saved_source.metrics["completed_requests"] == explicit_pin.metrics["completed_requests"] == 8
    assert saved_source.metrics["mean_tpot_ms"] == explicit_pin.metrics["mean_tpot_ms"]


@pytest.mark.parametrize("consumer", ["predict", "recommend", "direct"])
def test_identity_bound_forest_keeps_alias_and_selected_transfer(tmp_path, synthetic_gemma_alias_data, consumer):
    from dataclasses import replace

    raw, hardware = _gemma_decode_request(tmp_path, "0.32.0", synthetic_observations=True)
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=512)
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.26.0}}\n")
    engine["workers"]["prefill"]["timing"] = {
        "estimation_mode": "op_level",
        "systems_paths": [str(hardware), str(synthetic_gemma_alias_data)],
    }
    engine["workers"]["decode"]["timing"] = {
        **_frozen_role_controls(tmp_path, "decode"),
        "systems_paths": [str(synthetic_gemma_alias_data)],
    }
    for worker in engine["workers"].values():
        worker["parallelism"] = {key: value for key, value in _DECODE_SHAPE.items() if key != "preset"}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    engine["kv_transfer"] = {"bandwidth_gb_per_second": 0.05}
    prediction = {"engine": deepcopy(engine), "traffic": raw["traffic"]}
    # Bind the synthetic forest to its authored canonical identity, including
    # current. Core rejects a literal rewrite even if its policy is equivalent.
    initial = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    identity = deepcopy(initial.backend_deployment.decode_engine_args["timing_model"]["config"])
    identity["backend_version"] = "current"
    for field in (
        "estimator_config",
        "estimation_mode",
        "fallback_policy",
        "systems_paths",
        "database_mode",
        "transfer_policy",
        "strict_provenance",
    ):
        identity.pop(field, None)
    path = tmp_path / "decode.json"
    artifact = json.loads(path.read_text())
    artifact["metadata"]["identity"] = identity
    path.write_text(json.dumps(artifact))
    if consumer == "recommend":
        for worker in engine["workers"].values():
            worker["parallelism"]["preset"] = False
        [candidate] = _planner_run(raw).selected_candidates
        assert candidate.prediction_config["engine"]["backend_version"] == "0.32.0"
        spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(candidate.prediction_config))
    else:
        spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    assert spec.backend_deployment.backend_version == "0.32.0"
    assert spec.backend_deployment.decode_engine_args["timing_model"]["config"]["backend_version"] == "current"
    # Independent cache geometry: 2 layers * K/V * 8 heads * 128 * BF16.
    assert spec.backend_deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 8192
    if consumer == "direct":
        spec = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version="current"))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        replayed = runner.run(spec)
        control = replace(
            spec,
            backend_deployment=replace(
                spec.backend_deployment,
                backend_version="0.32.0",
                prefill_engine_args={
                    **spec.backend_deployment.prefill_engine_args,
                    "kv_transfer_bytes_per_token": 8192,
                },
            ),
        )
        assert replayed.metrics["mean_ttft_ms"] == runner.run(control).metrics["mean_ttft_ms"]
        assert replayed.metrics["completed_requests"] == 8
    finally:
        runner.close()
    # A forest policy must still agree with the actual ordinary timing source.
    (synthetic_gemma_alias_data / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.26.0}}\n")
    with pytest.raises(ValueError, match="different backend versions"):
        # Keep ordinary timing on 0.32 while the forest's policy moves to 0.26.
        ordinary = tmp_path / "ordinary"
        shutil.copytree(synthetic_gemma_alias_data, ordinary)
        (ordinary / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
        prediction["engine"]["workers"]["prefill"]["timing"]["systems_paths"] = [str(ordinary)]
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
def test_direct_fixed_peer_sizes_at_snapshot_release(tmp_path, synthetic_gemma_alias_data, timing):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw, hardware = _gemma_decode_request(tmp_path, "0.32.0", synthetic_observations=True)
    engine = raw["engine"]
    engine.update(backend_version="0.32.0", context_length=512)
    for worker in engine["workers"].values():
        worker["parallelism"] = {key: value for key, value in _DECODE_SHAPE.items() if key != "preset"}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    args = spec.backend_deployment.prefill_engine_args
    args.pop("num_gpu_blocks")
    args.update(
        aic_backend="vllm",
        aic_system=_SYSTEM,
        aic_model_path=engine["model"],
        aic_backend_version="current",
        systems_path=_hardware_policy(tmp_path, "0.26.0"),
        gpu_memory_utilization=0.03002,
        max_num_batched_tokens=8192,
        max_num_seqs=256,
    )
    if timing == "polynomial":
        args["timing_model"] = {"type": "polynomial"}
    aliased = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version="current"))
    materialized = _materialize_engine_execution_spec(aliased, trace_block_size=_BLOCK, record_per_request=False)
    assert materialized["spec"]["engine"]["prefill"]["rank"]["num_gpu_blocks"] == 19
    # Preserve the peer's hardware. The snapshot root has a different policy.
    assert (hardware / "query_versions.yaml").is_file()


@pytest.mark.parametrize("requested", [None, "current"])
def test_packed_snapshot_with_afd_needs_only_policy_offline(tmp_path, synthetic_alias_data, monkeypatch, requested):
    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    # Replace the synthetic regression with a packed, calibrated op snapshot.
    model = _calibrate(
        _native(
            "prefill",
            model=engine["model"],
            backend="sglang",
            backend_version="0.5.23",
            systems_paths=[str(timing)],
            kv_block_size=1,
        ),
        "prefill",
    )
    path = _moved(model, tmp_path, "packed-prefill", include_perf_db=True)
    engine["workers"]["prefill"]["timing"] = {
        "estimation_mode": "op_level",
        "fallback_policy": "deny",
        "estimator_config": {"state_snapshot": {"path": str(path)}},
    }
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["decode"]["afd"].pop(name)
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(timing)]
    engine.pop("systems_paths", None)
    if requested is None:
        engine.pop("backend_version", None)
    _switch_to_empty_cache(tmp_path, monkeypatch)
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == "0.5.23"
    assert candidate.metrics["completed_requests"] == 8
    replayed = _replay(candidate.prediction_config)
    assert replayed.metrics["completed_requests"] == 8
    assert replayed.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]


def test_default_policy_stays_with_composed_tables_after_retarget(tmp_path, synthetic_gemma_alias_data, monkeypatch):
    from aisim_core.data import default_systems as ds
    from tests.unit.data.test_op_publish import _build

    root = synthetic_gemma_alias_data
    policy = root / "query_versions.yaml"
    publications = []
    for release in ("0.26.0", "0.32.0"):
        policy.write_text(
            f"schema_version: 1\ndefaults: {{vllm: {{current: {release}, previous: null}}}}\noverrides: {{}}\n"
        )
        publication = tmp_path / f"publication-{release}"
        _build(root, publication)
        publications.append(publication)
    selected = tmp_path / "selected"
    selected.symlink_to(publications[0], target_is_directory=True)
    monkeypatch.setenv("AISIM_OP_LATENCY_LOCAL", str(selected))
    ds.clear_default_systems_cache()
    ds.default_systems_path()
    selected.unlink()
    selected.symlink_to(publications[1], target_is_directory=True)
    raw, _ = _gemma_decode_request(tmp_path, "0.26.0", synthetic_observations=True)
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=8192, kv_transfer={"bandwidth_gb_per_second": 0.05})
    engine.pop("systems_paths", None)
    for worker in engine["workers"].values():
        worker["parallelism"] = {key: value for key, value in _DECODE_SHAPE.items() if key != "preset"}
        worker["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    omitted = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    engine["systems_paths"] = ["default"]
    explicit = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    assert omitted.backend_deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 2048
    assert explicit.backend_deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 2048


@pytest.mark.parametrize("omitted", [None, "routing_location", "f_moe_ep_size", "null_ep"])
@pytest.mark.parametrize("conflict", [False, True])
def test_direct_afd_split_validates_pool_release(tmp_path, synthetic_alias_data, conflict, omitted):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    engine["backend_version"] = "0.5.23"
    engine["workers"]["prefill"]["timing"].update(estimation_mode="fpm_regression", fallback_policy="deny")
    engine["workers"]["prefill"]["parallelism"].pop("preset", None)
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    topology = spec.backend_deployment.decode_engine_args["afd"]
    if omitted == "null_ep":
        topology["f_moe_ep_size"] = None
    elif omitted is not None:
        topology.pop(omitted)
    if conflict:
        for family in ("gemm", "attention", "moe"):
            parent = timing / f"data/{_SYSTEM}/{family}/sglang"
            shutil.copytree(parent / "0.5.23", parent / "0.5.25")
        (timing / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.25, previous: 0.5.23}}\n")
    metadata = deepcopy(spec.backend_deployment.performance_model_metadata)
    metadata["decode"]["estimator"]["systems_paths"] = [str(timing)]
    aliased = replace(
        spec,
        backend_deployment=replace(
            spec.backend_deployment, backend_version="current", performance_model_metadata=metadata
        ),
    )
    if conflict:
        with pytest.raises(ValueError, match="split replay requires one concrete backend_version"):
            _materialize_engine_execution_spec(aliased, trace_block_size=1, record_per_request=False)
    else:
        execution = _materialize_engine_execution_spec(aliased, trace_block_size=1, record_per_request=False)
        assert execution["spec"]["engine"]["decode"]["rank"]["timing_model"]["config"]["backend_version"] == "0.5.23"
        runner = EngineReplayRunnerFactory().create(0)
        try:
            assert runner.run(aliased).metrics["completed_requests"] == 8
        finally:
            runner.close()


@pytest.mark.parametrize("strict_sla", [False, True])
def test_queued_replay_score_is_not_cached_under_old_hardware(tmp_path, synthetic_alias_data, strict_sla):
    from aisim.sweeper.config import OptimizationGoal
    from aisim.sweeper.sampler import Suggestion
    from aisim.sweeper.search import Sweeper

    root = synthetic_alias_data
    hardware = root / f"{_SYSTEM}.yaml"
    original = hardware.read_text()
    edited = yaml.safe_load(original)
    shutil.copytree(root / edited["data_dir"], root / "slower")
    _slow_gemm(root / "slower/gemm/vllm/0.32.0/gemm_perf.parquet", 5)
    edited["data_dir"] = "slower"
    config = _external_sdk_search(
        _external_op_config([str(root)], worker_type="aggregated"),
        role="agg",
        systems_paths=[str(root)],
        deployment_mode=["agg"],
        gpu_budget=1,
        parallel_configs=[{"tp": 1}],
        agg_num_gpu_blocks=1024,
        agg_block_size=_BLOCK,
        agg_max_num_batched_tokens=[4096, 8192],
        agg_max_num_seqs=[256],
    )
    if strict_sla:
        config.goal = OptimizationGoal(target="throughput", sla={"ttft_ms": 1500.0}, strict_sla=True)
    config.sweep.max_trials = 3
    config.sweep.max_rounds = 2
    config.sweep.candidates_per_round = 2
    config.sweep.parallel_evals = 1
    config.sweep.max_eval_seconds = None

    class Sampler:
        def __init__(self, branch, *args, **kwargs):
            self.branch = branch
            self.round = 0

        def suggest(self, count):
            self.round += 1
            return [
                Suggestion(
                    selection={
                        "deployment_mode": "agg",
                        "backend": "vllm",
                        "agg_max_num_batched_tokens": tokens,
                        "agg_max_num_seqs": 256,
                    },
                    parallel_config=self.branch.parallel_configs[0],
                    handle=None,
                )
                for tokens in ([8192, 4096] if self.round == 1 else [4096])
            ]

        def observe(self, *args):
            pass

        def observe_infeasible(self, suggestion, reason):
            assert strict_sla and "strict aggregate SLA violation" in reason

    records = []

    def on_candidate(record):
        records.append(record)
        hardware.write_text(yaml.safe_dump(edited) if len(records) == 1 else original)

    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), sampler_factory=Sampler, show_progress=False).run(
        config, top_n=None, on_candidate=on_candidate
    )
    assert result.counts.cache_hits == 0
    assert result.counts.infeasible == int(strict_sla)
    assert len(records) == 3
    assert records[1].metrics["mean_ttft_ms"] > records[2].metrics["mean_ttft_ms"]
    assert records[2].metrics["mean_ttft_ms"] == records[0].metrics["mean_ttft_ms"]


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
def test_memory_only_capacity_keeps_worker_hardware_under_pin(
    tmp_path, synthetic_gemma_alias_data, monkeypatch, timing
):
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search import Sweeper
    from tests.unit.data.test_op_publish import _build

    raw, hardware = _gemma_decode_request(tmp_path, "0.32.0", synthetic_observations=True)
    spec_path = hardware / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    spec["gpu"]["mem_capacity"] //= 2
    spec_path.write_text(yaml.safe_dump(spec))
    published = tmp_path / "pinned-data"
    _build(synthetic_gemma_alias_data, published)
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=512, systems_paths=[str(hardware)])
    prefill = engine["workers"]["prefill"]
    engine["workers"]["decode"]["kv_cache"] = {"block_size": _BLOCK}
    prefill["timing"] = {"type": timing, **({"prefill_ms": 1.0, "decode_ms": 1.0} if timing == "fixed" else {})}
    prefill["parallelism"] = deepcopy(_DECODE_SHAPE)
    prefill["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
    prefill["kv_cache"] = {"block_size": 16, "capacity": {"memory_fraction": 0.06004}}
    raw["traffic"]["source"]["input_tokens"] = 384
    raw["optimizer"].update(max_trials=1, seed=42)
    # Replay's independent capacity materialization yields 19 * 16 = 304
    # tokens on this worker. A 512-token context must never win Recommend.
    prediction = {"engine": deepcopy(engine), "traffic": raw["traffic"]}
    for worker in prediction["engine"]["workers"].values():
        worker.get("parallelism", {}).pop("preset", None)
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    assert deployment.prefill_engine_args["num_gpu_blocks"] == 19
    try:
        config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    except NoViableParallelConfig:
        return
    assert not result.selected_candidates
    assert result.counts.infeasible == 1


@pytest.mark.parametrize("retain", [False, True])
def test_frozen_aggregate_rechecks_automatic_capacity_at_selected_release(tmp_path, synthetic_gemma_alias_data, retain):
    from aisim.sweeper.model_hw import NoViableParallelConfig
    from aisim.sweeper.search import Sweeper

    raw, _, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    (Path(ordinary) / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.26.0}}\n")
    engine = raw["engine"]
    worker = engine["workers"]["decode"]
    worker["timing"] = {}
    worker["kv_cache"] = {"block_size": 16, "capacity": {"memory_fraction": 0.03002}}
    engine.update(mode="aggregated", systems_paths=[ordinary], workers={"aggregated": worker})
    raw["optimizer"].update(max_trials=1, seed=42)
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    controls = _frozen_role_controls(tmp_path, "aggregated")
    path = tmp_path / "aggregated.json"
    artifact = json.loads(path.read_text())
    store = artifact["stores"].pop("pure_aggregated")
    artifact["stores"] = dict.fromkeys(("pure_prefill", "pure_decode", "contains_locally_mixed"), store)
    path.write_text(json.dumps(artifact))
    timing = _external_op_config(
        [ordinary], model=engine["model"], worker_type="aggregated", backend_version="next", **controls
    )
    if retain:
        (Path(ordinary) / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0, previous: 0.26.0}}\n")
        timing["backend_version"] = "previous"
    # Frozen timing resolves next=0.32 while the unversioned search initially
    # sizes current=0.26. The former needs four times as much KV per token.
    fields = config.search_space.model_dump()
    fields.update(backend_version=None, agg_timing_model={"type": "external", "provider": "aic", "config": timing})
    config.search_space = SearchSpace.model_validate(fields)
    if retain:
        [candidate] = (
            Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config).selected_candidates
        )
        assert candidate.metrics["completed_requests"] == 8
        return
    try:
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    except NoViableParallelConfig:
        return
    assert not result.selected_candidates
    assert result.counts.infeasible == 1


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("peer", ["ordinary", "frozen"])
def test_memory_only_peer_ignores_unrelated_timing_release(tmp_path, synthetic_gemma_alias_data, timing, peer):
    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, timing)
    _add_fleet_version(hardware, "0.26.0")
    engine = raw["engine"]
    engine["backend_version"] = "current"
    engine["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    if peer == "frozen":
        engine["workers"]["decode"]["timing"] = {
            **_frozen_role_controls(tmp_path, "decode"),
            "systems_paths": [ordinary],
        }
    raw["optimizer"].update(max_trials=1, seed=42)
    prediction = {"engine": deepcopy(engine), "traffic": raw["traffic"]}
    for worker in prediction["engine"]["workers"].values():
        worker["parallelism"].pop("preset", None)
    assert _replay(prediction).metrics["completed_requests"] == 8
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == "0.32.0"
    replayed = _replay(candidate.prediction_config)
    assert replayed.metrics["completed_requests"] == candidate.metrics["completed_requests"] == 8
    assert replayed.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
def test_memory_only_peer_requires_literal_on_timing_worker(tmp_path, synthetic_gemma_alias_data, timing, monkeypatch):
    from aisim_core.sdk.perf_database import UnlistedQueryVersionError

    monkeypatch.delenv("AIC_ALLOW_UNLISTED_VERSIONS", raising=False)
    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, timing, multi_root=True)
    engine = raw["engine"]
    engine["backend_version"] = "0.32.0"
    engine["workers"]["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    for worker in engine["workers"].values():
        worker["parallelism"].pop("preset", None)
    _add_fleet_version(hardware, "0.26.0")
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    assert _replay(prediction).metrics["completed_requests"] == 8

    # The memory-only role admits 0.26.0, but the ordinary timing role does not.
    engine["backend_version"] = "0.26.0"
    engine["workers"]["decode"]["timing"]["systems_paths"] = [ordinary]
    with pytest.raises(UnlistedQueryVersionError, match="0.26.0"):
        prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))


def test_memory_only_worker_keeps_ordinary_peers_dataset_pin(tmp_path, synthetic_gemma_alias_data, monkeypatch):
    from aisim.sweeper import search_space as search_space_module
    from tests.unit.data.test_op_publish import _build

    raw, hardware = _gemma_decode_request(tmp_path, "0.32.0", synthetic_observations=True)
    path = hardware / f"{_SYSTEM}.yaml"
    spec = yaml.safe_load(path.read_text())
    full_capacity = spec["gpu"]["mem_capacity"]
    spec["gpu"]["mem_capacity"] //= 2
    path.write_text(yaml.safe_dump(spec))
    published = tmp_path / "pinned-peer-data"
    _build(synthetic_gemma_alias_data, published)
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    engine = raw["engine"]
    engine.update(backend_version="0.32.0", context_length=512, systems_paths=[str(hardware)])
    for worker in engine["workers"].values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
        worker["kv_cache"] = {"block_size": 16, "capacity": {"memory_fraction": 0.08}}
    engine["workers"]["decode"]["timing"] = {"estimation_mode": "op_level"}
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    seen_capacities = set()
    original = search_space_module.resolve_model_hardware

    def record_hardware(*args, **kwargs):
        result = original(*args, **kwargs)
        seen_capacities.add(result.vram_per_gpu)
        return result

    monkeypatch.setattr(search_space_module, "resolve_model_hardware", record_hardware)
    assert search_space_module.enumerate_branches(config)
    # Shared authored roots do not imply shared effective hardware: fixed
    # prefill uses the smaller worker, ordinary decode still uses the pin.
    assert seen_capacities == {full_capacity, full_capacity // 2}


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("fraction", [0.03002, 0.08])
@pytest.mark.parametrize("named_default", [False, True])
@pytest.mark.parametrize("named_hardware", [False, True])
def test_memory_only_worker_uses_ordinary_default_release(
    tmp_path, synthetic_gemma_alias_data, monkeypatch, timing, fraction, named_default, named_hardware
):
    from tests.unit.data.test_op_publish import _build

    raw, hardware = _gemma_decode_request(tmp_path, "0.26.0", synthetic_observations=True)
    published = tmp_path / "decode-data"
    _build(synthetic_gemma_alias_data, published)
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    engine = raw["engine"]
    engine.update(context_length=512, systems_paths=[str(hardware)])
    engine.pop("backend_version", None)
    if timing == "fixed":
        engine.pop("kv_transfer")
    raw["traffic"]["source"]["input_tokens"] = 384
    workers = engine["workers"]
    for worker in workers.values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
        worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
        worker["kv_cache"] = {"block_size": 16, "capacity": {"memory_fraction": 0.08}}
    workers["prefill"]["kv_cache"]["capacity"]["memory_fraction"] = fraction
    if timing == "polynomial":
        workers["prefill"]["timing"] = {"type": timing}
    workers["decode"]["timing"] = {"estimation_mode": "op_level"}
    if named_default:
        workers["decode"]["timing"]["systems_paths"] = ["default"]
    if named_hardware:
        workers["prefill"]["hardware"] = _SYSTEM
    if fraction == 0.08:
        result = _planner_run(raw)
        assert len(result.selected_candidates) == 1, [(record.status, record.reason) for record in result.candidates]
        [candidate] = result.selected_candidates
        assert candidate.config["backend_version"] == "0.32.0"
        assert (
            _replay(candidate.prediction_config).metrics["completed_requests"]
            == candidate.metrics["completed_requests"]
            == 8
        )
    else:
        # The only split is too small for its requested 512-token context.
        with pytest.raises(RuntimeError, match="NoViableParallelConfig"):
            _planner_run(raw)
        for worker in workers.values():
            worker["parallelism"].pop("preset", None)
        for version in ("current", "0.32.0", None):
            prediction = {"engine": dict(engine, backend_version=version), "traffic": raw["traffic"]}
            deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
            assert deployment.backend_version == "0.32.0"
            assert deployment.prefill_engine_args["num_gpu_blocks"] == 19
            if timing == "polynomial":
                assert deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 8192
            assert _replay(prediction).metrics["completed_requests"] == 0


@pytest.mark.parametrize("pin", ["none", "matching", "pinned_alias", "conflict", "pin_conflict", "alias_conflict"])
def test_afd_scored_literal_keeps_frozen_identity(tmp_path, synthetic_alias_data, monkeypatch, pin):
    from tests.unit.data.test_op_publish import _build

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    engine["backend_version"] = "0.5.23"
    prefill = engine["workers"]["prefill"]
    prefill["parallelism"].pop("preset")
    prefill["timing"] = _frozen_role_controls(tmp_path, "prefill")
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(timing)]
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    identity = RustForwardPassPerfModel.learned_identity(deployment.prefill_engine_args["timing_model"]["config"])
    identity["backend_version"] = "current"
    path = tmp_path / "prefill.json"
    artifact = json.loads(path.read_text())
    artifact["metadata"]["identity"] = identity
    path.write_text(json.dumps(artifact))
    if pin == "none":
        (timing / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.25, previous: 0.5.23}}\n")
    else:
        from aisim_core.data import ensure

        # The synthetic topology has one GPU per node. Supply that hardware
        # definition when the pinned operation dataset is composed.
        monkeypatch.setattr(ensure, "PACKAGED_SYSTEMS_DIR", timing)
        published = tmp_path / "afd-data"
        shutil.copy(synthetic_alias_data / "perf_data_reuse_manifest.yaml", timing)
        (timing / "query_versions.yaml").write_text(
            "schema_version: 1\ndefaults: {sglang: {current: 0.5.23, previous: 0.5.21}}\noverrides: {}\n"
        )
        if pin in ("pin_conflict", "alias_conflict"):
            for family in ("gemm", "attention", "moe"):
                source = timing / f"data/{_SYSTEM}/{family}/sglang/0.5.23"
                shutil.copytree(source, source.with_name("0.5.25"))
            (timing / "query_versions.yaml").write_text(
                "schema_version: 1\ndefaults: {sglang: {current: 0.5.25, previous: 0.5.23}}\noverrides: {}\n"
            )
        _build(timing, published)
        monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
        if pin == "alias_conflict":
            from aisim_core.data.ensure import DataConflictError

            engine["backend_version"] = "current"
            with pytest.raises(DataConflictError, match="0.5.23.*0.5.25"):
                prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
            return
        if pin == "pin_conflict":
            with pytest.raises(ValueError, match="0.5.25"):
                prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
            return
        if pin == "pinned_alias":
            engine["backend_version"] = "current"
        if pin == "conflict":
            (hardware / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.25}}\n")
            with pytest.raises(ValueError, match="prefill snapshot records 'current'"):
                prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
            return
    assert _replay(prediction).metrics["completed_requests"] == 8
    prefill["parallelism"]["preset"] = False
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["decode"]["afd"].pop(name)
    # Keep the synthetic packaged hardware in this process during selection.
    from aisim.recommend import _run_recommendation

    [candidate] = _run_recommendation(
        CoreRecommendationConfig.model_validate(raw),
        stack="engine",
        runner_factory=EngineReplayRunnerFactory(),
        show_progress=False,
    ).selected_candidates
    assert candidate.prediction_config["engine"]["backend_version"] == "0.5.23"
    replayed = _replay(candidate.prediction_config)
    assert replayed.metrics["completed_requests"] == candidate.metrics["completed_requests"] == 8
    assert replayed.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]


@pytest.mark.parametrize(
    ("requested", "local_tables", "conflict"),
    [
        ("previous", False, True),
        ("previous", True, False),
        ("0.26.0", False, True),
        ("next", False, False),
        ("current", True, False),
        (None, True, False),
        ("0.32.0", True, False),
        ("current", False, False),
    ],
)
@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("field", ["aic_backend_version", "backend_version"])
def test_direct_memory_only_peer_version(
    tmp_path, synthetic_gemma_alias_data, requested, local_tables, conflict, timing, field
):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw, _ = _gemma_decode_request(tmp_path, "0.32.0", synthetic_observations=True)
    engine = raw["engine"]
    engine.update(backend_version="0.32.0", context_length=512)
    engine["workers"]["decode"]["timing"] = {
        "systems_paths": [str(synthetic_gemma_alias_data)],
        "estimation_mode": "op_level",
    }
    for worker in engine["workers"].values():
        worker["parallelism"] = {key: value for key, value in _DECODE_SHAPE.items() if key != "preset"}
        worker["kv_cache"] = {"block_size": _BLOCK, "capacity": {"type": "fixed", "blocks": 1024}}
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    root = (
        _hardware_policy(tmp_path, "0.26.0")
        if local_tables
        else _hardware_policy(tmp_path, "0.32.0", previous="0.26.0")
    )
    if local_tables:
        _add_fleet_version(root, "0.26.0")
        if requested == "previous":
            (Path(root) / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.35.0, previous: 0.32.0}}\n")
    args = spec.backend_deployment.prefill_engine_args
    args.pop("num_gpu_blocks")
    args.update(
        aic_backend="vllm",
        aic_system=_SYSTEM,
        aic_model_path=engine["model"],
        systems_path=root,
        gpu_memory_utilization=0.03002,
        max_num_batched_tokens=8192,
        max_num_seqs=256,
    )
    if field == "backend_version":
        # The capacity resolver defaults to H200 when the caller omits it.
        args.pop("aic_system")
    if requested is not None:
        args[field] = requested
    if timing == "polynomial":
        args["timing_model"] = {"type": "polynomial"}
    aliased = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version="current"))
    if conflict:
        with pytest.raises(ValueError, match="conflicts with BackendDeploymentSpec"):
            _materialize_engine_execution_spec(aliased, trace_block_size=_BLOCK, record_per_request=False)
        return
    result = _materialize_engine_execution_spec(aliased, trace_block_size=_BLOCK, record_per_request=False)
    assert result["spec"]["engine"]["prefill"]["rank"]["num_gpu_blocks"] == 19
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(aliased).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("version", ["", "current", "0.5.23"])
def test_direct_afd_defaults_f_system_to_a_system(tmp_path, synthetic_alias_data, version):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    engine["backend_version"] = "0.5.23"
    prefill = engine["workers"]["prefill"]
    prefill["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    prefill["parallelism"].pop("preset", None)
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    topology = spec.backend_deployment.decode_engine_args["afd"]
    topology["a_system"] = _SYSTEM
    topology.pop("f_system", None)
    metadata = deepcopy(spec.backend_deployment.performance_model_metadata)
    metadata["decode"].pop("hardware", None)
    metadata["decode"]["estimator"]["systems_paths"] = [str(timing)]
    direct = replace(
        spec,
        backend_deployment=replace(
            spec.backend_deployment, backend_version=version, performance_model_metadata=metadata
        ),
    )
    execution = _materialize_engine_execution_spec(direct, trace_block_size=1, record_per_request=False)
    rank = execution["spec"]["engine"]["decode"]["rank"]
    assert rank["afd"]["f_pool"]["system"] == rank["afd"]["a_pool"]["system"] == _SYSTEM
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(direct).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("version", [None, "current"])
@pytest.mark.parametrize("local_root", [False, True])
def test_flat_split_role_normalizes_selected_identity(tmp_path, synthetic_gemma_alias_data, version, local_root):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw, _, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    (Path(ordinary) / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.26.0}}\n")
    engine = raw["engine"]
    engine["backend_version"] = "0.26.0"
    for worker in engine["workers"].values():
        worker["parallelism"].pop("preset", None)
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    decode = {
        "worker_type": "decode",
        "aic_backend": "vllm",
        "aic_system": _SYSTEM,
        "aic_model_path": engine["model"],
        "block_size": 16,
        "num_gpu_blocks": 1024,
    }
    if local_root:
        decode["systems_path"] = ordinary
    if version:
        decode["aic_backend_version"] = version
    prefill = deepcopy(spec.backend_deployment.prefill_engine_args)
    if local_root:
        prefill.pop("num_gpu_blocks")
        prefill.update(
            aic_backend="vllm",
            aic_system=_SYSTEM,
            aic_model_path=engine["model"],
            systems_path=ordinary,
            gpu_memory_utilization=0.03002,
            max_num_batched_tokens=8192,
            max_num_seqs=256,
        )
    direct = replace(
        spec,
        backend_deployment=replace(
            spec.backend_deployment,
            backend_version="",
            prefill_engine_args=prefill,
            decode_engine_args=decode,
        ),
    )
    execution = _materialize_engine_execution_spec(direct, trace_block_size=16, record_per_request=False)
    ranks = execution["spec"]["engine"]
    expected = "0.26.0" if local_root else "0.32.0"
    assert ranks["decode"]["rank"]["timing_model"]["config"]["backend_version"] == expected
    if local_root:
        # 2,048 B/token at the selected 0.26 release, not 8,192 B/token
        # from the ambient 0.32 policy: the independent pool bound is 269 blocks.
        assert ranks["prefill"]["rank"]["num_gpu_blocks"] == 269
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(direct).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("conflict", [False, True])
@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
def test_implicit_fixed_split_compares_capacity_releases(tmp_path, synthetic_gemma_alias_data, conflict, timing):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    raw, hardware = _gemma_decode_request(tmp_path, "0.26.0", synthetic_observations=True)
    shutil.copy(PACKAGED_SYSTEMS_DIR / "h100_sxm.yaml", hardware)
    (hardware / "query_versions.yaml").write_text(
        yaml.safe_dump(
            {
                "overrides": {
                    _SYSTEM: {"vllm": {"current": "0.26.0"}},
                    "h100_sxm": {"vllm": {"current": "0.32.0" if conflict else "0.26.0"}},
                }
            }
        )
    )
    engine = raw["engine"]
    engine.pop("backend_version", None)
    engine.pop("kv_transfer")
    engine.update(context_length=512, systems_paths=[str(hardware)])
    for role, sku, fraction in (
        ("prefill", _SYSTEM, 0.03002),
        ("decode", "h100_sxm", 0.05291025),
    ):
        worker = engine["workers"][role]
        worker.update(
            hardware=sku,
            timing={
                "type": timing,
                **({"prefill_ms": 1.0, "decode_ms": 1.0} if timing == "fixed" else {}),
            },
            parallelism={key: value for key, value in _DECODE_SHAPE.items() if key != "preset"},
            scheduler={"max_batched_tokens": 8192, "max_sequences": 256},
            kv_cache={"block_size": 16, "capacity": {"memory_fraction": fraction}},
        )
    prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
    if conflict:
        with pytest.raises(ValueError, match="heterogeneous P/D hardware requires one common backend_version"):
            prediction_to_replay_spec(prediction)
    else:
        deployment = prediction_to_replay_spec(prediction).backend_deployment
        assert deployment.backend_version == "0.26.0"
        assert deployment.prefill_engine_args["num_gpu_blocks"] == 269
        assert deployment.decode_engine_args["num_gpu_blocks"] >= 32
        assert _replay(prediction).metrics["completed_requests"] == 8


@pytest.mark.parametrize("explicit", [False, True])
def test_fixed_split_missing_policy_retains_measured_default(tmp_path, synthetic_gemma_alias_data, explicit):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    raw, _, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    engine["backend_version"] = "0.32.0"
    for worker in engine["workers"].values():
        worker["parallelism"].pop("preset", None)
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    Path(ordinary, "query_versions.yaml").unlink()
    args = dict(
        timing_model={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
        aic_backend="vllm",
        aic_system=_SYSTEM,
        aic_model_path=engine["model"],
        systems_path=ordinary,
        gpu_memory_utilization=0.08,
        block_size=16,
    )
    direct = replace(
        spec,
        backend_deployment=replace(
            spec.backend_deployment,
            backend_version="current" if explicit else "",
            prefill_engine_args={**args, "worker_type": "prefill"},
            decode_engine_args={**args, "worker_type": "decode"},
        ),
    )
    if explicit:
        with pytest.raises(ValueError, match="cannot resolve.*current"):
            _materialize_engine_execution_spec(direct, trace_block_size=16, record_per_request=False)
    else:
        runner = EngineReplayRunnerFactory().create(0)
        try:
            assert runner.run(direct).metrics["completed_requests"] == 8
        finally:
            runner.close()


@pytest.mark.parametrize("consumer", ["predict", "replay"])
def test_implicit_fixed_split_does_not_pin_next(tmp_path, synthetic_gemma_alias_data, consumer):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec
    from aisim_core.sdk import perf_database

    raw, hardware, _ = _ordinary_companion_request(tmp_path, "fixed")
    _add_fleet_version(hardware, "0.26.0")
    engine = raw["engine"]
    engine.pop("backend_version", None)
    for worker in engine["workers"].values():
        worker["parallelism"].pop("preset")
        worker.update(
            hardware=_SYSTEM,
            timing={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            kv_cache={"block_size": 16, "capacity": {"memory_fraction": 0.03002}},
        )
    if consumer == "replay":
        # Keep compilation out of default selection until the direct replay.
        engine["backend_version"] = "0.26.0"
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    assert spec.backend_deployment.backend_version == "0.26.0"
    if consumer == "replay":
        for args in (spec.backend_deployment.prefill_engine_args, spec.backend_deployment.decode_engine_args):
            args.pop("num_gpu_blocks")
            args.update(
                aic_backend="vllm",
                aic_system=_SYSTEM,
                aic_model_path=engine["model"],
                systems_path=str(hardware),
                gpu_memory_utilization=0.03002,
            )
        spec = replace(spec, backend_deployment=replace(spec.backend_deployment, backend_version=""))
        _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=False)

    # Reading only the current policy must not freeze the fleet before its first explicit next lookup.
    _add_fleet_version(hardware, "0.36.0")
    assert perf_database.get_version_slots(_SYSTEM, "vllm", [str(hardware)])["next"] == "0.36.0"


@pytest.mark.parametrize("capacity", ["fixed", "automatic"])
def test_afd_fixed_companion_defers_to_local_pools(tmp_path, synthetic_alias_data, monkeypatch, capacity):
    from aisim_core.data import default_systems

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    engine.pop("kv_transfer", None)
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(timing)]
    prefill = engine["workers"]["prefill"]
    prefill["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    (hardware / "query_versions.yaml").unlink()
    prefill["kv_cache"]["capacity"] = (
        {"type": "fixed", "blocks": 16384} if capacity == "fixed" else {"memory_fraction": 0.88}
    )
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    prediction["engine"]["workers"]["prefill"]["parallelism"].pop("preset", None)
    assert _replay(prediction).metrics["completed_requests"] == 8
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["decode"]["afd"].pop(name)
    if capacity == "fixed":
        # No capacity or transfer consumes prefill hardware. Omitted roots must
        # not attempt to compose a default operation dataset on this offline run.
        engine.pop("systems_paths")
        _switch_to_empty_cache(tmp_path, monkeypatch)
        monkeypatch.setattr(
            default_systems, "default_systems_path", lambda: pytest.fail("unused default dataset lookup")
        )
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


@pytest.mark.parametrize("bound, alias", [(False, "current"), (True, "current"), (True, "next")])
def test_frozen_aggregate_native_capacity_keeps_selected_roots(tmp_path, synthetic_gemma_alias_data, bound, alias):
    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    if alias == "next":
        ordinary = str(hardware)
    (Path(ordinary) / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.26.0}}\n")
    engine = raw["engine"]
    worker = engine["workers"]["decode"]
    controls = _frozen_role_controls(tmp_path, "aggregated")
    path = tmp_path / "aggregated.json"
    artifact = json.loads(path.read_text())
    store = artifact["stores"].pop("pure_aggregated")
    artifact["stores"] = dict.fromkeys(("pure_prefill", "pure_decode", "contains_locally_mixed"), store)
    path.write_text(json.dumps(artifact))
    worker.update(
        timing={**controls, "systems_paths": [ordinary]},
        kv_cache={"block_size": 16, "capacity": {"memory_fraction": 0.03002}},
    )
    engine.update(mode="aggregated", backend_version=alias, systems_paths=[ordinary], workers={"aggregated": worker})
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    prediction["engine"]["workers"]["aggregated"]["parallelism"].pop("preset", None)
    if bound:
        literal = deepcopy(prediction)
        literal["engine"]["backend_version"] = "0.26.0"
        deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(literal)).backend_deployment
        config = RustForwardPassPerfModel.normalize_replay_config(
            deployment.agg_engine_args["timing_model"]["config"], "aggregated"
        )
        identity = RustForwardPassPerfModel.learned_identity(config)
        identity["backend_version"] = alias
        artifact["metadata"]["identity"] = identity
        path.write_text(json.dumps(artifact))
    from aisim.runner import _materialize_engine_execution_spec

    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    execution = _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=False)
    rank = execution["spec"]["engine"]["rank"]
    assert rank["num_gpu_blocks"] == 269
    assert rank["timing_model"]["config"]["backend_version"] == (alias if bound else "0.26.0")
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    if alias == "next":
        # The first explicit next lookup pinned 0.26. A late fleet drop must not
        # change that choice when native replay rematerializes automatic capacity.
        _add_fleet_version(hardware, "0.32.0")
    assert _replay(prediction).metrics["completed_requests"] == 8
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8
    if bound and alias == "current":
        assert candidate.prediction_config["engine"]["backend_version"] == "0.26.0"
        Path(ordinary, "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0, previous: 0.26.0}}\n")
        with pytest.raises(ValueError, match="conflicts with deployment"):
            _replay(candidate.prediction_config)


def test_snapshot_forest_alias_stays_local_on_export(tmp_path, synthetic_gemma_alias_data):
    raw, hardware = _gemma_decode_request(tmp_path, "0.32.0", synthetic_observations=True)
    other = tmp_path / "decode-policy"
    shutil.copytree(hardware, other)
    (other / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.33.0, previous: 0.32.0}}\n")
    engine = raw["engine"]
    engine.update(backend_version="0.32.0", context_length=512, systems_paths=[str(hardware)])
    engine.pop("kv_transfer")
    engine["workers"]["prefill"]["timing"] = _frozen_role_controls(tmp_path, "prefill")
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(other)]
    for worker in engine["workers"].values():
        worker["parallelism"] = deepcopy(_DECODE_SHAPE)
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    for worker in prediction["engine"]["workers"].values():
        worker["parallelism"].pop("preset", None)
    deployment = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction)).backend_deployment
    config = deepcopy(deployment.prefill_engine_args["timing_model"]["config"])
    config = RustForwardPassPerfModel.normalize_replay_config(config, "prefill")
    config["deployment_limits"] = deepcopy(_LIMITS)
    identity = RustForwardPassPerfModel.learned_identity(config)
    identity["backend_version"] = "current"
    path = tmp_path / "prefill.json"
    artifact = json.loads(path.read_text())
    artifact["metadata"]["identity"] = identity
    path.write_text(json.dumps(artifact))
    config["backend_version"] = "current"
    config["estimator_config"]["fpm_learned"].pop("source_sha256", None)
    model = RustForwardPassPerfModel.best_available(config)
    try:
        snapshot = _moved(model, tmp_path, "prefill-forest", include_perf_db=False)
    finally:
        model.close()
    engine["workers"]["prefill"]["timing"] = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    assert candidate.prediction_config["engine"]["backend_version"] == "0.32.0"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8

    # Nested ReplaySpec ranks must restore the relocated snapshot before
    # considering its now-stale standalone artifact path.
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec

    exported = prediction_to_replay_spec(CorePredictionConfig.model_validate(candidate.prediction_config))
    execution = _materialize_engine_execution_spec(exported, trace_block_size=16, record_per_request=False)
    prefill = {
        name: execution["spec"]["engine"]["prefill"][name] for name in ("rank", "dp_size", "tensor_parallel_size")
    }
    nested = replace(exported, backend_deployment=replace(exported.backend_deployment, prefill_engine_args=prefill))
    relocated = tmp_path / "relocated-snapshot"
    shutil.move(snapshot, relocated)
    path.unlink()
    prefill["rank"]["timing_model"]["config"]["estimator_config"]["state_snapshot"]["path"] = str(relocated)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(nested).metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("version", ["current", "0.32.0"])
@pytest.mark.parametrize("missing_first", [False, True])
def test_frozen_native_capacity_uses_first_hardware_root(tmp_path, synthetic_gemma_alias_data, version, missing_first):
    from aisim.runner import _materialize_engine_execution_spec

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    path = hardware / f"{_SYSTEM}.yaml"
    system = yaml.safe_load(path.read_text())
    system["gpu"]["mem_capacity"] += 1024**3
    path.write_text(yaml.safe_dump(system))
    if missing_first:
        path.unlink()
        raw["traffic"]["source"]["input_tokens"] = 128
    engine = raw["engine"]
    worker = engine["workers"]["decode"]
    controls = _frozen_role_controls(tmp_path, "aggregated")
    forest = tmp_path / "aggregated.json"
    artifact = json.loads(forest.read_text())
    store = artifact["stores"].pop("pure_aggregated")
    artifact["stores"] = dict.fromkeys(("pure_prefill", "pure_decode", "contains_locally_mixed"), store)
    forest.write_text(json.dumps(artifact))
    roots = [str(hardware), ordinary]
    worker.update(timing={**controls, "systems_paths": roots})
    worker["kv_cache"] = {"block_size": 16, "capacity": {"memory_fraction": 0.03002}}
    worker["parallelism"].pop("preset", None)
    engine.update(mode="aggregated", backend_version=version, systems_paths=roots, workers={"aggregated": worker})
    prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
    spec = prediction_to_replay_spec(prediction)
    execution = _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=False)
    # The extra GiB adds 0.03002 GiB / (16 * 8192 B) = 245.92384
    # pages before rounding the total pool: 265 blocks versus 19.
    assert execution["spec"]["engine"]["rank"]["num_gpu_blocks"] == (19 if missing_first else 265)
    assert _replay(prediction).metrics["completed_requests"] == 8


@pytest.mark.parametrize("geometry", ["transfer", "offload"])
def test_implicit_version_checks_fixed_block_geometry_consumers(tmp_path, synthetic_gemma_alias_data, geometry):
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    raw, hardware = _gemma_decode_request(tmp_path, "0.32.0", synthetic_observations=True)
    shutil.copy(PACKAGED_SYSTEMS_DIR / "h100_sxm.yaml", hardware)
    policy = hardware / "query_versions.yaml"
    policy.write_text("overrides: {h100_sxm: {vllm: {current: 0.26.0}}, h200_sxm: {vllm: {current: 0.32.0}}}\n")
    engine = raw["engine"]
    engine.pop("backend_version", None)
    engine.update(context_length=512, systems_paths=[str(hardware)])
    if geometry == "offload":
        engine.pop("kv_transfer")
    for role, worker in engine["workers"].items():
        worker.update(
            timing={"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0},
            parallelism={key: value for key, value in _DECODE_SHAPE.items() if key != "preset"},
            kv_cache={"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}},
        )
        if role == "prefill":
            worker["hardware"] = "h100_sxm"
            if geometry == "offload":
                worker["kv_cache"]["host_offload"] = {"num_host_blocks": 1024}
        else:
            worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 256}
            worker["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
            worker["kv_cache"]["host_offload"] = {"num_host_blocks": 1024}
    prediction = CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]})
    with pytest.raises(ValueError, match="one common backend_version"):
        prediction_to_replay_spec(prediction)
    policy.write_text("defaults: {vllm: {current: 0.32.0}}\n")
    spec = prediction_to_replay_spec(prediction)
    assert spec.backend_deployment.backend_version == "0.32.0"
    if geometry == "transfer":
        # Two layers * K/V * eight KV heads * 128 * BF16, shared by both ranks.
        assert spec.backend_deployment.prefill_engine_args["kv_transfer_bytes_per_token"] == 8192


@pytest.mark.parametrize("requested", ["", "0.32.0"])
@pytest.mark.parametrize("root_location", ["timing", "role"])
def test_direct_saved_alias_uses_deployed_unknown_system(tmp_path, synthetic_alias_data, requested, root_location):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    raw = _planner_request(None)
    engine = raw["engine"]
    engine.update(backend_version="0.32.0", systems_paths=[str(synthetic_alias_data)])
    for role, worker in engine["workers"].items():
        worker.update(
            parallelism={key: value for key, value in _DECODE_SHAPE.items() if key != "preset"},
            timing={"estimation_mode": "op_level"},
            kv_cache={"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    fitted = _planner("prefill", kinds=("prefill",), backend_version="current", synthetic_observations=True)
    snapshot = _moved(fitted, tmp_path, "unknown-system", include_perf_db=False)
    config = _snapshot_config(snapshot)
    root = _hardware_policy(tmp_path, "0.32.0")
    args = dict(spec.backend_deployment.prefill_engine_args)
    config["systems_paths"] = [root] if root_location == "timing" else []
    if root_location == "role":
        args["systems_path"] = root
    args.update(timing_model={"type": "external", "provider": "aic", "config": config}, aic_system=_SYSTEM)
    direct = replace(
        spec, backend_deployment=replace(spec.backend_deployment, backend_version=requested, prefill_engine_args=args)
    )
    result = _materialize_engine_execution_spec(direct, trace_block_size=16, record_per_request=False)
    assert result["spec"]["engine"]["prefill"]["rank"]["timing_model"]["config"]["system"] == "unknown"
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(direct).metrics["completed_requests"] == 8
    finally:
        runner.close()

    # The timing identity still restores current, but this worker now
    # resolves that alias differently from the ordinary decode worker.
    Path(root, "query_versions.yaml").write_text("defaults: {vllm: {current: 0.26.0}}\n")
    with pytest.raises(ValueError, match="one concrete backend_version|conflicts with BackendDeploymentSpec"):
        _materialize_engine_execution_spec(direct, trace_block_size=16, record_per_request=False)


@pytest.mark.parametrize("timing_kind", ["fixed", "polynomial"])
def test_afd_memory_only_companion_ignores_local_timing_catalog(tmp_path, synthetic_alias_data, timing_kind):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    engine.pop("kv_transfer", None)
    (hardware / "query_versions.yaml").write_text("defaults: {sglang: {current: 0.5.21}}\n")
    for family in ("gemm", "attention"):
        shutil.copytree(
            timing / f"data/{_SYSTEM}/{family}/sglang/0.5.23",
            hardware / f"data/{_SYSTEM}/{family}/sglang/0.5.21",
        )
    prefill = engine["workers"]["prefill"]
    prefill["timing"] = {
        "type": timing_kind,
        **({"prefill_ms": 1.0, "decode_ms": 1.0} if timing_kind == "fixed" else {}),
    }
    prefill["kv_cache"]["capacity"] = {"memory_fraction": 0.88}
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(timing)]
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    prediction["engine"]["workers"]["prefill"]["parallelism"].pop("preset", None)
    assert _replay(prediction).metrics["completed_requests"] == 8
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["decode"]["afd"].pop(name)
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.metrics["completed_requests"] == 8
    assert candidate.prediction_config["engine"]["backend_version"] == "0.5.23"
    assert _replay(candidate.prediction_config).metrics["completed_requests"] == 8


def test_afd_unknown_external_snapshot_needs_no_default_policy(tmp_path, synthetic_alias_data, monkeypatch):
    from aisim.sweeper.search import Sweeper
    from aisim_core.data import default_systems
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    engine.pop("systems_paths", None)
    engine.pop("kv_transfer", None)
    fitted = _planner(
        "prefill",
        kinds=("prefill",),
        model=engine["model"],
        backend="sglang",
        kv_block_size=1,
        synthetic_observations=True,
    )
    snapshot = _moved(fitted, tmp_path, "versionless-external", include_perf_db=False)
    config = _snapshot_config(snapshot)
    config["systems_paths"] = []
    engine["workers"]["prefill"]["timing"] = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(timing)]
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["decode"]["afd"].pop(name)
    search = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    fields = search.search_space.model_dump(mode="python")
    fields["prefill_timing_model"] = {"type": "external", "provider": "aic", "config": config}
    fields["role_estimator_controls"].pop("prefill")
    search.search_space = SearchSpace.model_validate(fields)
    _switch_to_empty_cache(tmp_path, monkeypatch)
    monkeypatch.setattr(default_systems, "default_systems_path", lambda: pytest.fail("unused default policy lookup"))
    [candidate] = (
        Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(search).selected_candidates
    )
    assert candidate.metrics["completed_requests"] == 8
    assert candidate.config["backend_version"] == "0.5.23"


def test_inactive_afd_does_not_defer_aggregate_capacity(tmp_path, synthetic_alias_data):
    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    engine.update(mode={"choices": ["aggregated", "disaggregated"]})
    fixed = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    workers = engine["workers"]
    workers["prefill"]["timing"] = fixed
    workers["prefill"]["kv_cache"]["capacity"] = {"memory_fraction": 0.88}
    workers["aggregated"] = deepcopy(workers["prefill"])
    workers["aggregated"]["kv_cache"]["capacity"] = {"memory_fraction": 0.2}
    workers["decode"]["timing"]["systems_paths"] = [str(timing)]
    path = hardware / f"{_SYSTEM}.yaml"
    system = yaml.safe_load(path.read_text())
    system["gpu"]["mem_capacity"] = 48_000
    system["misc"]["other_mem"] = 0
    path.write_text(yaml.safe_dump(system))
    for name in ("n_a_nodes", "n_f_nodes"):
        workers["decode"]["afd"].pop(name)
    raw["optimizer"].update(max_trials=1, seed=42)
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["deployment_mode"] == "disagg"
    assert candidate.metrics["completed_requests"] == 8


@pytest.mark.parametrize("input_tokens,pinned", [(128, False), (384, False), (128, True)])
def test_review_frozen_recommendation_capacity_matches_hardware(
    tmp_path, synthetic_gemma_alias_data, monkeypatch, input_tokens, pinned
):
    from aisim.runner import _materialize_engine_execution_spec

    raw, hardware, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.32.0}}\n")
    path = (hardware if pinned else Path(ordinary)) / f"{_SYSTEM}.yaml"
    system = yaml.safe_load(path.read_text())
    system["gpu"]["mem_capacity"] += (-1 if pinned else 1) * 1024**3
    path.write_text(yaml.safe_dump(system))
    if pinned:
        # A selected dataset supplies its hardware before narrowing the roots.
        # The smaller unselected worker root cannot prune this viable candidate.
        monkeypatch.setenv("AISIM_DATA_LOCAL", str(synthetic_gemma_alias_data.parent / "gemma-published"))
    engine = raw["engine"]
    engine.update(backend_version="current", context_length=input_tokens + 16)
    decode = engine["workers"]["decode"]
    decode["timing"] = {**_frozen_role_controls(tmp_path, "decode"), "systems_paths": [str(hardware), ordinary]}
    decode["kv_cache"]["capacity"] = {"memory_fraction": 0.03002}
    raw["traffic"]["source"]["input_tokens"] = input_tokens
    raw["traffic"]["load"] = {"type": "kv_capacity_fraction", "fraction": 0.5}
    raw["optimizer"].update(max_trials=1, seed=42)
    if input_tokens == 384:
        # Ordered hardware lookup gives 19 * 16 = 304 tokens, too small
        # for this prompt. The later root's extra GiB is not this worker's.
        with pytest.raises(RuntimeError, match="NoViableParallelConfig"):
            _planner_run(raw)
        return
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["decode_kv_capacity_tokens"] == 304
    assert candidate.config["concurrency"] == 1
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(candidate.prediction_config))
    execution = _materialize_engine_execution_spec(spec, trace_block_size=16, record_per_request=False)
    assert execution["spec"]["engine"]["decode"]["rank"]["num_gpu_blocks"] * 16 == 304
    replayed = _replay(candidate.prediction_config)
    assert replayed.metrics["completed_requests"] == candidate.metrics["completed_requests"] == 8
    assert replayed.metrics["mean_tpot_ms"] == candidate.metrics["mean_tpot_ms"]


@pytest.mark.parametrize("frozen_role", ["prefill", "decode"])
@pytest.mark.parametrize("bound", [None, "0.32.0", "current"])
def test_review_omitted_release_infers_before_frozen_identity(tmp_path, synthetic_gemma_alias_data, frozen_role, bound):
    raw, _, ordinary = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    engine["backend_version"] = "0.32.0"
    for role, worker in engine["workers"].items():
        worker["parallelism"].pop("preset", None)
        worker["timing"] = {"estimation_mode": "op_level", "systems_paths": [ordinary]}
    frozen = engine["workers"][frozen_role]
    frozen["timing"] = {**_frozen_role_controls(tmp_path, frozen_role), "systems_paths": [ordinary]}
    prediction = {"engine": engine, "traffic": raw["traffic"]}
    if bound:
        spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
        config = getattr(spec.backend_deployment, f"{frozen_role}_engine_args")["timing_model"]["config"]
        path = tmp_path / f"{frozen_role}.json"
        artifact = json.loads(path.read_text())
        identity = RustForwardPassPerfModel.learned_identity(config)
        identity["backend_version"] = bound
        artifact["metadata"]["identity"] = identity
        path.write_text(json.dumps(artifact))
    control = _replay(prediction)
    engine.pop("backend_version")
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    assert spec.backend_deployment.backend_version == "0.32.0"
    replayed = _replay(prediction)
    assert replayed.metrics["completed_requests"] == 8
    assert replayed.metrics["mean_ttft_ms"] == control.metrics["mean_ttft_ms"]
    assert replayed.metrics["mean_tpot_ms"] == control.metrics["mean_tpot_ms"]


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
def test_review_omitted_release_with_sized_memory_peer(tmp_path, synthetic_gemma_alias_data, monkeypatch, timing):
    raw, _, _ = _ordinary_companion_request(tmp_path, timing)
    raw["engine"].pop("backend_version", None)
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(synthetic_gemma_alias_data.parent / "gemma-published"))
    [candidate] = _planner_run(raw).selected_candidates
    assert candidate.config["backend_version"] == "0.32.0"
    assert (
        _replay(candidate.prediction_config).metrics["completed_requests"]
        == candidate.metrics["completed_requests"]
        == 8
    )


@pytest.mark.parametrize("timing_role", ["prefill", "decode"])
def test_review_saved_external_operation_peer_release(tmp_path, synthetic_gemma_alias_data, timing_role):
    from aisim.sweeper import build_backend_deployment
    from aisim.sweeper.replay import ReplaySpec
    from aisim.sweeper.search import Sweeper

    raw, hardware, _ = _ordinary_companion_request(tmp_path, "fixed")
    engine = raw["engine"]
    engine["backend_version"] = "0.32.0"
    if timing_role == "prefill":
        engine["workers"]["prefill"], engine["workers"]["decode"] = (
            engine["workers"]["decode"],
            engine["workers"]["prefill"],
        )
    peer = "decode" if timing_role == "prefill" else "prefill"
    (hardware / "query_versions.yaml").write_text("defaults: {vllm: {current: 0.35.0, previous: 0.30.0}}\n")
    for version in ("0.35.0", "0.30.0"):
        _add_fleet_version(hardware, version)
    engine["workers"][peer]["kv_cache"]["capacity"] = {"memory_fraction": 0.08}
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    for worker in prediction["engine"]["workers"].values():
        worker["parallelism"].pop("preset", None)
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    timing = getattr(spec.backend_deployment, f"{timing_role}_engine_args")["timing_model"]
    search = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    fields = search.search_space.model_dump(mode="python")
    fields[f"{timing_role}_timing_model"] = timing
    fields["role_estimator_controls"].pop(timing_role, None)
    search.search_space = SearchSpace.model_validate(fields)
    [candidate] = (
        Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(search).selected_candidates
    )
    saved = json.loads(json.dumps(candidate.config))
    saved.pop("forward_pass_estimators", None)
    deployment = build_backend_deployment(saved, backend_version=saved["backend_version"])
    replay_spec = ReplaySpec(deployment, search.workload.model_dump(mode="json"), search.goal.model_dump(mode="json"))
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(replay_spec).metrics["completed_requests"] == candidate.metrics["completed_requests"] == 8
    finally:
        runner.close()


@pytest.mark.parametrize("alias", ["current", "previous", "next"])
@pytest.mark.parametrize("literal", [False, True])
def test_review_pinned_forest_checks_original_worker_policy(
    tmp_path, synthetic_gemma_alias_data, monkeypatch, alias, literal
):
    from aisim_core.data.ensure import DataConflictError
    from tests.unit.data.test_op_publish import _build

    raw, hardware, _ = _ordinary_companion_request(tmp_path, "fixed")
    root = synthetic_gemma_alias_data
    policy = {
        "current": {"current": "0.32.0", "previous": None},
        "previous": {"current": "0.35.0", "previous": "0.32.0"},
        "next": {"current": "0.26.0", "previous": None},
    }[alias]
    (root / "query_versions.yaml").write_text(
        yaml.safe_dump({"schema_version": 1, "defaults": {"vllm": policy}, "overrides": {}})
    )
    published = tmp_path / "forest-policy-pin"
    _build(root, published)
    # Begin with matching worker and dataset policies to produce a valid export.
    shutil.copy(root / "query_versions.yaml", hardware)
    engine = raw["engine"]
    engine.update(backend_version="0.32.0", systems_paths=[str(hardware)])
    engine["workers"]["decode"]["timing"] = {
        **_frozen_role_controls(tmp_path, "decode"),
        "systems_paths": [str(hardware), str(root)],
    }
    prediction = deepcopy({"engine": engine, "traffic": raw["traffic"]})
    for worker in prediction["engine"]["workers"].values():
        worker["parallelism"].pop("preset", None)
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate(prediction))
    identity = RustForwardPassPerfModel.learned_identity(
        spec.backend_deployment.decode_engine_args["timing_model"]["config"]
    )
    identity["backend_version"] = alias
    path = tmp_path / "decode.json"
    artifact = json.loads(path.read_text())
    artifact["metadata"]["identity"] = identity
    path.write_text(json.dumps(artifact))
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    if not literal:
        prediction["engine"]["backend_version"] = alias
    assert _replay(prediction).metrics["completed_requests"] == 8
    sdk_config = {
        **spec.backend_deployment.decode_engine_args["timing_model"]["config"],
        "backend_version": "0.32.0" if literal else alias,
        "systems_paths": [str(hardware), str(root)],
    }
    model = RustForwardPassPerfModel.best_available(sdk_config)
    model.close()
    # Only the explicit worker changes. A literal export must not let staging
    # erase this policy, including its absence of previous/next.
    (hardware / "query_versions.yaml").write_text("overrides: {h200_sxm: {vllm: {current: 0.28.0}}}\n")
    with pytest.raises((ValueError, DataConflictError), match="frozen backend_version|has no"):
        _replay(prediction)
    with pytest.raises(DataConflictError, match="frozen backend_version"):
        RustForwardPassPerfModel.best_available(sdk_config)


@pytest.mark.parametrize("fixed_blocks", [False, True])
def test_review_afd_compiled_roots_survive_peer_sizing(tmp_path, synthetic_alias_data, monkeypatch, fixed_blocks):
    from dataclasses import replace

    from aisim.runner import _materialize_engine_execution_spec
    from tests.unit.data.test_op_publish import _build

    raw, hardware, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    engine.update(backend_version="0.5.23")
    engine.pop("kv_transfer", None)
    prefill = engine["workers"]["prefill"]
    prefill["parallelism"].pop("preset", None)
    prefill["timing"] = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    if not fixed_blocks:
        prefill["kv_cache"]["capacity"] = {"memory_fraction": 0.88}
    engine["workers"]["decode"]["timing"]["systems_paths"] = [str(timing)]
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({"engine": engine, "traffic": raw["traffic"]}))
    if not fixed_blocks:
        args = dict(spec.backend_deployment.prefill_engine_args)
        args.pop("num_gpu_blocks", None)
        args.update(
            aic_backend="sglang",
            aic_model_path=engine["model"],
            aic_system=_SYSTEM,
            systems_path=str(hardware),
            mem_fraction_static=0.88,
        )
        spec = replace(spec, backend_deployment=replace(spec.backend_deployment, prefill_engine_args=args))
    # This ambient source has deliberately different measurements. A compiled
    # literal ReplaySpec keeps the explicit timing root in either capacity mode.
    import pyarrow as pa
    import pyarrow.parquet as pq

    alternate = shutil.copytree(timing, tmp_path / "alternate")
    for path in (timing / "data").rglob("gemm_perf.parquet"):
        table = pq.read_table(path).to_pydict()
        table["latency"] = [10.0 * value for value in table["latency"]]
        # Publish a separate source while retaining the original compiled files.
        pq.write_table(pa.table(table), alternate / path.relative_to(timing))
    (alternate / "perf_data_reuse_manifest.yaml").write_text("groups: []\n")
    (alternate / "query_versions.yaml").write_text(
        "schema_version: 1\ndefaults: {sglang: {current: 0.5.23, previous: 0.5.21}}\noverrides: {}\n"
    )
    published = tmp_path / "alternate-published"
    _build(alternate, published)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        control = runner.run(spec)
        monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
        replayed = runner.run(spec)
        execution = _materialize_engine_execution_spec(spec, trace_block_size=1, record_per_request=False)
    finally:
        runner.close()
    selected = execution["spec"]["engine"]["decode"]["rank"]["timing_model"]["config"]["estimator"]["systems_paths"]
    assert selected == [str(timing)]
    assert replayed.metrics["completed_requests"] == control.metrics["completed_requests"] == 8
    assert replayed.metrics["mean_tpot_ms"] == control.metrics["mean_tpot_ms"]


@pytest.mark.parametrize("timing", ["fixed", "polynomial"])
@pytest.mark.parametrize("explicit", [False, True])
def test_saved_snapshot_companion_default_is_hardware_only(
    tmp_path, synthetic_alias_data, monkeypatch, timing, explicit
):
    from aisim.sweeper import build_backend_deployment
    from aisim.sweeper.search import Sweeper

    config = _external_companion_config(tmp_path, [synthetic_alias_data], "0.32.0")
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(config)
    [candidate] = result.selected_candidates
    sample = json.loads(json.dumps(candidate.config))
    sample.pop("forward_pass_estimators")
    if timing == "polynomial":
        sample["decode_timing_model"] = {"type": timing}
    if explicit:
        sample["decode_num_gpu_blocks"] = 123
    sample["decode_systems_paths"] = ["default"]
    _switch_to_empty_cache(tmp_path, monkeypatch)
    deployment = build_backend_deployment(sample, backend_version="0.32.0")
    expected = 123 if explicit else candidate.config["decode_kv_capacity_tokens"] // _BLOCK
    assert deployment.decode_engine_args["num_gpu_blocks"] == expected
    if not explicit:
        # The explicit default must not replace a higher-priority custom root.
        root = tmp_path / "larger"
        root.mkdir()
        source = yaml.safe_load((synthetic_alias_data / f"{_SYSTEM}.yaml").read_text())
        source["gpu"]["mem_capacity"] += 1024**3
        (root / f"{_SYSTEM}.yaml").write_text(yaml.safe_dump(source))
        sample["decode_systems_paths"] = [str(root), "default"]
        custom = build_backend_deployment(sample, backend_version="0.32.0")
        assert custom.decode_engine_args["num_gpu_blocks"] > expected


def test_live_afd_timing_replaces_packed_external_snapshot(tmp_path, synthetic_alias_data):
    from aisim.sweeper.search_space import enumerate_branches
    from aisim.sweeper.state_snapshot import packed_systems_root
    from aisim_core.sdk.rust_engine_step import _snapshot_config

    raw, _, timing = _synthetic_afd_request(tmp_path, synthetic_alias_data, snapshot_version="0.5.23")
    engine = raw["engine"]
    model = _calibrate(
        _native(
            "prefill",
            model=engine["model"],
            backend="sglang",
            backend_version="0.5.23",
            systems_paths=[str(timing)],
            kv_block_size=1,
        ),
        "prefill",
    )
    path = _moved(model, tmp_path, "packed-prefill", include_perf_db=True)
    for name in ("n_a_nodes", "n_f_nodes"):
        engine["workers"]["decode"]["afd"].pop(name)
    engine["systems_paths"] = [str(timing)]
    config = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    space = config.search_space
    fields = space.model_dump()
    fields["role_estimator_controls"].pop("prefill")
    external = _snapshot_config(path)
    fields["prefill_timing_model"] = {"type": "external", "provider": "aic", "config": external}
    config.search_space = space = type(space).model_validate(fields)
    packed = packed_systems_root(external["estimator_config"])
    assert packed is not None
    assert space.hardware_paths_for("prefill") == [packed]
    space.prefill_timing_model = None
    assert enumerate_branches(config)
    assert space.hardware_paths_for("prefill") == [str(timing)]


@pytest.mark.parametrize("version", ["0.26.0", "0.32.0"])
def test_frozen_scalar_capacity_checks_concrete_deployment(tmp_path, synthetic_gemma_alias_data, version):
    from aisim.capacity import materialize_aic_num_gpu_blocks

    raw, hardware, _ = _ordinary_companion_request(tmp_path, "fixed")
    timing = _external_op_config(
        [str(hardware)], model=raw["engine"]["model"], worker_type="decode", **_frozen_role_controls(tmp_path, "decode")
    )
    path = tmp_path / "decode.json"
    artifact = json.loads(path.read_text())
    artifact["metadata"]["identity"] = RustForwardPassPerfModel.learned_identity(timing)
    path.write_text(json.dumps(artifact))
    payload = dict(
        worker_type="decode",
        aic_backend="vllm",
        aic_model_path=raw["engine"]["model"],
        aic_system=_SYSTEM,
        aic_backend_version=version,
        timing_model={"type": "external", "provider": "aic", "config": timing},
        gpu_memory_utilization=0.03002,
        max_num_batched_tokens=8192,
        max_num_seqs=256,
        block_size=16,
    )
    if version == "0.32.0":
        with pytest.raises(ValueError, match="conflicts with deployment"):
            materialize_aic_num_gpu_blocks(payload)
    else:
        sized = materialize_aic_num_gpu_blocks(payload)
        assert sized["num_gpu_blocks"] == 269
        assert sized["timing_model"]["config"]["backend_version"] == "current"
