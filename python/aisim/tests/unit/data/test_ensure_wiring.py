# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dataset source selection reaches the native predictor, including saved init settings."""

import json
import os
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from aisim.main import main
from aisim_core.data import default_systems
from aisim_core.data import ensure as ensure_mod
from aisim_core.sdk import perf_database
from aisim_core.sdk import rust_engine_step as res
from tests.unit.data.test_ensure_op_latency import native_dataset  # noqa: F401
from tests.unit.data.test_fetch import REPO, SHA, SHA2, FakeTransport
from tests.unit.data.test_loaders import _tree

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def isolated_dataset_environment(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith("AISIM_DATA"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    monkeypatch.setattr(perf_database, "_SYSTEMS_PATHS", None)  # no override held; restored afterwards


@pytest.fixture(autouse=True)
def default_root(monkeypatch, tmp_path):
    """A stand-in for the composed default systems root, so no test fetches or composes the pinned dataset."""
    root = tmp_path / "default-systems"
    root.mkdir()
    monkeypatch.setattr(default_systems, "_resolved", {})
    monkeypatch.setattr(default_systems, "_compose", lambda *args, **kwargs: root)
    return str(root)


def test_no_pin_does_not_touch_config(monkeypatch):
    monkeypatch.delenv("AISIM_DATASET", raising=False)
    monkeypatch.delenv("AISIM_DATA_LOCAL", raising=False)
    assert res._ensure_dataset({"system": "h200"}, None) is None


def test_packed_snapshot_literal_preflight_uses_its_hardware_before_explicit_default(
    native_dataset,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    from aisim.compiler import prediction_to_replay_spec
    from tests.unit.test_recommend_state_snapshot import _alias_prediction, _planner_request

    _, systems, config = native_dataset
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "batch_size": 1,
                    "isl": 4,
                    "step": 1,
                    "num_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 4,
                    "kv_cache_dtype": "bfloat16",
                    "latency": 3.0,
                }
            ]
        ),
        systems / "data/h200_sxm/attention/vllm/1.0/generation_attention_perf.parquet",
    )
    raw = _planner_request(None)
    raw["engine"].update(
        model=config.model,
        backend="vllm",
        backend_version="1.0",
        systems_paths=["default"],
        context_length=128,
    )
    raw["traffic"]["source"].update(input_tokens=4, output_tokens=4)
    for role, worker in raw["engine"]["workers"].items():
        model = res.RustForwardPassPerfModel.best_available(replace(config, worker_type=role))
        snapshot = tmp_path / f"{role}-packed"
        try:
            model.save_state_snapshot(snapshot, include_perf_db=True)
        finally:
            model.close()
        worker.update(
            parallelism={"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1},
            timing={"estimator_config": {"state_snapshot": {"path": str(snapshot)}}},
            kv_cache={"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}},
        )
    shutil.rmtree(systems)
    monkeypatch.setenv("AISIM_DATASET", "test/uncached@" + SHA)
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)

    def no_default(*args, **kwargs):
        pytest.fail("literal packed snapshot preflight must not compose the default operation fleet")

    monkeypatch.setattr(default_systems, "_compose", no_default)
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    assert spec.backend_deployment.backend_version == "1.0"
    for role in ("prefill", "decode"):
        args = getattr(spec.backend_deployment, f"{role}_engine_args")
        assert args["timing_model"]["config"]["systems_paths"] == ["default"]


@pytest.mark.parametrize("command", ["predict", "recommend"])
@pytest.mark.parametrize("explicit_roots", [False, True])
def test_saved_source_snapshot_preflight_needs_only_hardware_and_policy(
    native_dataset,  # noqa: F811
    tmp_path,
    monkeypatch,
    command,
    explicit_roots,
):
    from tests.unit.test_recommend_state_snapshot import (
        _alias_prediction,
        _compile_alias_request,
        _planner_run,
        _policy_root,
        _replay,
        _request,
        _synthetic_alias_snapshot,
    )

    published, _, config = native_dataset
    raw = _request(None, mode="disaggregated")
    raw["engine"].update(model=config.model, backend="vllm", backend_version="current", context_length=128)
    raw["traffic"]["source"].update(input_tokens=4, output_tokens=4)
    for role, worker in raw["engine"]["workers"].items():
        snapshot = _synthetic_alias_snapshot(tmp_path, config.model, role, "1.0", backend="vllm")
        worker["timing"] = {"estimator_config": {"state_snapshot": {"path": str(snapshot)}}}
        worker["parallelism"] = {"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1}
        worker["kv_cache"] = {"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}}
        if explicit_roots:
            policy = _policy_root(tmp_path / f"{role}-policy", current="1.0")
            worker["timing"]["systems_paths"] = [str(policy)]
    transport = FakeTransport(_tree(published))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    pin = ensure_mod.pin_from_environment()
    assert pin.saved_source
    if not explicit_roots:
        # Cache only the saved source's policy/catalog. Operation tables and
        # the composed default fleet remain cold, including during replay.
        ensure_mod.ensure_data(
            {
                "model": config.model,
                "system": "h200_sxm",
                "backend": "vllm",
                "backend_version": "current",
                "estimation_mode": "fpm_learned",
            },
            pin,
            transport=transport,
            op_latency_only=True,
        )
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    policy_tables = {"query_versions.parquet", "perf_data_reuse_manifest.parquet"}
    assert all(path.name in policy_tables for path in Path(os.environ["AISIM_DATA_CACHE"]).rglob("*.parquet"))

    def no_default(*args, **kwargs):
        pytest.fail("snapshot preflight must not compose the default operation fleet")

    monkeypatch.setattr(default_systems, "_compose", no_default)
    deployment = _compile_alias_request(raw, command)
    assert deployment.backend_version == "1.0"
    if command == "predict":
        assert _replay(_alias_prediction(raw).model_dump(mode="json")).metrics["completed_requests"] == 8
    else:
        result = _planner_run(raw)
        assert result.counts.feasible == 1, [record.reason for record in result.candidates]
        assert result.selected_candidates[0].metrics["completed_requests"] == 8
    assert all(not path.endswith(".parquet") or Path(path).name in policy_tables for path in transport.opened)
    if explicit_roots:
        assert transport.opened == []


def test_pin_from_environment_reaches_ensure(monkeypatch, tmp_path):
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(tmp_path))
    with pytest.raises(ensure_mod.MissingDataError):  # empty local root: precise error, no fallback
        res._ensure_dataset({"system": "h200", "backend": "vllm", "backend_version": "0.1", "model": "m"}, None)


def test_reentrancy_guard_skips(monkeypatch, tmp_path):
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(tmp_path))
    with ensure_mod._guard():
        assert res._ensure_dataset({}, None) is None


@pytest.mark.parametrize("mode", ["fpm_interpolation", "fpm_regression", "fpm_learned"])
def test_a_saved_source_leaves_fpm_estimators_and_their_systems_paths_alone(monkeypatch, tmp_path, mode):
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    seen = []
    monkeypatch.setattr(ensure_mod, "ensure_data", lambda payload, pin: seen.append(payload) or "ensured")
    config = {"estimation_mode": mode, "system": "h200_sxm", "systems_paths": [str(tmp_path / "fpm-tables")]}
    # The saved op-latency source would replace systems_paths, which carries these modes' FPM tables.
    assert res._ensure_dataset(config, None) is None and seen == []
    # An operation-table run that names no roots still uses the saved source ...
    unnamed = {k: v for k, v in config.items() if k != "systems_paths"}
    assert res._ensure_dataset({**unnamed, "estimation_mode": "op_level"}, None) == "ensured"
    # ... and a source the environment or the caller names applies to every mode.
    monkeypatch.setenv("AISIM_DATASET", f"{REPO}@{SHA}")
    assert res._ensure_dataset(config, None) == "ensured"
    monkeypatch.delenv("AISIM_DATASET")
    assert res._ensure_dataset(config, ensure_mod.DataPin(repo=REPO, revision=SHA)) == "ensured"


@pytest.mark.parametrize("mode", ["auto", "op_level"])
def test_a_saved_source_never_replaces_the_roots_the_caller_named(monkeypatch, tmp_path, mode):
    # ``auto`` falls back to the FPM estimators, which read their tables from the named roots.
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    seen = []
    monkeypatch.setattr(ensure_mod, "ensure_data", lambda payload, pin: seen.append(payload) or "ensured")
    named = {"estimation_mode": mode, "system": "h200_sxm", "systems_paths": [str(tmp_path / "tables")]}
    assert res._ensure_dataset(named, None) is None and seen == []
    config = res.ForwardPassPerfModelConfig(
        model="m",
        system="h200_sxm",
        backend="vllm",
        worker_type="prefill",
        estimation_mode=mode,
        systems_paths=(str(tmp_path),),
    )
    assert res._ensure_dataset(config, None) is None  # the object form names roots the same way
    unnamed = {"estimation_mode": mode, "system": "h200_sxm"}
    assert res._ensure_dataset(unnamed, None) == "ensured"  # no roots named: the op-latency source applies
    monkeypatch.setenv("AISIM_DATASET", f"{REPO}@{SHA}")
    assert res._ensure_dataset(named, None) == "ensured"  # a source the environment names overrides them


@pytest.mark.parametrize("mode", ["auto", "op_level"])
def test_a_saved_source_never_replaces_the_literal_default_roots(monkeypatch, mode):
    # The literal token explicitly asks for the bundled tables, so the saved source must not replace them.
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    seen = []
    monkeypatch.setattr(ensure_mod, "ensure_data", lambda payload, pin: seen.append(payload) or "ensured")
    for spelling in ("default", "Default"):
        explicit = {"estimation_mode": mode, "system": "h200_sxm", "systems_paths": [spelling]}
        assert res._ensure_dataset(explicit, None) is None and seen == []
    assert res._ensure_dataset({"estimation_mode": mode, "system": "h200_sxm"}, None) == "ensured"


def _sweeper_request(model, systems_paths=None, mode="op_level"):
    """Build a request through the recommendation consumer."""
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolver

    space = {
        "model_name": str(model),
        "hardware_sku": "h200_sxm",
        "backend": ["vllm"],
        "backend_version": "1.0",
        "estimation_mode": mode,
        "estimator_config": {"correction": {"enabled": False}},
    }
    if systems_paths is not None:
        space["systems_paths"] = systems_paths
    sample = {
        "backend": "vllm",
        "hardware_sku": "h200_sxm",
        "prefill_moe_tp": 1,
        "prefill_moe_ep": 1,
        "prefill_tp": 1,
        "prefill_pp": 1,
        "prefill_attention_dp": 1,
        "prefill_block_size": None,
    }
    resolver = ForwardPassEstimatorResolver(SearchSpace.model_validate(space))
    return resolver, resolver._request(sample, "prefill")


@pytest.fixture
def replay_dataset(native_dataset, tmp_path):  # noqa: F811
    """Add decode coverage to the prefill fixture so full replay passes its readiness check."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from tests.unit.data.test_op_publish import _build

    _, systems, config = native_dataset
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "batch_size": 1,
                    "isl": 4,
                    "step": 1,
                    "num_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 4,
                    "kv_cache_dtype": "bfloat16",
                    "latency": 3.0,
                }
            ]
        ),
        systems / "data/h200_sxm/attention/vllm/1.0/generation_attention_perf.parquet",
    )
    published = tmp_path / "replay-published"
    _build(systems, published)
    return published, systems, config


@pytest.mark.parametrize("mode", ["op_level", "auto"])
@pytest.mark.parametrize("configure_defaults", [False, True])
def test_the_recommendation_consumer_gets_the_saved_source_unless_the_user_names_roots(
    native_dataset,  # noqa: F811
    monkeypatch,
    tmp_path,
    mode,
    configure_defaults,
):
    published, systems, config = native_dataset
    transport = FakeTransport(_tree(published))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    model = config.model
    if configure_defaults:
        res._configure_default_data_roots()

    # No roots given: dataset selection must run before the default roots are expanded.
    resolver, request = _sweeper_request(model, mode=mode)
    assert not request.systems_paths
    shutil.rmtree(systems / "data")
    built = res.RustForwardPassPerfModel.best_available(request)
    assert built.dataset_revisions == {"op-latency": SHA}
    selected = Path(built.diagnostics()["provenance"]["selected_systems_root"])
    assert selected.is_relative_to(Path(os.environ["AISIM_DATA_CACHE"]) / "materialized")
    assert built.predict_prefill_latency(1, 4) >= 7.0  # the published 7 ms attention measurement is consumed

    # Roots the user gave win over the saved source.
    own = tmp_path / "own-roots"
    own.mkdir()
    _, request = _sweeper_request(model, systems_paths=[str(own)], mode=mode)
    assert res._ensure_dataset(request, None) is None


@pytest.mark.parametrize("consumer", ["prediction", "pd-prediction", "recommendation"])
@pytest.mark.parametrize("source", ["local", "on-demand", "hardware"])
@pytest.mark.parametrize("offline", [False, True])
def test_consumers_select_data_before_composing_default_roots(
    replay_dataset,
    monkeypatch,
    consumer,
    source,
    offline,
):
    """A cold default cache must not block a prediction backed by the selected data."""
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search import Sweeper

    published, systems, config = replay_dataset
    transport = FakeTransport(_tree(published))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    monkeypatch.setattr("aisim.data_cli.HfTransport", lambda: transport)
    if source == "local":
        monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    else:
        flags = ["--on-demand"] if source == "on-demand" else ["--hardware", "h200_sxm", "--no-models"]
        assert main(["init", *flags, "--repo", REPO, "--revision", SHA]) == 0
        if offline and source == "on-demand":
            assert main(["data", "fetch", "--category", "op-latency", "--hardware", "h200_sxm"]) == 0
    monkeypatch.setenv("AISIM_DATA_OFFLINE", str(int(offline)))
    opened_before = len(transport.opened)

    def no_default(*args, **kwargs):
        pytest.fail("selected data must be resolved before composing the release default dataset")

    monkeypatch.setattr(default_systems, "_compose", no_default)
    shutil.rmtree(systems / "data")  # the consumer must read the published data
    if consumer == "recommendation":
        resolver, request = _sweeper_request(config.model)
        selected = resolver._resolve(request, "prefill")
        built = res.RustForwardPassPerfModel.best_available(selected.config)
        try:
            assert built.predict_prefill_latency(1, 4) >= 7.0  # the synthetic fixture's 7 ms attention cost alone
        finally:
            built.close()
        sweep = SmartSearchConfig(
            search_space={
                "model_name": config.model,
                "hardware_sku": "h200_sxm",
                "backend": ["vllm"],
                "backend_version": "1.0",
                "deployment_mode": ["agg"],
                "gpu_budget": 1,
                "context_length": 128,
                "parallel_configs": [{"tp": 1, "replicas": 1}],
                "agg_max_num_batched_tokens": [4],
                "agg_max_num_seqs": [1],
                "agg_num_gpu_blocks": 16,
                "agg_block_size": 64,
            },
            workload={"isl": 4, "osl": 1, "request_count": 1, "concurrency": 1},
            sweep={"max_rounds": 1, "candidates_per_round": 1, "parallel_evals": 1},
        )
        result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(sweep, top_n=None)
        assert result.model_dump(mode="json")["counts"]["feasible"] == 1
    else:
        roles = ("aggregated",) if consumer == "prediction" else ("prefill", "decode")
        prediction = CorePredictionConfig.model_validate(
            {
                "engine": {
                    "model": config.model,
                    "hardware": "h200_sxm",
                    "backend": "vllm",
                    "backend_version": "1.0",
                    "context_length": 128,
                    "enable_shared_layer": False,
                    "mode": "aggregated" if consumer == "prediction" else "disaggregated",
                    "workers": {
                        role: {
                            "kv_cache": {"capacity": {"type": "fixed", "blocks": 16}},
                            "scheduler": {"max_batched_tokens": 4},
                        }
                        for role in roles
                    },
                },
                "traffic": {
                    "source": {"type": "synthetic", "input_tokens": 4, "output_tokens": 1},
                    "load": {"type": "concurrency", "concurrency": 1},
                    "stop": {"requests": 1},
                },
            }
        )
        replay = prediction_to_replay_spec(prediction)
        runner = EngineReplayRunnerFactory().create(0)
        try:
            assert runner.run(replay).metrics["completed_requests"] == 1
        finally:
            runner.close()
    if offline or source == "local":
        assert len(transport.opened) == opened_before


@pytest.mark.parametrize("mode", ["op_level", "auto"])
def test_the_recommendation_consumer_keeps_an_explicit_default_root_distinct_from_unset_roots(
    native_dataset,  # noqa: F811
    monkeypatch,
    mode,
):
    """Both expand to the default root, but only the literal ``default`` outranks the saved source."""
    published, _, config = native_dataset
    transport = FakeTransport(_tree(published))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    seen = []
    monkeypatch.setattr(ensure_mod, "ensure_data", lambda payload, pin: seen.append(payload) or "ensured")
    _, explicit = _sweeper_request(config.model, systems_paths=["default"], mode=mode)
    assert res._ensure_dataset(explicit, None) is None and seen == []
    assert "default" in explicit.systems_paths
    _, unset = _sweeper_request(config.model, mode=mode)
    assert res._ensure_dataset(unset, None) == "ensured"


def test_an_explicit_default_root_survives_native_serialization_with_an_environment_root(
    monkeypatch, tmp_path, default_root
):
    environment = tmp_path / "environment"
    environment.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(environment))

    def serialized(**roots):
        config = res.ForwardPassPerfModelConfig(
            model="m", system="h200_sxm", backend="vllm", worker_type="prefill", estimation_mode="op_level", **roots
        )
        return json.loads(res._forward_pass_config_json(config))["systems_paths"]

    # An explicit default is the default data even though the environment names other roots; unset roots follow it.
    assert serialized(systems_paths=("default",)) == [default_root]
    assert serialized() == [str(environment)]
    # The raw mapping form resolves once as well.
    mapping = {"estimation_mode": "op_level", "systems_paths": ["default"]}
    assert json.loads(res._forward_pass_config_json(mapping))["systems_paths"] == [default_root]


def test_request_roots_keep_the_configured_order_when_an_environment_root_is_set(monkeypatch, tmp_path, default_root):
    from aisim.sweeper.forward_pass_estimator import request_systems_paths

    custom, environment = tmp_path / "custom", tmp_path / "environment"
    custom.mkdir()
    environment.mkdir()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(environment))
    configured = [default_root, "default", str(custom)]
    # The environment root replaces only an unset list; explicit entries stay in order, the token stays a token.
    assert request_systems_paths(configured) == (default_root, "default", str(custom))
    assert request_systems_paths(["default", str(custom)]) == ("default", str(custom))


@pytest.mark.parametrize("how", ["environment", "set_systems_paths", "restore_systems_paths"])
@pytest.mark.parametrize("mode", ["op_level", "auto"])
def test_configured_roots_outrank_the_saved_source_whether_or_not_the_request_names_them(
    native_dataset,  # noqa: F811
    monkeypatch,
    tmp_path,
    how,
    mode,
):
    """``AICONFIGURATOR_SYSTEMS_PATH`` and ``set_systems_paths`` are choices; the Sweeper's default expansion is not."""
    published, systems, config = native_dataset
    transport = FakeTransport(_tree(published))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    own = tmp_path / "configured-roots"
    own.mkdir()
    if how == "environment":
        monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(own))
    elif how == "restore_systems_paths":
        perf_database.restore_systems_paths([str(own)])
    else:
        perf_database.set_systems_paths([str(own)])

    # The request names no roots; the consumer expands them to the configured ones, and those win.
    _, request = _sweeper_request(config.model, mode=mode)
    assert list(request.systems_paths) == [str(own)]
    assert res._ensure_dataset(request, None) is None
    # The same holds when the roots are not named in the request at all.
    unnamed = {"estimation_mode": mode, "system": "h200_sxm", "backend": "vllm"}
    assert res._ensure_dataset(unnamed, None) is None

    # Nothing configured: the default root is a default, and the saved source applies again.
    monkeypatch.delenv("AICONFIGURATOR_SYSTEMS_PATH", raising=False)
    perf_database.set_systems_paths(None)
    _, request = _sweeper_request(config.model, mode=mode)
    assert res._ensure_dataset(request, None) is not None


def test_restored_concrete_sdk_roots_reach_native_estimator_offline(native_dataset, monkeypatch):  # noqa: F811
    from aisim_core.data.config import InitConfig, save_config

    _, systems, config = native_dataset
    save_config(InitConfig(mode="on-demand", repo="unavailable/saved", revision=SHA))
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    perf_database.restore_systems_paths([str(systems)])
    model = res.RustForwardPassPerfModel.best_available(replace(config, systems_paths=()))
    try:
        assert model.dataset_revisions == {}
        assert Path(model.diagnostics()["provenance"]["selected_systems_root"]) == systems
        assert model.predict_prefill_latency(1, 4) >= 7.0  # the fixture's measured attention term
    finally:
        model.close()


@pytest.mark.parametrize("mode", ["op_level", "auto"])
@pytest.mark.parametrize("as_mapping", [False, True])
@pytest.mark.parametrize("roots", ["expanded", "unset"])
def test_explicit_default_expansion_stays_pinned_while_unset_roots_follow_environment(
    native_dataset,  # noqa: F811
    monkeypatch,
    default_root,
    mode,
    as_mapping,
    roots,
):
    published, systems, config = native_dataset
    transport = FakeTransport(_tree(published))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    perf_database.set_systems_paths(None)
    # Both roots contain verified fixture tables, so provenance distinguishes
    # an explicit selection from environment-based default discovery.
    shutil.copytree(systems, default_root, dirs_exist_ok=True)
    entries = {"expanded": tuple(perf_database.get_systems_paths()), "unset": ()}[roots]
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(systems))
    config = replace(config, estimation_mode=mode, systems_paths=entries)
    request = asdict(config) if as_mapping else config

    assert res._ensure_dataset(request, None) is None
    model = res.RustForwardPassPerfModel.best_available(request)
    assert model.dataset_revisions == {}
    expected = Path(default_root) if roots == "expanded" else systems
    assert Path(model.diagnostics()["provenance"]["selected_systems_root"]) == expected
    assert model.predict_prefill_latency(1, 4) >= 7.0  # the fixture's 7 ms attention measurement is consumed
    assert not transport.opened


def test_a_literal_default_stays_the_default_data_when_the_environment_names_a_root(
    tmp_path, monkeypatch, default_root
):
    perf_database.set_systems_paths(None)
    assert perf_database.get_systems_paths() == [default_root]
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path))
    assert res._resolve_forward_pass_systems_paths(("default",)) == [default_root]  # an explicit request for it
    assert res._resolve_forward_pass_systems_paths((default_root,)) == [default_root]  # an explicit resolved root
    assert res._resolve_forward_pass_systems_paths(()) == [str(tmp_path)]


@pytest.mark.parametrize("configure_defaults", [False, True])
def test_an_environment_choice_of_packaged_roots_outranks_the_saved_source(
    native_dataset,  # noqa: F811
    monkeypatch,
    configure_defaults,
):
    published, _, config = native_dataset
    transport = FakeTransport(_tree(published))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    perf_database.set_systems_paths(None)
    if configure_defaults:
        res._configure_default_data_roots()
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", perf_database.get_systems_paths()[0])
    assert res._ensure_dataset(replace(config, systems_paths=("default",)), None) is None
    assert not transport.opened


@pytest.mark.parametrize("override", ["saved", "environment-repo", "environment-local", "explicit-pin"])
def test_init_source_reaches_native_prediction(native_dataset, monkeypatch, override):  # noqa: F811
    published, systems, config = native_dataset
    requested_sources = set()

    class Transport(FakeTransport):
        def open_file(self, repo, sha, path):
            requested_sources.add((repo, sha))
            return super().open_file(repo, sha, path)

    transport = Transport(_tree(published))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    assert not transport.opened  # init records the source without downloading it

    expected_revision, expected_sources = SHA, {(REPO, SHA)}
    pin = None
    if override in {"environment-repo", "explicit-pin"}:
        monkeypatch.setenv("AISIM_DATASET", f"other/dataset@{SHA2}")
        expected_revision, expected_sources = SHA2, {("other/dataset", SHA2)}
    if override in {"environment-local", "explicit-pin"}:
        if override == "environment-local":
            monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
        else:
            pin = ensure_mod.DataPin(local_root=published)
        expected_revision, expected_sources = f"local:{published}", set()

    shutil.rmtree(systems / "data")  # prediction must consume the published tables, not the producer's
    payload = config.to_dict()
    payload.pop("systems_paths")
    model = res.RustForwardPassPerfModel.best_available(payload, dataset=pin)

    assert model.dataset_revisions == {"op-latency": expected_revision}
    assert requested_sources == expected_sources
    selected = Path(model.diagnostics()["provenance"]["selected_systems_root"])
    assert selected.is_relative_to(Path(os.environ["AISIM_DATA_CACHE"]) / "materialized")
    assert (selected / "data/h200_sxm/gemm/vllm/1.0/gemm_perf.parquet").is_file()
    assert model.predict_prefill_latency(1, 4) >= 7.0  # the published 7 ms attention measurement is consumed


@pytest.mark.parametrize(
    "source,named_roots", [("local", False), ("saved", False), ("local", True), ("environment", True)]
)
@pytest.mark.parametrize("pinned_role", ["prefill", "decode"])
@pytest.mark.parametrize("fixed_role", [None, "prefill", "decode", "both", "both-default-size", "resolver"])
@pytest.mark.parametrize("decode_timing", [None, "fpm_interpolation", "fpm_learned"])
def test_mixed_recommendation_sizes_from_selected_dataset_offline(
    native_dataset,  # noqa: F811
    monkeypatch,
    tmp_path,
    source,
    pinned_role,
    named_roots,
    fixed_role,
    decode_timing,
):
    from aisim.config import CoreRecommendationConfig
    from aisim.recommend import recommendation_to_sweeper
    from aisim.sweeper.parallel_enum import DisaggParallelConfig, ParallelShape, ReplicaParallelConfig
    from aisim.sweeper.search_space import enumerate_branches

    published, systems, config = native_dataset
    if source == "local":
        monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    else:
        from aisim_core.data.config import InitConfig, save_config

        save_config(InitConfig(repo=REPO, revision=SHA))
        # Prime only the selected revision, using synthetic published tables.
        request = {**config.to_dict(), "systems_paths": []}
        ensure_mod.ensure_data(
            request,
            ensure_mod.pin_from_environment(),
            transport=FakeTransport(_tree(published)),
        )
        if source == "environment":
            monkeypatch.setenv("AISIM_DATASET", f"{REPO}@{SHA}")
    roots = systems.parent / "named-systems"
    if named_roots:
        from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

        roots.mkdir()
        shutil.copyfile(PACKAGED_SYSTEMS_DIR / "h100_sxm.yaml", roots / "h100_sxm.yaml")
        assert not perf_database.load_system_spec("h200_sxm", systems_paths=[str(roots)])
    shutil.rmtree(systems / "data")
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.delenv("AISIM_OP_LATENCY_LOCAL", raising=False)
    monkeypatch.delenv("AISIM_OP_LATENCY_DATASET", raising=False)

    def unused_default(*args, **kwargs):
        pytest.fail("mixed recommendation must not compose the unrelated release-default dataset")

    monkeypatch.setattr(default_systems, "_compose", unused_default)
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", unused_default)
    # The prefill role selects the dataset of both roles, as it does without a
    # preset: decode timing that needs no operation data must not replace it.
    timing = {"estimation_mode": decode_timing} if decode_timing else None
    if decode_timing == "fpm_learned":
        artifact = tmp_path / "decode.json"
        # Synthetic constant timing: this covers dataset selection, not accuracy.
        artifact.write_text(
            json.dumps(
                {
                    "schema": "aic_fpm_learned_forward_perf",
                    "schema_version": 1,
                    "worker_type": "decode",
                    "target": "ms",
                    "features": ["num_decode_requests"],
                    "stores": {"pure_decode": {"baseline": 2.0, "trees": []}},
                    "metadata": {},
                }
            )
        )
        timing["estimator_config"] = {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}}
    public = CoreRecommendationConfig.model_validate(
        {
            "engine": {
                "mode": "disaggregated",
                "model": config.model,
                "hardware": config.system,
                "backend": config.backend,
                "context_length": 16,
                "systems_paths": [str(roots)] if named_roots else None,
                "workers": {
                    role: {
                        "parallelism": {
                            "preset": [
                                {
                                    "tensor": 1,
                                    "pipeline": 1,
                                    "attention_data": 1,
                                    "moe_tensor": 1,
                                    "moe_expert": 1,
                                    "replicas": 1,
                                }
                            ]
                            if role == pinned_role
                            else "default"
                        },
                        **(
                            {"kv_cache": {"capacity": {"type": "fixed", "blocks": 128}, "block_size": 64}}
                            if fixed_role in {role, "both"}
                            else {"kv_cache": {"capacity": {"type": "fixed", "blocks": 128}}}
                            if fixed_role == "both-default-size"
                            else {}
                        ),
                        **({"timing": timing} if timing and role == "decode" else {}),
                    }
                    for role in ("prefill", "decode")
                },
            },
            "optimization": {"constraints": {"max_candidate_gpus": 2}},
        }
    )
    kwargs = {"fixed_capacity_resolver": lambda backend, role, shape: 8192} if fixed_role == "resolver" else {}
    (branch,) = enumerate_branches(recommendation_to_sweeper(public), **kwargs)
    tp1 = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    assert branch.parallel_configs == (DisaggParallelConfig(prefill=tp1, decode=tp1),)


@pytest.mark.parametrize("mode", ["aggregated", "disaggregated"])
def test_compiled_timing_carries_the_pinned_roots(replay_dataset, monkeypatch, mode):
    """Native replay of a role that skips capacity materialization (an explicit state cache) builds from the
    compiled timing roots, so compilation must select the pinned dataset itself."""
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig

    published, systems, config = replay_dataset
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))

    def no_default(*args, **kwargs):
        pytest.fail("the pinned dataset must be selected before composing the release default dataset")

    monkeypatch.setattr(default_systems, "_compose", no_default)
    shutil.rmtree(systems / "data")  # the compiled roots must name the published data
    roles = ("aggregated",) if mode == "aggregated" else ("prefill", "decode")
    prediction = CorePredictionConfig.model_validate(
        {
            "engine": {
                "model": config.model,
                "hardware": "h200_sxm",
                "backend": "vllm",
                "backend_version": "1.0",
                "context_length": 128,
                "enable_shared_layer": False,
                "mode": mode,
                "workers": {
                    role: {
                        "kv_cache": {"capacity": {"type": "fixed", "blocks": 16}},
                        "scheduler": {"max_batched_tokens": 4},
                    }
                    for role in roles
                },
            },
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 4, "output_tokens": 1},
                "load": {"type": "concurrency", "concurrency": 1},
                "stop": {"requests": 1},
            },
        }
    )

    deployment = prediction_to_replay_spec(prediction).backend_deployment
    fields = ("agg_engine_args",) if mode == "aggregated" else ("prefill_engine_args", "decode_engine_args")
    materialized = Path(os.environ["AISIM_DATA_CACHE"]) / "materialized"
    for field in fields:
        roots = getattr(deployment, field)["timing_model"]["config"]["systems_paths"]
        assert roots and all(Path(root).is_relative_to(materialized) for root in roots), (field, roots)
        assert all((Path(root) / "data/h200_sxm").is_dir() for root in roots)


@pytest.mark.parametrize(
    ("engine_version", "entry_version", "problem"),
    [
        ("current", "current", None),  # a matching alias, which dataset selection then resolves
        ("1.0", "1.0", None),
        ("1.0", "0.9", 'backend_version: entry has "0.9", the engine section gives "1.0"'),
    ],
    ids=["matching alias", "matching literal", "mismatched version"],
)
def test_a_pinned_compilation_checks_the_requested_identity(
    replay_dataset, monkeypatch, engine_version, entry_version, problem
):
    """The ``ais_perf_model`` entry restates the requested identity, so it is compared before dataset selection
    resolves a version alias; the compiled config still carries the selected version and roots."""
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig
    from aisim_core.ais_perf_model import AisPerfModelError

    published, systems, config = replay_dataset
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    prediction = CorePredictionConfig.model_validate(
        {
            "engine": {
                "model": config.model,
                "hardware": "h200_sxm",
                "backend": "vllm",
                "backend_version": engine_version,
                "context_length": 128,
                "enable_shared_layer": False,
                "ais_perf_model": {"estimation_mode": "op_level", "backend_version": entry_version},
                "workers": {
                    "aggregated": {
                        "kv_cache": {"capacity": {"type": "fixed", "blocks": 16}},
                        "scheduler": {"max_batched_tokens": 4},
                    }
                },
            },
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 4, "output_tokens": 1},
                "load": {"type": "concurrency", "concurrency": 1},
                "stop": {"requests": 1},
            },
        }
    )

    if problem is not None:
        with pytest.raises(AisPerfModelError, match=problem):
            prediction_to_replay_spec(prediction)
        return
    timing = prediction_to_replay_spec(prediction).backend_deployment.agg_engine_args["timing_model"]["config"]
    assert timing["backend_version"] == "1.0"
    materialized = Path(os.environ["AISIM_DATA_CACHE"]) / "materialized"
    assert timing["systems_paths"] and all(Path(root).is_relative_to(materialized) for root in timing["systems_paths"])


def test_a_state_cache_role_replays_the_pinned_dataset(replay_dataset, monkeypatch):
    """An explicit state cache skips capacity materialization, so native replay builds from the compiled roots."""
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig
    from aisim.runner import EngineReplayRunnerFactory

    published, systems, config = replay_dataset
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))

    def no_default(*args, **kwargs):
        pytest.fail("the pinned dataset must be selected before composing the release default dataset")

    def no_materialization(*args, **kwargs):
        pytest.fail("a role with an explicit state cache must not reach capacity materialization")

    monkeypatch.setattr(default_systems, "_compose", no_default)
    monkeypatch.setattr("aisim.runner.materialize_aic_num_gpu_blocks", no_materialization)
    shutil.rmtree(systems / "data")  # replay must read the published tables
    prediction = CorePredictionConfig.model_validate(
        {
            "engine": {
                "model": config.model,
                "hardware": "h200_sxm",
                "backend": "vllm",
                "backend_version": "1.0",
                "context_length": 128,
                "enable_shared_layer": False,
                "workers": {
                    "aggregated": {
                        "kv_cache": {
                            "block_size": 64,
                            "bytes_per_token": 16,
                            "capacity": {"type": "fixed", "bytes": 64 * 16 * 16},
                            "state_cache": {"bytes_per_request": 1500},
                        },
                        "scheduler": {"max_batched_tokens": 4},
                    }
                },
            },
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 4, "output_tokens": 1},
                "load": {"type": "concurrency", "concurrency": 1},
                "stop": {"requests": 1},
            },
        }
    )
    replay = prediction_to_replay_spec(prediction)
    roots = replay.backend_deployment.agg_engine_args["timing_model"]["config"]["systems_paths"]
    materialized = Path(os.environ["AISIM_DATA_CACHE"]) / "materialized"
    assert roots and all(Path(root).is_relative_to(materialized) for root in roots)
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(replay).metrics["completed_requests"] == 1
    finally:
        runner.close()


@pytest.mark.parametrize("own_root", [False, True], ids=["default only", "custom root and default"])
def test_an_explicit_default_root_does_not_compose_the_default_before_pinned_selection(
    replay_dataset, monkeypatch, tmp_path, own_root
):
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config.cli import CorePredictionConfig
    from aisim.sweeper.forward_pass_estimator import request_systems_paths

    published, systems, config = replay_dataset
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))

    def no_default(*args, **kwargs):
        pytest.fail("the pinned dataset must be selected before composing the release default dataset")

    monkeypatch.setattr(default_systems, "_resolved", {})
    monkeypatch.setattr(default_systems, "_compose", no_default)
    own = tmp_path / "own-roots"
    own.mkdir()
    roots = [str(own), "default"] if own_root else ["default"]
    # Request normalization keeps the token and the order of the roots.
    assert request_systems_paths(roots) == tuple(roots)
    prediction = CorePredictionConfig.model_validate(
        {
            "engine": {
                "model": config.model,
                "hardware": "h200_sxm",
                "backend": "vllm",
                "backend_version": "1.0",
                "context_length": 128,
                "enable_shared_layer": False,
                "systems_paths": roots,
                "workers": {
                    "aggregated": {
                        "kv_cache": {"capacity": {"type": "fixed", "blocks": 16}},
                        "scheduler": {"max_batched_tokens": 4},
                    }
                },
            },
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 4, "output_tokens": 1},
                "load": {"type": "concurrency", "concurrency": 1},
                "stop": {"requests": 1},
            },
        }
    )
    compiled = prediction_to_replay_spec(prediction).backend_deployment.agg_engine_args["timing_model"]["config"]
    materialized = Path(os.environ["AISIM_DATA_CACHE"]) / "materialized"
    assert compiled["systems_paths"] and all(Path(r).is_relative_to(materialized) for r in compiled["systems_paths"])


@pytest.mark.parametrize("unknown_role", ["prefill", "decode"])
def test_unknown_snapshot_uses_implicit_aic_companions_previous_release(native_dataset, tmp_path, unknown_role):  # noqa: F811
    import yaml

    from aisim.compiler import prediction_to_replay_spec
    from aisim.runner import EngineReplayRunnerFactory
    from tests.unit.test_recommend_state_snapshot import (
        _alias_prediction,
        _planner_request,
        _policy_root,
        _synthetic_alias_snapshot,
    )

    _, systems, config = native_dataset
    (systems / "query_versions.yaml").write_text(
        yaml.safe_dump({"defaults": {"vllm": {"current": "1.0", "previous": "1.0"}}})
    )
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "batch_size": 1,
                    "isl": 4,
                    "step": 1,
                    "num_heads": 2,
                    "num_key_value_heads": 2,
                    "head_dim": 4,
                    "kv_cache_dtype": "bfloat16",
                    "latency": 3.0,
                }
            ]
        ),
        systems / "data/h200_sxm/attention/vllm/1.0/generation_attention_perf.parquet",
    )
    raw = _planner_request(None)
    raw["engine"].update(model=config.model, backend="vllm", backend_version="1.0", systems_paths=[str(systems)])
    for role, worker in raw["engine"]["workers"].items():
        worker.update(
            parallelism={"preset": False, "replicas": 1, "tensor": 1, "attention_data": 1},
            kv_cache={"block_size": 16, "capacity": {"type": "fixed", "blocks": 1024}},
        )
        if role == unknown_role:
            snapshot = _synthetic_alias_snapshot(tmp_path, config.model, role, "unknown", backend="vllm")
            policy = _policy_root(tmp_path / "unknown-policy", current="9.0")
            worker["timing"] = {
                "systems_paths": [str(policy)],
                "estimator_config": {"state_snapshot": {"path": str(snapshot)}},
            }
    spec = prediction_to_replay_spec(_alias_prediction(raw))
    deployment = spec.backend_deployment
    known = "decode" if unknown_role == "prefill" else "prefill"
    args = dict(getattr(deployment, f"{known}_engine_args"))
    args.pop("timing_model")
    args.update(aic_model_path=config.model, aic_system="h200_sxm", aic_backend="vllm", systems_path=str(systems))
    spec = replace(
        spec, backend_deployment=replace(deployment, backend_version="previous", **{f"{known}_engine_args": args})
    )
    runner = EngineReplayRunnerFactory().create(0)
    try:
        assert runner.run(spec).metrics["completed_requests"] == 8
    finally:
        runner.close()


def test_predict_keeps_download_allowance_across_compile_and_replay(tmp_path, monkeypatch):
    from aisim import predict
    from aisim.config import CorePredictionConfig
    from aisim.runner import EngineReplayRunnerFactory
    from aisim_core.data.ensure import DataPin, EnsuredData, _fetch_pinned, _pin_download_budget
    from aisim_core.data.fetch import Selection
    from tests.unit.data.test_fetch import build_repo

    files = build_repo(tmp_path)
    cap = sum(map(len, files.values())) - 1
    pin = DataPin(repo=REPO, revision=SHA, cache_dir=tmp_path / "download-cache", max_bytes=cap)
    transport = FakeTransport(files)

    def prepare(model):
        out = EnsuredData(config={})
        with _pin_download_budget(out, pin):
            _fetch_pinned(Selection(category="fpm", hardware="h200", model=model), pin, transport, out)

    compile_prediction = predict.prediction_to_replay_spec

    def compile_with_data(*args, **kwargs):
        prepare("m1")
        return compile_prediction(*args, **kwargs)

    monkeypatch.setattr(predict, "prediction_to_replay_spec", compile_with_data)
    factory = EngineReplayRunnerFactory()
    create_runner = factory.create

    class Runner:
        def __init__(self, worker_id):
            self.inner = create_runner(worker_id)

        def run(self, spec, **kwargs):
            prepare("m2")
            return self.inner.run(spec, **kwargs)

        def close(self):
            self.inner.close()

    monkeypatch.setattr(EngineReplayRunnerFactory, "create", lambda self, worker_id: Runner(worker_id))
    config = CorePredictionConfig.model_validate(
        {
            "engine": {
                "model": "synthetic/model",
                "hardware": "h200_sxm",
                "context_length": 256,
                "workers": {
                    "aggregated": {
                        "timing": {"type": "fixed", "prefill_ms": 1, "decode_ms": 1},
                        "kv_cache": {"capacity": {"type": "fixed", "blocks": 1024}},
                    }
                },
            },
            "traffic": {
                "source": {"type": "synthetic", "input_tokens": 4, "output_tokens": 2},
                "load": {"type": "concurrency", "concurrency": 1},
                "stop": {"requests": 2},
            },
        }
    )
    with pytest.raises(predict.PredictionExecutionError, match="DataTooLargeError"):
        predict.run_prediction(config, stack="engine", runner_factory=factory)
    # A new request starts its own allowance and reuses verified cached inputs.
    assert predict.run_prediction(config, stack="engine", runner_factory=factory).summary["completed_requests"] == 2


@pytest.mark.parametrize("mode", ["op_level", "auto"])
def test_ambient_sdk_default_still_uses_saved_source(native_dataset, monkeypatch, default_root, mode):  # noqa: F811
    published, systems, config = native_dataset
    transport = FakeTransport(_tree(published))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    perf_database.set_systems_paths("default")
    request = replace(config, estimation_mode=mode, systems_paths=())
    model = res.RustForwardPassPerfModel.best_available(request)
    try:
        assert model.dataset_revisions == {"op-latency": SHA}
        assert Path(model.diagnostics()["provenance"]["selected_systems_root"]) != Path(default_root)
        assert model.predict_prefill_latency(1, 4) >= 7.0
    finally:
        model.close()
    # Request tokens and concrete SDK roots remain caller choices, even when
    # they expand to the directory held by the ambient default above.
    assert res._ensure_dataset(replace(request, systems_paths=("default",)), None) is None
    perf_database.set_systems_paths([default_root])
    assert res._ensure_dataset(request, None) is None


def test_replaced_learned_artifact_reopens_binding_in_new_request(tmp_path, monkeypatch):
    import json
    import os
    from types import SimpleNamespace

    from aisim_core.data.ensure import data_download_budget
    from aisim_core.sdk import RustForwardPassPerfModel
    from aisim_core.sdk.rust_engine_step import _ensure_dataset
    from tests.unit.test_recommend_state_snapshot import _frozen_forest, _rank, _synthetic_alias_model

    artifact = _frozen_forest(tmp_path / "forest.json", "aggregated")
    config = {
        "model": _synthetic_alias_model(tmp_path),
        "system": "h200_sxm",
        "backend": "vllm",
        "worker_type": "aggregated",
        "estimation_mode": "fpm_learned",
        "backend_version": "current",
        "estimator_config": {"fpm_learned": {"artifact_path": str(artifact), "adaptation": "frozen"}},
    }
    document = json.loads(artifact.read_text())
    document["metadata"] = {"identity": RustForwardPassPerfModel.learned_identity(config)}
    artifact.write_text(json.dumps(document))
    original = artifact.stat()
    monkeypatch.setattr(
        "aisim_core.data.ensure.ensure_data",
        lambda *a, **k: SimpleNamespace(config={**config, "backend_version": "0.32.10"}),
    )
    pin = SimpleNamespace(saved_source=False)

    def construct(expected):
        with data_download_budget():
            ensured = _ensure_dataset(config, pin)
            assert ensured.config["backend_version"] == expected
            model = RustForwardPassPerfModel.best_available(ensured.config)
            try:
                # Independent oracle: each frozen forest has one 5 ms leaf.
                assert model.estimate_forward_pass_time_ms([_rank(4, 0, 0)]) == pytest.approx(5.0)
            finally:
                model.close()

    construct("current")
    document["metadata"]["identity"]["backend_version"] = "0.32.10"
    artifact.write_text(json.dumps(document))
    os.utime(artifact, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert artifact.stat().st_size == original.st_size
    construct("0.32.10")


@pytest.mark.parametrize("route", ["fitted", "combined"])
@pytest.mark.parametrize("malformed", [False, True])
def test_dataset_missing_slot_is_backend_local(native_dataset, tmp_path, monkeypatch, route, malformed):  # noqa: F811
    import hashlib

    import pyarrow.parquet as pq

    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search_space import enumerate_branches
    from aisim_core.data.ensure import MissingDataError
    from aisim_core.sdk.perf_database import NoQueryableVersionsError
    from aisim_core.sdk.version_policy import resolve_estimator_policy_alias
    from tests.unit.data.test_ensure_op_latency import _write_op_index
    from tests.unit.data.test_op_publish import _build

    _, systems, config = native_dataset
    # Both backends have data. Only SGLang lacks previous in the valid policy.
    for family in ("gemm", "attention"):
        shutil.copytree(systems / "data/h200_sxm" / family / "vllm", systems / "data/h200_sxm" / family / "sglang")
    (systems / "query_versions.yaml").write_text(
        'schema_version: 1\ndefaults: {vllm: {current: "2.0", previous: "1.0"}, '
        'sglang: {current: "1.0", previous: null}}\noverrides: {}\n'
    )
    published = tmp_path / "two-backend-policy"
    _build(systems, published)
    if malformed:
        path = published / "data/op-latency/query_versions.parquet"
        table = pq.read_table(path)
        text = b'defaults: {vllm: {current: "2.0", previous: "1.0"}, sglang: []}\n'
        metadata = {
            **table.schema.metadata,
            b"aisim.source_yaml": text,
            b"aisim.source_sha256": hashlib.sha256(text).hexdigest().encode(),
        }
        pq.write_table(table.replace_schema_metadata(metadata), path)
        index = json.loads((published / "catalog/op-latency.json").read_bytes())
        artifact = next(a for a in index["support"] if a["path"] == path.relative_to(published).as_posix())
        artifact.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
        _write_op_index(published, index)
    monkeypatch.setenv("AISIM_DATA_LOCAL", str(published))
    monkeypatch.setenv("AISIM_DATA_CATEGORIES", "op-latency,fpm" if route == "combined" else "op-latency")
    monkeypatch.setenv("AISIM_DATA_CACHE", str(tmp_path / "slot-cache"))
    if route == "fitted":
        policy = {
            "model": config.model,
            "system": "h200_sxm",
            "backend": "sglang",
            "backend_version": "previous",
            "estimation_mode": "fpm_learned",
        }
        with pytest.raises(MissingDataError if malformed else NoQueryableVersionsError):
            resolve_estimator_policy_alias(policy, "aggregated")
    space = SmartSearchConfig(
        search_space={
            "model_name": config.model,
            "hardware_sku": "h200_sxm",
            "backend": ["sglang", "vllm"],
            "backend_version": {"vllm": "previous", "sglang": "previous"},
            "deployment_mode": ["agg"],
            "gpu_budget": 1,
            "agg_num_gpu_blocks": 4096,
            "estimation_mode": "fpm_learned" if route == "fitted" else "auto",
        },
        workload={"isl": 4, "osl": 4, "concurrency": 1, "request_count": 2},
        goal={"target": "throughput"},
        sweep={"max_rounds": 1, "max_trials": 1},
    )
    if malformed:
        with pytest.raises(MissingDataError, match="version policy"):
            enumerate_branches(space)
    else:
        [branch] = enumerate_branches(space)
        assert branch.knob_choices["backend"] == ["vllm"]
        assert all(value == frozenset({"vllm"}) for value in branch.supported_backends.values())
