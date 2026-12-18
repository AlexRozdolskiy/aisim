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
def test_a_saved_source_never_replaces_explicit_default_roots(monkeypatch, mode):
    # A token or a previously selected directory explicitly asks for the default tables.
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    seen = []
    monkeypatch.setattr(ensure_mod, "ensure_data", lambda payload, pin: seen.append(payload) or "ensured")
    for spelling in ("default", "Default", default_systems.default_systems_path()):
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


@pytest.mark.parametrize("choice", ["token", "request", "sdk"])
def test_saved_source_precedes_sdk_default_in_sdk_predict_and_sweeper(replay_dataset, monkeypatch, choice):
    import pyarrow.parquet as pq

    from aisim.compiler import prediction_to_replay_spec
    from aisim.config import CorePredictionConfig
    from aisim.runner import EngineReplayRunnerFactory

    published, systems, config = replay_dataset
    monkeypatch.setattr(default_systems, "_resolved", {})
    monkeypatch.setattr(default_systems, "_compose", lambda *args, **kwargs: systems)
    explicit = choice != "token"
    perf_database.set_systems_paths(default_systems.default_systems_path() if choice == "sdk" else "default")
    previous = perf_database.explicit_systems_paths()
    perf_database.set_systems_paths(None)
    perf_database.restore_systems_paths(previous)
    transport = FakeTransport(_tree(published))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    # The saved source still has 7 ms attention. The SDK default and a directory
    # explicitly pinning that default have a separate 70 ms measurement.
    path = systems / "data/h200_sxm/attention/vllm/1.0/context_attention_perf.parquet"
    table = pq.read_table(path).to_pydict()
    table["latency"] = [70.0] * len(table["latency"])
    import pyarrow as pa

    pq.write_table(pa.table(table), path)
    roots = [str(systems)] if choice == "request" else None
    direct = res.RustForwardPassPerfModel.best_available(
        replace(config, backend_version="current", systems_paths=tuple(roots or ()), worker_type="aggregated")
    )
    try:
        expected = direct.predict_prefill_latency(1, 4)
        assert (expected >= 70.0) if explicit else (7.0 <= expected < 70.0)
        request_config = replace(
            config, backend_version="current", systems_paths=tuple(roots or ()), worker_type="aggregated"
        )
        normalized = res.RustForwardPassPerfModel.normalize_config(request_config)
        assert bool(normalized["systems_paths"]) == explicit
        serialized = request_config.to_dict()
        assert bool(serialized["systems_paths"]) == explicit
        serialized_model = res.RustForwardPassPerfModel.best_available(serialized)
        try:
            assert serialized_model.predict_prefill_latency(1, 4) == expected
        finally:
            serialized_model.close()
        round_trip = res.RustForwardPassPerfModel.best_available(normalized)
        try:
            assert round_trip.predict_prefill_latency(1, 4) == expected
        finally:
            round_trip.close()
        resolver, request = _sweeper_request(config.model, systems_paths=roots)
        selected = resolver._resolve(replace(request, backend_version="current"), "prefill")
        model = res.RustForwardPassPerfModel.best_available(selected.config)
        try:
            assert model.predict_prefill_latency(1, 4) == expected
        finally:
            model.close()
        # Reuse one resolver in both orders: omitted roots and a concrete default
        # directory select different measurements even when SDK defaults agree.
        other = replace(request, backend_version="current", systems_paths=() if explicit else (str(systems),))
        alternate = resolver._resolve(other, "prefill")
        model = res.RustForwardPassPerfModel.best_available(alternate.config)
        try:
            alternate_ms = model.predict_prefill_latency(1, 4)
            assert (7.0 <= alternate_ms < 70.0) if choice == "request" else (alternate_ms >= 70.0)
        finally:
            model.close()
        assert resolver._resolve(replace(request, backend_version="current"), "prefill").config == selected.config
        prediction = CorePredictionConfig.model_validate(
            {
                "engine": {
                    "model": config.model,
                    "hardware": "h200_sxm",
                    "backend": "vllm",
                    "backend_version": "current",
                    "context_length": 128,
                    "enable_shared_layer": False,
                    **({"systems_paths": roots} if roots else {}),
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
        replay = prediction_to_replay_spec(prediction)
        runner = EngineReplayRunnerFactory().create(0)
        try:
            report = runner.run(replay)
            assert report.metrics["completed_requests"] == 1
            assert report.metrics["mean_ttft_ms"] == pytest.approx(expected)
        finally:
            runner.close()
    finally:
        direct.close()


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


@pytest.mark.parametrize("how", ["environment", "set_systems_paths"])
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


@pytest.mark.parametrize("mode", ["op_level", "auto"])
@pytest.mark.parametrize("as_mapping", [False, True])
@pytest.mark.parametrize("roots", ["sdk-default", "unset"])
def test_environment_root_reaches_prediction_for_omitted_paths(
    native_dataset,  # noqa: F811
    monkeypatch,
    mode,
    as_mapping,
    roots,
):
    published, systems, config = native_dataset
    transport = FakeTransport(_tree(published))
    monkeypatch.setattr("aisim_core.data.fetch.HfTransport", lambda: transport)
    assert main(["init", "--on-demand", "--repo", REPO, "--revision", SHA]) == 0
    perf_database.set_systems_paths(None)
    if roots == "sdk-default":
        perf_database.set_systems_paths("default")
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(systems))
    config = replace(config, estimation_mode=mode, systems_paths=())
    request = asdict(config) if as_mapping else config

    assert res._ensure_dataset(request, None) is None
    model = res.RustForwardPassPerfModel.best_available(request)
    assert model.dataset_revisions == {}
    assert Path(model.diagnostics()["provenance"]["selected_systems_root"]) == systems
    assert model.predict_prefill_latency(1, 4) >= 7.0  # the fixture's 7 ms attention measurement is consumed
    assert not transport.opened


def test_a_literal_default_stays_the_default_data_when_the_environment_names_a_root(
    tmp_path, monkeypatch, default_root
):
    perf_database.set_systems_paths(None)
    assert perf_database.get_systems_paths() == [default_root]
    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path))
    assert res._resolve_forward_pass_systems_paths(("default",)) == [default_root]  # an explicit request for it
    assert res._resolve_forward_pass_systems_paths((default_root,)) == [default_root]  # a pinned directory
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


_COMPOSE_OFFLINE = default_systems._compose


@pytest.mark.parametrize("version", ["current", "1.0"])
@pytest.mark.parametrize(
    "paths",
    [
        "omitted",
        "token",
        "legacy",
        "legacy_empty",
        "legacy_relative",
        "pinned_token",
        "pinned_legacy",
        "pinned_legacy_empty",
        "pinned_legacy_relative",
    ],
)
def test_external_timing_selects_offline_dataset_before_default(replay_dataset, tmp_path, monkeypatch, paths, version):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.config import SmartSearchConfig
    from aisim.sweeper.search import Sweeper

    published, systems, config = replay_dataset
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    general_pin = paths == "omitted" or paths.startswith("pinned_")
    monkeypatch.setenv("AISIM_DATA_LOCAL" if general_pin else "AISIM_OP_LATENCY_LOCAL", str(published))
    paths = paths.removeprefix("pinned_")

    # The legacy singular field names a directory even when it is called
    # "default". Give it a distinct latency from the published 7 ms fixture.
    local = tmp_path / "default"
    shutil.copytree(systems, local)
    table = local / "data/h200_sxm/attention/vllm/1.0/context_attention_perf.parquet"
    rows = pq.read_table(table).to_pydict()
    rows["latency"] = [70.0] * len(rows["latency"])
    pq.write_table(pa.table(rows), table)
    monkeypatch.chdir(tmp_path)

    def no_default(*args, **kwargs):
        pytest.fail("external timing must use the selected offline dataset")

    if general_pin:
        monkeypatch.setattr(default_systems, "_compose", no_default)
    else:
        monkeypatch.setattr(default_systems, "_compose", _COMPOSE_OFFLINE)
    timing = {
        "model": config.model,
        "system": "h200_sxm",
        "backend": "vllm",
        "estimation_mode": "op_level",
        "worker_type": "aggregated",
        "kv_block_size": 64,
        "estimator_config": {"correction": {"enabled": False}},
    }
    if paths == "token":
        timing["systems_paths"] = ["default"]
    legacy = paths.startswith("legacy")
    if legacy:
        timing["systems_path"] = "./default" if paths == "legacy_relative" else "default"
    if paths == "legacy_empty":
        timing["systems_paths"] = []
    sweep = SmartSearchConfig(
        search_space={
            "model_name": config.model,
            "hardware_sku": "h200_sxm",
            "backend": ["vllm"],
            "backend_version": version,
            "deployment_mode": ["agg"],
            "gpu_budget": 1,
            "context_length": 128,
            "parallel_configs": [{"tp": 1, "replicas": 1}],
            "agg_max_num_batched_tokens": [4],
            "agg_max_num_seqs": [1],
            "agg_num_gpu_blocks": 16,
            "agg_block_size": 64,
            "agg_timing_model": {"type": "external", "provider": "aic", "config": timing},
        },
        workload={"isl": 4, "osl": 1, "request_count": 1, "concurrency": 1},
        sweep={"max_trials": 1, "seed": 42},
    )
    result = Sweeper(runner_factory=EngineReplayRunnerFactory(), show_progress=False).run(sweep)
    assert result.counts.feasible == 1, [candidate.reason for candidate in result.candidates]
    [selected] = result.selected_candidates
    assert selected.metrics["completed_requests"] == 1
    assert selected.config["backend_version"] == "1.0"
    # An explicit AISIM_DATA_LOCAL pin overrides even a named directory.
    # AISIM_OP_LATENCY_LOCAL only supplies the data behind the default token.
    if legacy and not general_pin:
        assert selected.metrics["mean_ttft_ms"] >= 70.0
    else:
        assert 7.0 <= selected.metrics["mean_ttft_ms"] < 70.0
