# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
import uuid
from pathlib import Path

import pytest
from pydantic import ValidationError

from aisim import EngineReplayRunnerFactory
from aisim.config import CorePredictionConfig, CoreRecommendationConfig
from aisim.predict import run_prediction
from aisim.recommend import run_recommendation
from aisim.sweeper.forward_pass_estimator import resolve_systems_paths
from aisim.sweeper.result import CandidateStatus

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]

# The search space of the `config` fixture (systems_paths fixed to /fixed/systems) on 26211b8, before
# session_affinity existed. Default inputs must keep it.
BASE_DEFAULT_SEARCH_SHA256 = "441c448f873b102955bee11298f182693dbd44136a8b7000dfdcd32ceb117bfe"
# The same fixture's requested_config event, and an aggregated AFD worker with prefill_decode_interval: 4 (its
# requested_config and its search space), on 26211b8. An explicit session_affinity: false must keep all three.
BASE_REQUESTED_CONFIG_SHA256 = "7ead154e6e5d10c140c75facc9eb54bde8ecc4236e681d89420fb98a773c9ed7"
BASE_AFD_REQUESTED_CONFIG_SHA256 = "f93ccc34dc29c5b7d37385d27d6d77928e01600d2465565e86e21200dfc8b56d"
BASE_AFD_SEARCH_SHA256 = "5eb322e196e04854c8e50c8a47d52adbdc926a90a3c78f8494314b0383ba9e8c"


@pytest.fixture
def config(monkeypatch, supervised_child_budget):
    monkeypatch.setenv("_AISIM_SUPERVISED_BUDGET", supervised_child_budget)
    return {
        "engine": {
            "model": "Qwen/Qwen3-30B-A3B",
            "hardware": "h200_sxm",
            "systems_paths": list(resolve_systems_paths(None)),
            "backend": {"choices": ["vllm", "sglang"]},
            "context_length": 256,
            "mode": "aggregated",
            "workers": {
                "aggregated": {
                    "scheduler": {
                        "max_sequences": 8,
                        "max_batched_tokens": 64,
                        "prefill_schedule_interval": {"choices": [1, 4]},
                        "prefill_decode_interval": {"choices": [0, 4]},
                    },
                    "timing": {"type": "fixed", "prefill_ms": 3, "decode_ms": 1},
                    "kv_cache": {"block_size": 16, "capacity": {"type": "fixed", "blocks": 512}},
                }
            },
        },
        "traffic": {
            "source": {"type": "synthetic", "input_tokens": 64, "output_tokens": 12},
            "load": {"type": "concurrency", "concurrency": 8},
            "stop": {"requests": 24},
        },
        "optimization": {"target": "throughput", "constraints": {"max_candidate_gpus": 2}},
        "optimizer": {"algorithm": "random", "max_trials": 6, "parallelism": 1, "seed": 42},
    }


@pytest.mark.parametrize("algorithm", ["random", "bayesian"])
def test_interval_candidates_replay_only_on_matching_aggregate_dp(config, algorithm):
    expected = {
        ("vllm", 1, 1, 0),
        ("vllm", 2, 1, 0),
        ("vllm", 2, 4, 0),
        ("sglang", 1, 1, 0),
        ("sglang", 2, 1, 0),
        ("sglang", 2, 1, 4),
    }
    if algorithm == "random":
        config["engine"]["backend"]["choices"].append("trtllm")
        expected.update({("trtllm", 1, 1, 0), ("trtllm", 2, 1, 0)})
    config["optimizer"].update(algorithm=algorithm, max_trials=len(expected))
    config["engine"]["workers"]["aggregated"]["parallelism"] = {
        "preset": False,
        "replicas": 1,
        "tensor": 1,
        "pipeline": 1,
        "moe_tensor": 1,
        "attention_data": {"range": {"min": 1, "max": 2, "scale": "log"}},
        "moe_expert": {"choices": [1, 2]},
    }
    factory = EngineReplayRunnerFactory(determinism="canonical_v1")
    result = run_recommendation(
        CoreRecommendationConfig.model_validate(config), stack="engine", runner_factory=factory, show_progress=False
    )
    timings = {}
    for candidate in result.candidates:
        assert candidate.status == CandidateStatus.FEASIBLE, candidate.reason
        saved = CorePredictionConfig.model_validate(candidate.prediction_config)
        worker = saved.engine.workers.aggregated
        dp = worker.parallelism.attention_data
        intervals = (worker.scheduler.prefill_schedule_interval, worker.scheduler.prefill_decode_interval)
        key = (saved.engine.backend, dp, *intervals)
        assert key not in timings
        direct = run_prediction(saved, stack="engine", runner_factory=factory)
        timings[key] = candidate.metrics["output_throughput_tok_s"]
        assert timings[key] == direct.summary["output_throughput_tok_s"]
    assert set(timings) == expected
    for backend, changed in (("vllm", (4, 0)), ("sglang", (1, 4))):
        assert timings[backend, 2, 1, 0] != timings[backend, 2, *changed]


def test_mtp_depth_and_interval_are_independent_on_dp2(config):
    engine = config["engine"]
    engine.update(backend="vllm", backend_version="0.32.0", database_mode="SOL", estimation_mode="op_level")
    depths = (0, 3, 7)
    intervals = (1, 4)
    engine["speculation"] = {
        "kind": "mtp",
        "depth": {"choices": list(depths)},
        "acceptance_rates": [0.75] * max(depths),
    }
    worker = engine["workers"]["aggregated"]
    worker["parallelism"] = {
        "preset": [{"replicas": 1, "tensor": 1, "pipeline": 1, "attention_data": 2, "moe_tensor": 1, "moe_expert": 2}]
    }
    del worker["scheduler"]["prefill_decode_interval"]
    del worker["timing"]
    factory = EngineReplayRunnerFactory(determinism="canonical_v1")
    result = run_recommendation(
        CoreRecommendationConfig.model_validate(config), stack="engine", runner_factory=factory, show_progress=False
    )
    pairs = []
    for candidate in result.candidates:
        assert candidate.status == CandidateStatus.FEASIBLE, candidate.reason
        saved = CorePredictionConfig.model_validate(candidate.prediction_config)
        depth = saved.engine.speculation.num_speculative_tokens if saved.engine.speculation else 0
        pairs.append((depth, saved.engine.workers.aggregated.scheduler.prefill_schedule_interval))
        direct = run_prediction(saved, stack="engine", runner_factory=factory)
        assert direct.summary["output_throughput_tok_s"] == candidate.metrics["output_throughput_tok_s"]
    assert sorted(pairs) == [(depth, interval) for depth in depths for interval in intervals]


def test_sglang_chunk_size_and_interval_survive_combined_search(config):
    config["engine"].update(backend="sglang", backend_version="0.5.23")
    worker = config["engine"]["workers"]["aggregated"]
    worker["parallelism"] = {
        "preset": [{"replicas": 1, "tensor": 1, "pipeline": 1, "attention_data": 2, "moe_tensor": 1, "moe_expert": 2}]
    }
    del worker["scheduler"]["prefill_schedule_interval"]
    worker["scheduler"].update(chunked_prefill_size={"choices": [32, 64]}, max_batched_tokens=128)
    config["optimizer"]["max_trials"] = 4
    factory = EngineReplayRunnerFactory(determinism="canonical_v1")
    result = run_recommendation(
        CoreRecommendationConfig.model_validate(config), stack="engine", runner_factory=factory, show_progress=False
    )
    pairs = []
    for candidate in result.candidates:
        assert candidate.status == CandidateStatus.FEASIBLE, candidate.reason
        saved = CorePredictionConfig.model_validate(candidate.prediction_config)
        scheduler = saved.engine.workers.aggregated.scheduler
        pairs.append((scheduler.chunked_prefill_size, scheduler.prefill_decode_interval))
        direct = run_prediction(saved, stack="engine", runner_factory=factory)
        assert direct.summary["output_throughput_tok_s"] == candidate.metrics["output_throughput_tok_s"]
    assert sorted(pairs) == [(32, 0), (32, 4), (64, 0), (64, 4)]


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_interval_domain_rejects_disaggregated_worker(config, role):
    engine = config["engine"]
    engine["mode"] = "disaggregated"
    worker = engine["workers"].pop("aggregated")
    engine["workers"] = {"prefill": {}, "decode": {}, role: worker}
    with pytest.raises(ValidationError, match="requires an aggregated"):
        CoreRecommendationConfig.model_validate(config)


def _session_config(config, mode):
    """Multi-turn sessions over 2 workers x 2 attention-DP ranks per pool."""
    preset = [
        {
            "replicas": 2,
            "tensor": 1,
            "pipeline": 1,
            "attention_data": 2,
            "moe_tensor": 1,
            "moe_expert": 2,
        }
    ]
    worker = {
        "scheduler": {
            "max_sequences": 8,
            "max_batched_tokens": 256,
            "session_affinity": True,
        },
        "timing": {"type": "fixed", "prefill_ms": 3, "decode_ms": 1},
        # Without prefix caching, cache-aware placement has no reason to keep a session in place: only the pin does.
        "kv_cache": {"block_size": 16, "prefix_caching": False, "capacity": {"type": "fixed", "blocks": 512}},
        "parallelism": {"preset": preset},
    }
    config["engine"].update(backend="vllm", mode=mode)
    roles = ("aggregated",) if mode == "aggregated" else ("prefill", "decode")
    config["engine"]["workers"] = {role: dict(worker) for role in roles}
    config["engine"]["context_length"] = 1024
    config["traffic"] = {
        "source": {
            "type": "synthetic-session",
            "new_input_tokens_per_turn": 32,
            "output_tokens_per_turn": 4,
            "session": {"turns": 4},
        },
        # 5 concurrent sessions over 4 (worker, rank) places: unpinned rotation cannot return a session by chance.
        "load": {"type": "concurrency", "concurrency": 5},
        "stop": {"sessions": 15},
    }
    config["optimization"]["constraints"]["max_candidate_gpus"] = 8 if mode == "aggregated" else 16
    config["optimizer"].update(max_trials=1, parallelism=1)
    return config


@dataclasses.dataclass(frozen=True)
class _RecordingFactory(EngineReplayRunnerFactory):
    """Engine runners that also write each replay's per-request records to a directory (any worker process)."""

    record_dir: str = dataclasses.field(default="", kw_only=True)

    def create(self, worker_id):
        return _RecordingRunner(super().create(worker_id), self.record_dir)


class _RecordingRunner:
    def __init__(self, inner, record_dir):
        self._inner, self._record_dir = inner, record_dir

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def run(self, spec, *, output_requirements=None):
        from aisim.sweeper.replay import ReplayOutputRequirements

        requirements = dataclasses.replace(output_requirements or ReplayOutputRequirements(), capture_per_request=True)
        report = self._inner.run(spec, output_requirements=requirements)
        records = report.metadata["native_report"]["per_request"]
        (Path(self._record_dir) / f"{uuid.uuid4().hex}.json").write_text(json.dumps(records))
        return report


@pytest.mark.parametrize("mode", ["aggregated", "disaggregated"])
def test_session_affinity_pins_worker_and_rank_across_turns(config, tmp_path, mode):
    result = run_recommendation(
        CoreRecommendationConfig.model_validate(_session_config(config, mode)),
        stack="engine",
        runner_factory=_RecordingFactory(determinism="canonical_v1", record_dir=str(tmp_path)),
        show_progress=False,
    )
    assert [candidate.status for candidate in result.candidates] == [CandidateStatus.FEASIBLE]
    (record_file,) = tmp_path.glob("*.json")
    records = json.loads(record_file.read_text())
    pools = ("agg",) if mode == "aggregated" else ("prefill", "decode")
    placements = {pool: {} for pool in pools}
    for record in records:
        for hop in record["routing_history"]:
            places = placements[hop["pool"]].setdefault(record["session_id"], set())
            places.add((hop["logical_worker_id"], hop["dp_rank"]))
    for pool, sessions in placements.items():
        # Several multi-turn sessions; every session stays on one (worker, rank) of the pool.
        assert len(sessions) >= 4, pool
        assert all(len(places) == 1 for places in sessions.values()), (pool, sessions)
        # The pin is per session: the sessions spread over the pool's workers and ranks.
        assert len(set().union(*sessions.values())) > 1, pool


def test_session_affinity_is_validated_per_topology(config):
    from aisim.recommend import recommendation_to_sweeper

    disagg = _session_config(config, "disaggregated")
    space = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(disagg)).search_space
    assert (space.agg_session_affinity, space.disagg_session_affinity) == (False, True)

    # Both topologies in one search: the pair matches and the aggregated worker keeps its own value.
    both = _session_config(config, "disaggregated")
    both["engine"]["mode"] = {"choices": ["aggregated", "disaggregated"]}
    both["engine"]["workers"]["aggregated"] = {
        **both["engine"]["workers"]["prefill"],
        "scheduler": {"max_sequences": 8, "max_batched_tokens": 256},
    }
    space = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(both)).search_space
    assert (space.agg_session_affinity, space.disagg_session_affinity) == (False, True)

    # The configuration itself rejects a pair that does not match, before any output is touched.
    both["engine"]["workers"]["decode"]["scheduler"] = {
        "max_sequences": 8,
        "max_batched_tokens": 256,
    }
    with pytest.raises(
        ValidationError,
        match="prefill.scheduler.session_affinity and .*decode.scheduler.session_affinity",
    ):
        CoreRecommendationConfig.model_validate(both)


def _afd_decode(raw):
    raw["engine"]["backend"] = "sglang"  # AFD runs on SGLang
    raw["engine"]["workers"]["decode"] = {
        "type": "afd",
        "afd": {"tp_a": 1, "a_batch_size": 8},
    }
    return raw


def test_session_affinity_is_rejected_on_afd(config):
    raw = _afd_decode(_session_config(config, "disaggregated"))
    raw["engine"]["workers"]["decode"]["scheduler"] = {"session_affinity": True}
    with pytest.raises(ValidationError, match="decode.scheduler.session_affinity is not supported for AFD"):
        CoreRecommendationConfig.model_validate(raw)
    # With the pin only on the ordinary prefill pool, the pair does not match.
    raw["engine"]["workers"]["decode"].pop("scheduler")
    with pytest.raises(ValidationError, match="must match"):
        CoreRecommendationConfig.model_validate(raw)


def test_the_search_space_rejects_pinned_afd_pools_but_keeps_an_ordinary_aggregated_pin(config):
    from aisim.recommend import recommendation_to_sweeper
    from aisim.sweeper.config import SearchSpace

    # An unpinned disaggregated pair with an AFD decode pool.
    raw = _afd_decode(_session_config(config, "disaggregated"))
    raw["engine"]["workers"]["prefill"]["scheduler"] = {"max_sequences": 8, "max_batched_tokens": 256}
    space = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw)).search_space
    payload = space.model_dump(mode="json")
    assert set(payload["afd_roles"]) == {"decode"} and not space.disagg_session_affinity

    # An independent ordinary aggregated branch keeps its pin.
    both = SearchSpace.model_validate({**payload, "deployment_mode": ["agg", "disagg"], "agg_session_affinity": True})
    assert (both.agg_session_affinity, both.disagg_session_affinity) == (True, False)

    # The SDK cannot pin the pair through the flag or through the AFD role's own scheduler.
    with pytest.raises(ValidationError, match="not supported for the AFD decode role"):
        SearchSpace.model_validate({**payload, "disagg_session_affinity": True})
    roles = json.loads(json.dumps(payload["afd_roles"]))
    roles["decode"].setdefault("scheduler", {})["session_affinity"] = True
    with pytest.raises(ValidationError, match="not supported for the AFD decode role"):
        SearchSpace.model_validate({**payload, "afd_roles": roles})


@dataclasses.dataclass(frozen=True)
class _UnpinnedFactory(EngineReplayRunnerFactory):
    """A runner that does not place sessions with the pin, like the Dynamo stack."""

    def capabilities(self):
        return dataclasses.replace(super().capabilities(), supports_session_affinity=False)


def test_a_runner_without_session_affinity_rejects_a_pinned_search(config):
    from aisim.recommend import recommendation_to_sweeper
    from aisim.sweeper.search import Sweeper

    pinned = CoreRecommendationConfig.model_validate(_session_config(config, "aggregated"))
    # The SDK entry point: Sweeper.run with the search space alone.
    with pytest.raises(ValueError, match="runner does not support scheduler.session_affinity"):
        Sweeper(runner_factory=_UnpinnedFactory(), show_progress=False).run(recommendation_to_sweeper(pinned))
    with pytest.raises(ValueError, match="runner does not support scheduler.session_affinity"):
        run_recommendation(pinned, stack="dynamo", runner_factory=_UnpinnedFactory(), show_progress=False)


def _recommend_cli(tmp_path, monkeypatch, raw, stack):
    import yaml

    from aisim import supervision

    path = tmp_path / "recommend.yaml"
    path.write_text(yaml.safe_dump(raw))
    output = tmp_path / "output"
    output.mkdir()
    (output / "recommendation.json").write_text("previous valid results")
    (output / "recommendation-1.yaml").write_text("previous prediction")
    monkeypatch.setattr(supervision, "run_process", _execution_guard(supervision.run_process))
    with pytest.raises(SystemExit) as raised:
        supervision.main(
            ["recommend", "--config", str(path), "--stack", stack, "--output-dir", str(output), "--overwrite"]
        )
    assert raised.value.code == 2
    assert (output / "recommendation.json").read_text() == "previous valid results"
    assert (output / "recommendation-1.yaml").read_text() == "previous prediction"


def _execution_guard(run_process):
    def run(command, **kwargs):
        # Only the stack's capability probe may run: the execution would follow output cleanup.
        assert "warmup-support" in command, command
        return run_process(command, **kwargs)

    return run


def test_an_unmatched_pin_fails_before_overwrite_cleanup(config, tmp_path, monkeypatch, capsys):
    raw = _session_config(config, "disaggregated")
    raw["engine"]["workers"]["decode"]["scheduler"] = {"max_sequences": 8, "max_batched_tokens": 256}
    _recommend_cli(tmp_path, monkeypatch, raw, "engine")
    assert "must match" in capsys.readouterr().err


def test_a_stack_without_session_affinity_fails_before_overwrite_cleanup(config, tmp_path, monkeypatch, capsys):
    import os

    from aisim import supervision

    (tmp_path / "unpinned_stack.py").write_text(
        "import dataclasses\n"
        "from aisim.runner import EngineReplayRunnerFactory\n\n"
        "class UnpinnedStack(EngineReplayRunnerFactory):\n"
        "    def capabilities(self):\n"
        "        return dataclasses.replace(super().capabilities(), supports_session_affinity=False)\n"
    )
    metadata = tmp_path / "unpinned_stack-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: unpinned-stack\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text("[aisim.runner_factories]\nunpinned = unpinned_stack:UnpinnedStack\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(tmp_path), os.environ.get("PYTHONPATH")))))
    monkeypatch.setattr(supervision, "_installed_names", lambda _: ["unpinned"])
    _recommend_cli(tmp_path, monkeypatch, _session_config(config, "aggregated"), "unpinned")
    assert "runner does not support scheduler.session_affinity" in capsys.readouterr().err


def test_false_is_omitted_from_saved_artifacts(config):
    """An explicit session_affinity: false saves the requested_config and the search space of 26211b8."""
    import hashlib

    from aisim.recommend import recommendation_to_sweeper
    from aisim.sweeper.result import canonical_json

    def sha256(value):
        return hashlib.sha256(canonical_json(value).encode()).hexdigest()

    config["engine"]["systems_paths"] = ["/fixed/systems"]
    config["engine"]["workers"]["aggregated"]["scheduler"]["session_affinity"] = False
    requested = CoreRecommendationConfig.model_validate(config).model_dump(mode="json")
    assert sha256(requested) == BASE_REQUESTED_CONFIG_SHA256

    config["engine"]["backend"] = "sglang"
    config["engine"]["workers"]["aggregated"] = {
        "type": "afd",
        "afd": {"tp_a": 1, "a_batch_size": 8},
        "scheduler": {"prefill_decode_interval": 4, "session_affinity": False},
    }
    afd = CoreRecommendationConfig.model_validate(config)
    assert sha256(afd.model_dump(mode="json")) == BASE_AFD_REQUESTED_CONFIG_SHA256
    assert sha256(recommendation_to_sweeper(afd).model_dump(mode="json")) == BASE_AFD_SEARCH_SHA256


def test_default_searches_keep_their_fingerprint(config):
    """Without session_affinity the search space serializes exactly as on 26211b8."""
    import hashlib

    from aisim.recommend import recommendation_to_sweeper
    from aisim.sweeper.result import canonical_json

    config["engine"]["systems_paths"] = ["/fixed/systems"]
    payload = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(config)).model_dump(mode="json")
    assert not {
        "agg_session_affinity",
        "disagg_session_affinity",
        "session_affinity",
    } & set(payload)
    assert hashlib.sha256(canonical_json(payload).encode()).hexdigest() == BASE_DEFAULT_SEARCH_SHA256


# The serialization schema of SchedulerRecommendationConfig on 26211b8, which had no session_affinity property.
BASE_SCHEDULER_SCHEMA_SHA256 = "fc2b280e1fef338b83928ad3d38f9c49bb9c5b18d158e9bf99093ef5bc778fcd"


def test_the_exported_scheduler_schema_stays_typed():
    import hashlib

    import jsonschema

    schema = CoreRecommendationConfig.model_json_schema(mode="serialization")
    scheduler = json.loads(json.dumps(schema["$defs"]["SchedulerRecommendationConfig"]))
    assert scheduler["properties"].pop("session_affinity") == {
        "default": False,
        "title": "Session Affinity",
        "type": "boolean",
    }
    assert hashlib.sha256(json.dumps(scheduler, sort_keys=True).encode()).hexdigest() == (BASE_SCHEDULER_SCHEMA_SHA256)
    validator = jsonschema.Draft202012Validator(
        {"$defs": schema["$defs"], "$ref": "#/$defs/SchedulerRecommendationConfig"}
    )
    assert validator.is_valid({"max_sequences": 8, "session_affinity": True})
    assert not validator.is_valid({"max_sequences": "typo"})
    assert not validator.is_valid({"max_sequnces": 8})


def test_an_afd_scheduler_that_only_states_false_is_no_scheduler(config):
    from aisim.recommend import recommendation_to_sweeper

    config["engine"].update(backend="sglang", systems_paths=["/fixed/systems"])

    def saved(scheduler):
        worker = {"type": "afd", "afd": {"tp_a": 1, "a_batch_size": 8}}
        if scheduler is not None:
            worker["scheduler"] = scheduler
        config["engine"]["workers"]["aggregated"] = worker
        parsed = CoreRecommendationConfig.model_validate(config)
        return parsed.model_dump(mode="json"), recommendation_to_sweeper(parsed).model_dump(mode="json")

    from aisim.config.engine import SchedulerRecommendationConfig

    assert saved({"session_affinity": False}) == saved(None)
    # The SDK spelling of the same input, normalized after validation.
    assert saved(SchedulerRecommendationConfig(session_affinity=False)) == saved(None)
    # An authored empty block keeps its 26211b8 form.
    requested, _space = saved({})
    assert requested["engine"]["workers"]["aggregated"]["scheduler"] == {}
    # Numbers are not booleans, alone or next to another field.
    for value in (0, 0.0):
        for scheduler in ({"session_affinity": value}, {"session_affinity": value, "max_sequences": 8}):
            with pytest.raises(ValidationError, match="session_affinity"):
                saved(scheduler)


def test_only_the_selected_topologies_need_runner_support(config):
    from aisim.recommend import recommendation_to_sweeper
    from aisim.sweeper.config import SearchSpace
    from aisim.sweeper.search import Sweeper

    raw = _session_config(config, "aggregated")
    raw["engine"]["workers"]["aggregated"]["scheduler"].pop("session_affinity")
    smart = recommendation_to_sweeper(CoreRecommendationConfig.model_validate(raw))
    payload = smart.search_space.model_dump(mode="json")
    assert payload["deployment_mode"] == ["agg"]
    # The pair flag of a topology that is not searched does not ask the runner for anything.
    smart.search_space = SearchSpace.model_validate({**payload, "disagg_session_affinity": True})
    assert not smart.search_space.session_affinity_active()
    result = Sweeper(runner_factory=_UnpinnedFactory(determinism="canonical_v1"), show_progress=False).run(smart)
    assert [candidate.status for candidate in result.candidates] == [CandidateStatus.FEASIBLE]
    assert SearchSpace.model_validate({**payload, "agg_session_affinity": True}).session_affinity_active()


def _pinned_prediction(config):
    recommend = _session_config(config, "aggregated")
    worker = recommend["engine"]["workers"]["aggregated"]
    worker["parallelism"] = worker["parallelism"]["preset"][0]
    return {
        "engine": dict(recommend["engine"]),
        "traffic": recommend["traffic"],
    }


def test_predict_enforces_the_same_rejections(config):
    raw = _pinned_prediction(config)
    prediction = CorePredictionConfig.model_validate(raw)
    with pytest.raises(ValueError, match="runner does not support scheduler.session_affinity"):
        run_prediction(prediction, stack="dynamo", runner_factory=_UnpinnedFactory())

    raw["engine"]["backend"] = "sglang"
    raw["engine"]["workers"]["aggregated"] = {
        "type": "afd",
        "afd": {"n_a_nodes": 1, "n_f_nodes": 1, "tp_a": 1, "a_batch_size": 8},
        "scheduler": {"session_affinity": True},
    }
    with pytest.raises(ValidationError, match="aggregated.scheduler.session_affinity is not supported for AFD"):
        CorePredictionConfig.model_validate(raw)


def test_a_failed_capability_check_keeps_earlier_outputs(config, tmp_path, monkeypatch, capsys):
    import os

    from aisim import supervision

    # The stack is registered, but its module fails to import: the capability check cannot answer.
    (tmp_path / "broken_stack.py").write_text("raise ImportError('broken plugin')\n")
    metadata = tmp_path / "broken_stack-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: broken-stack\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text("[aisim.runner_factories]\nbroken = broken_stack:Stack\n")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, (str(tmp_path), os.environ.get("PYTHONPATH")))))
    monkeypatch.setattr(supervision, "_installed_names", lambda _: ["broken"])
    _recommend_cli(tmp_path, monkeypatch, _session_config(config, "aggregated"), "broken")
    assert "could not confirm that stack 'broken' supports scheduler.session_affinity" in capsys.readouterr().err


def test_the_runner_rejects_a_pinned_spec_in_direct_python_replay(config):
    from aisim.compiler import prediction_to_replay_spec

    factory = _UnpinnedFactory()
    pinned = CorePredictionConfig.model_validate(_pinned_prediction(config))
    with pytest.raises(ValueError, match=r"runner does not support scheduler.session_affinity \(aggregated\)"):
        factory.capabilities().require_compatible(prediction_to_replay_spec(pinned))

    unpinned = _pinned_prediction(config)
    unpinned["engine"]["workers"]["aggregated"]["scheduler"]["session_affinity"] = False
    factory.capabilities().require_compatible(prediction_to_replay_spec(CorePredictionConfig.model_validate(unpinned)))
