# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core Sweeper orchestration parity through the RunnerFactory/ReplaySpec boundary."""

import json
from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path

import pytest

import aisim.sweeper.search as search_mod
from aisim.sweeper.config import OptimizationGoal, SLATarget, SmartSearchConfig
from aisim.sweeper.kv_load import KVLoadResolution
from aisim.sweeper.parallel_enum import (
    DisaggParallelConfig,
    ParallelShape,
    ReplicaParallelConfig,
)
from aisim.sweeper.replay import (
    BackendDeploymentSpec,
    ReplayReport,
    ReplaySpec,
    RunnerCapabilities,
)
from aisim.sweeper.result import CandidateRecord, CandidateStatus
from aisim.sweeper.sampler import Suggestion
from aisim.sweeper.search import Sweeper
from aisim.sweeper.search_space import BranchSpace

TRACE = str(Path(__file__).parent / "data" / "mooncake_tiny.jsonl")


def _config(gpu_budget=32, **sweep_overrides):
    sweep = {
        "max_rounds": 1,
        "candidates_per_round": 3,
        "parallel_evals": 1,
    }
    sweep.update(sweep_overrides)
    return SmartSearchConfig(
        search_space={
            "model_name": "deepseek-ai/DeepSeek-V3",
            "hardware_sku": "gb200",
            "backend": ["trtllm"],
            "deployment_mode": ["agg"],
            "gpu_budget": gpu_budget,
        },
        workload={"trace_path": TRACE},
        sweep=sweep,
        goal={"target": "throughput"},
    )


def _run_sweep(
    config: SmartSearchConfig,
    *,
    runner_factory,
    sampler_factory,
    show_progress: bool,
    on_round=None,
):
    return (
        Sweeper(
            runner_factory=runner_factory,
            sampler_factory=sampler_factory,
            show_progress=show_progress,
        )
        .run(config, top_n=None, on_round=on_round)
        .selected_candidates
    )


def _selection(seqs: int) -> dict:
    return {
        "deployment_mode": "agg",
        "backend": "trtllm",
        "agg_max_num_batched_tokens": 8192,
        "agg_max_num_seqs": seqs,
    }


class _FakeSampler:
    """Suggest ``count`` backend candidates with increasing max_num_seqs."""

    def __init__(self, branch, study_id, objectives=None):
        self.branch = branch
        self.objectives = objectives
        self.scored: list = []

    def suggest(self, count):
        return [
            Suggestion(
                selection=(selection := _selection(256 * (i + 1))),
                parallel_config=self.branch.parallel_configs[0],
                handle=selection,
            )
            for i in range(count)
        ]

    def observe(self, suggestion, metrics):
        self.scored.append(metrics)

    def observe_infeasible(self, suggestion, reason):
        self.scored.append(("infeasible", reason))


class _FakeRunner:
    """Throughput equals max_num_seqs, making ranking deterministic."""

    def __init__(self):
        self.calls = 0
        self.specs: list[ReplaySpec] = []
        self.closed = False

    def run(self, spec: ReplaySpec) -> ReplayReport:
        self.calls += 1
        self.specs.append(spec)
        args = spec.backend_deployment.agg_engine_args
        assert args is not None
        return ReplayReport(
            metrics={
                "output_throughput_tok_s": float(args["max_num_seqs"]),
                "gpu_hours": 1.0,
            }
        )

    def close(self):
        self.closed = True


class _FakeRunnerFactory:
    def __init__(self, runner=None, *, topologies=(("*", "*"),)):
        self.runner = runner or _FakeRunner()
        self.topologies = topologies
        self.worker_ids: list[int] = []

    def capabilities(self):
        return RunnerCapabilities(supported_backend_topologies=self.topologies)

    def create(self, worker_id):
        self.worker_ids.append(worker_id)
        return self.runner


def _branch(parallel_config):
    return BranchSpace(
        deployment_mode="agg",
        parallel_configs=(parallel_config,),
        supported_backends={parallel_config: frozenset({"trtllm"})},
        knob_choices={"backend": ["trtllm"]},
    )


def _stub(monkeypatch, branch):
    monkeypatch.setattr(
        search_mod,
        "enumerate_branches",
        lambda config, *, max_seq_len=None, runner_capabilities=None: [branch],
    )
    monkeypatch.setattr(search_mod, "resolve_backend_version", lambda hw, be, systems_paths=None: "1.3.0rc10")


def _pc(*, tp=4, replicas=2):
    return ReplicaParallelConfig(ParallelShape(tp=tp, dp=1, moe_tp=1, moe_ep=tp), replicas=replicas)


def test_ranks_feasible_best_first_and_passes_replay_specs(monkeypatch):
    branch = _branch(_pc())  # 8 GPUs
    _stub(monkeypatch, branch)
    factory = _FakeRunnerFactory()

    candidates = _run_sweep(
        _config(),
        runner_factory=factory,
        sampler_factory=_FakeSampler,
        show_progress=False,
    )

    assert [candidate.score for candidate in candidates] == [768.0, 512.0, 256.0]
    assert all(candidate.used_gpus == 8 for candidate in candidates)
    assert all(candidate.config["backend_version"] == "1.3.0rc10" for candidate in candidates)
    assert candidates[0].metrics["gpu_hours"] == 1.0
    assert factory.worker_ids == [0]
    assert all(isinstance(spec, ReplaySpec) for spec in factory.runner.specs)
    assert factory.runner.closed


@pytest.mark.parametrize(
    ("small_report", "reason", "failed"),
    [
        ({"goodput_request_throughput_rps": 4.99}, "load_constraint", False),
        ({"goodput_request_throughput_rps": 0.0}, "load_constraint", False),
        ({"goodput_request_throughput_rps": -1.0}, "runner_contract", True),
        ({"mean_e2e_latency_ms": 101.0}, "sla_constraint", False),
        ({"num_e2e_latency_samples": 0.0}, "sla_constraint", False),
        ({"goodput_request_throughput_rps": None}, "runner_contract", True),
    ],
)
def test_min_gpus_gates_before_optimizer_feedback_and_top_n(monkeypatch, small_report, reason, failed):
    shapes = tuple(_pc(tp=gpus, replicas=1) for gpus in (4, 1, 2))
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=shapes,
        supported_backends={shape: frozenset({"trtllm"}) for shape in shapes},
        knob_choices={"backend": ["trtllm"]},
    )
    _stub(monkeypatch, branch)
    observations = []

    class Sampler(_FakeSampler):
        def __init__(self, branch, study_id, objectives=None, **kwargs):
            super().__init__(branch, study_id, objectives)

        def suggest(self, count):
            return [
                Suggestion(selection=_selection(256 * (i + 1)), parallel_config=shape, handle=None)
                for i, shape in enumerate(shapes[:count])
            ]

        def observe(self, suggestion, metrics):
            observations.append(metrics)

        def observe_infeasible(self, suggestion, reason):
            observations.append(("infeasible", reason))

    class Runner(_FakeRunner):
        def run(self, spec):
            seqs = spec.backend_deployment.agg_engine_args["max_num_seqs"]
            metrics = {
                "completed_requests": 10.0,
                "num_e2e_latency_samples": 10.0,
                "mean_e2e_latency_ms": 50.0,
                "goodput_request_throughput_rps": 5.0,
                "goodput_output_throughput_tok_s": 1000.0 if seqs == 256 else 100.0,
            }
            if seqs == 512:
                metrics.update(small_report)
            return ReplayReport(metrics={key: value for key, value in metrics.items() if value is not None})

    config = SmartSearchConfig(
        search_space=_config().search_space,
        workload={"isl": 1024, "osl": 128, "request_rate": 10, "num_request_ratio": 2},
        sweep={"max_trials": 3, "parallel_evals": 1, "candidates_per_round": 3, "max_eval_seconds": None},
        goal={"target": "min_gpus", "sla": {"e2e_ms": 100}, "min_goodput_rps": 5},
    )
    result = Sweeper(runner_factory=_FakeRunnerFactory(Runner()), sampler_factory=Sampler, show_progress=False).run(
        config,
        top_n=1,
    )
    assert [candidate.used_gpus for candidate in result.selected_candidates] == [2]
    assert [entry["objective"] for entry in observations if isinstance(entry, dict)] == [-4.0, -2.0]
    rejected = [candidate for candidate in result.candidates if candidate.reason_category is not None]
    assert len(rejected) == 1
    assert rejected[0].reason_category.value == reason
    assert rejected[0].used_gpus == 1
    assert result.counts.failed == int(failed)
    assert result.counts.infeasible == int(not failed)
    assert result.counts.feasible == 2
    assert result.selected_candidates[0].metrics["goodput_request_throughput_rps"] == 5


@pytest.mark.parametrize("algorithm", ["bayesian", "random"])
@pytest.mark.parametrize("backend", ["trtllm", "vllm", "sglang"])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_min_gpus_default_sampler_finds_smallest_qualifying_shape(monkeypatch, algorithm, backend, batch_size):
    # Regression: the Bayesian sampler ignored prefer_smallest, so a large budget
    # and a small trial count could skip every 1-GPU shape and report 2 or more.
    shapes = tuple(_pc(tp=1, replicas=replicas) for replicas in (8, 6, 4, 3, 2, 1))
    interval_choices = {}
    if backend in {"vllm", "sglang"}:
        # Interval-eligible DP2 presets precede DP1, which must still be tried
        # within the two-trial budget even when both intervals satisfy the SLA.
        shapes = tuple(
            ReplicaParallelConfig(ParallelShape(tp=1, dp=dp, moe_tp=1, moe_ep=dp), replicas=replicas)
            for dp, replicas in ((2, 4), (2, 2), (2, 1), (1, 1))
        )
        interval = "prefill_schedule_interval" if backend == "vllm" else "prefill_decode_interval"
        interval_choices = {interval: [1, 8]}
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=shapes,
        supported_backends={shape: frozenset({backend}) for shape in shapes},
        knob_choices={
            "backend": [backend],
            "agg_max_num_batched_tokens": [8192],
            "agg_max_num_seqs": [256, 512],
        },
        prefill_interval_choices=interval_choices,
    )
    _stub(monkeypatch, branch)

    class Runner(_FakeRunner):
        def run(self, spec):
            return ReplayReport(
                metrics={
                    "completed_requests": 10.0,
                    "num_e2e_latency_samples": 10.0,
                    "mean_e2e_latency_ms": 50.0,
                    "goodput_request_throughput_rps": 5.0,
                    "goodput_output_throughput_tok_s": 1000.0,
                }
            )

    config = SmartSearchConfig(
        search_space={**_config().search_space.model_dump(), "backend": [backend]},
        workload={"isl": 1024, "osl": 128, "request_rate": 10, "num_request_ratio": 2},
        sweep={
            "max_trials": 2,
            "parallel_evals": 1,
            "candidates_per_round": batch_size,
            "max_eval_seconds": None,
            "algorithm": algorithm,
        },
        goal={"target": "min_gpus", "sla": {"e2e_ms": 100}, "min_goodput_rps": 5},
    )
    result = Sweeper(runner_factory=_FakeRunnerFactory(Runner()), show_progress=False).run(config, top_n=1)

    assert [candidate.used_gpus for candidate in result.selected_candidates] == [1]
    assert result.candidates[0].used_gpus == 1
    # The first qualifying 1-GPU shape prunes every larger shape; the remaining
    # trial revisits knob settings at 1 GPU, unless it was already queued.
    if batch_size == 1:
        assert {candidate.used_gpus for candidate in result.candidates} == {1}
    else:
        assert len(result.candidates) == 2
        assert all(candidate.used_gpus <= 2 for candidate in result.candidates)
        if backend in {"vllm", "sglang"}:
            assert any(candidate.config["attention_dp"] == 1 for candidate in result.candidates)


def test_pinned_backend_version_bypasses_latest_resolution(monkeypatch):
    branch = _branch(_pc())
    monkeypatch.setattr(
        search_mod,
        "enumerate_branches",
        lambda config, *, max_seq_len=None, runner_capabilities=None: [branch],
    )
    monkeypatch.setattr(
        search_mod,
        "resolve_backend_version",
        lambda *args: (_ for _ in ()).throw(AssertionError("must not resolve latest")),
    )
    config = _config()
    config.search_space.backend_version = "0.18.0"
    factory = _FakeRunnerFactory()

    candidates = _run_sweep(
        config,
        runner_factory=factory,
        sampler_factory=_FakeSampler,
        show_progress=False,
    )

    assert candidates
    assert all(candidate.config["backend_version"] == "0.18.0" for candidate in candidates)
    assert all(spec.backend_deployment.backend_version == "0.18.0" for spec in factory.runner.specs)


def test_heterogeneous_disagg_materializes_role_hardware_and_provenance(monkeypatch):
    role = ReplicaParallelConfig(ParallelShape(tp=1, dp=1, moe_tp=1, moe_ep=1), replicas=1)
    parallel = DisaggParallelConfig(prefill=role, decode=role)
    branch = BranchSpace(
        deployment_mode="disagg",
        parallel_configs=(parallel,),
        supported_backends={parallel: frozenset({"vllm"})},
        knob_choices={
            "backend": ["vllm"],
            "prefill_max_num_batched_tokens": [8192],
            "prefill_max_num_seqs": [1],
            "decode_max_num_batched_tokens": [8192],
            "decode_max_num_seqs": [256],
        },
    )
    monkeypatch.setattr(
        search_mod,
        "enumerate_branches",
        lambda config, *, max_seq_len=None, runner_capabilities=None: [branch],
    )
    version_calls = []

    def resolve_version(hardware, backend, *, systems_paths=None):
        version_calls.append((hardware, backend))
        return "0.24.0"

    monkeypatch.setattr(search_mod, "resolve_backend_version", resolve_version)

    class Sampler:
        def __init__(self, branch, study_id, objectives=None):
            del study_id, objectives
            self.branch = branch

        def suggest(self, count):
            selection = {
                "deployment_mode": "disagg",
                **{name: values[0] for name, values in self.branch.knob_choices.items()},
            }
            return [Suggestion(selection=selection, parallel_config=parallel, handle=selection) for _ in range(count)]

        def observe(self, suggestion, metrics):
            del suggestion, metrics

        def observe_infeasible(self, suggestion, reason):
            pytest.fail(f"unexpected infeasible candidate: {suggestion}, {reason}")

    class Runner:
        def __init__(self):
            self.specs = []

        def run(self, spec):
            self.specs.append(spec)
            return ReplayReport(metrics={"output_throughput_tok_s": 1.0})

        def close(self):
            pass

    config = SmartSearchConfig(
        search_space={
            "model_name": "example/model",
            "hardware_sku": "h200_sxm",
            "prefill_hardware_sku": "h200_sxm",
            "decode_hardware_sku": "gb200",
            "backend": ["vllm"],
            "deployment_mode": ["disagg"],
            "gpu_budget": 2,
            "prefill_max_num_batched_tokens": [8192],
            "prefill_max_num_seqs": [1],
            "decode_max_num_batched_tokens": [8192],
            "decode_max_num_seqs": [256],
        },
        workload={"trace_path": TRACE},
        sweep={"max_rounds": 1, "candidates_per_round": 1, "parallel_evals": 1},
        goal={"target": "throughput"},
    )
    runner = Runner()

    result = Sweeper(
        runner_factory=_FakeRunnerFactory(runner=runner),
        sampler_factory=Sampler,
        show_progress=False,
    ).run(config, top_n=None)
    (candidate,) = result.selected_candidates

    assert version_calls == [("h200_sxm", "vllm"), ("gb200", "vllm")]
    assert candidate.config["prefill_hardware_sku"] == "h200_sxm"
    assert candidate.config["decode_hardware_sku"] == "gb200"
    deployment = runner.specs[0].backend_deployment
    assert deployment.prefill_engine_args["aic_system"] == "h200_sxm"
    assert deployment.decode_engine_args["aic_system"] == "gb200"
    assert result.candidates[0].provenance.topology["prefill_hardware_sku"] == "h200_sxm"
    assert result.candidates[0].provenance.topology["decode_hardware_sku"] == "gb200"


def test_parallel_batch_uses_worker_sized_timeout_waves(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    wave_sizes = []
    pools = []

    class ImmediateFuture:
        def __init__(self, result):
            self._result = result

        def result(self):
            return self._result

    class FakeProcessPool:
        def __init__(self, *, initializer, initargs, **kwargs):
            self._processes = {}
            self.shutdown_called = False
            self.shutdown_waits = []
            self.shutdown_wait = None
            initializer(*initargs)
            pools.append(self)

        def submit(self, function, *args):
            return ImmediateFuture(function(*args))

        def shutdown(self, *, wait, cancel_futures):
            self.shutdown_called = True
            self.shutdown_waits.append(wait)
            self.shutdown_wait = wait

    def fake_wait(pending, *, timeout, return_when):
        wave_sizes.append(len(pending))
        return set(pending), set()

    monkeypatch.setattr(search_mod, "ProcessPoolExecutor", FakeProcessPool)
    monkeypatch.setattr(search_mod, "wait", fake_wait)

    candidates = _run_sweep(
        _config(parallel_evals=2, max_eval_seconds=10),
        runner_factory=_FakeRunnerFactory(),
        sampler_factory=_FakeSampler,
        show_progress=False,
    )

    assert len(candidates) == 3
    assert wave_sizes == [2, 1]
    assert len(pools) == 1
    assert pools[0].shutdown_called
    assert pools[0].shutdown_waits == [False]
    assert pools[0].shutdown_wait is False


def test_parallel_results_are_recorded_in_suggestion_order(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    submitted = []
    sampler_seen = {}

    class FakeProcessPool:
        def __init__(self, *, initializer, initargs, **kwargs):
            self._processes = {}
            initializer(*initargs)

        def submit(self, function, *args):
            future = Future()
            future.set_result(function(*args))
            submitted.append(future)
            return future

        def shutdown(self, *, wait, cancel_futures):
            pass

    def last_submitted_first(pending, *, timeout, return_when):
        latest = max(pending, key=submitted.index)
        return {latest}, set(pending) - {latest}

    def factory(branch, study_id, objectives=None):
        sampler_seen["sampler"] = _FakeSampler(branch, study_id, objectives)
        return sampler_seen["sampler"]

    monkeypatch.setattr(search_mod, "ProcessPoolExecutor", FakeProcessPool)
    monkeypatch.setattr(search_mod, "wait", last_submitted_first)

    result = Sweeper(runner_factory=_FakeRunnerFactory(), sampler_factory=factory, show_progress=False).run(
        _config(parallel_evals=3, max_eval_seconds=10), top_n=None
    )

    assert [(record.candidate_id, record.score) for record in result.candidates] == [
        ("candidate-000001", 256.0),
        ("candidate-000002", 512.0),
        ("candidate-000003", 768.0),
    ]
    assert sampler_seen["sampler"].scored == [{"objective": 256.0}, {"objective": 512.0}, {"objective": 768.0}]


def test_suggestion_order_releases_each_result_once_earlier_ones_finish():
    todo = [(object(), None) for _ in range(4)]
    events = []

    def finish(order):
        for index in order:
            events.append(("finished", index))
            yield todo[index][0], index

    for _, index in search_mod._in_suggestion_order(todo, finish([1, 3, 0, 2])):
        events.append(("recorded", index))

    assert events == [
        ("finished", 1),
        ("finished", 3),
        ("finished", 0),
        ("recorded", 0),
        ("recorded", 1),
        ("finished", 2),
        ("recorded", 2),
        ("recorded", 3),
    ]
    with pytest.raises(RuntimeError, match="did not report every suggestion"):
        list(search_mod._in_suggestion_order(todo, finish([1, 0])))


def test_resource_aware_candidates_are_checkpointed_then_reported_in_suggestion_order(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    events = []

    class ResourceFactory(_FakeRunnerFactory):
        def admit_wave(self, specs):
            raise AssertionError("scheduler boundary is replaced below")

    def last_spec_first(specs, *, factory, **kwargs):
        runner = factory.create(0)
        for index in reversed(range(len(specs))):
            yield index, search_mod._run_replay_detailed(specs[index], runner)

    monkeypatch.setattr("aisim.resource_scheduler.evaluate_waves", last_spec_first)
    monkeypatch.setattr("aisim.supervision.checkpoint", lambda event, value: events.append((event, value["score"])))

    Sweeper(runner_factory=ResourceFactory(), sampler_factory=_FakeSampler, show_progress=False).run(
        _config(parallel_evals=3),
        top_n=None,
        on_candidate=lambda record: events.append(("on_candidate", record.score)),
    )

    # The evidence for each candidate is written before any adapter code runs.
    assert events == [
        ("candidate_completed", 256.0),
        ("on_candidate", 256.0),
        ("candidate_completed", 512.0),
        ("on_candidate", 512.0),
        ("candidate_completed", 768.0),
        ("on_candidate", 768.0),
    ]


def test_checkpoints_omit_runner_metadata_that_grows_with_the_trace(monkeypatch, tmp_path):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    # Checkpoints omit runner metadata regardless of its size.
    snapshots = ["x" * 2**21]

    class AgenticRunner(_FakeRunner):
        def run(self, spec):
            return ReplayReport(metrics=super().run(spec).metrics, metadata={"agentic_snapshots": snapshots})

    class ResourceFactory(_FakeRunnerFactory):
        def admit_wave(self, specs):
            raise AssertionError("scheduler boundary is replaced below")

    def in_order(specs, *, factory, **kwargs):
        runner = factory.create(0)
        for index, spec in enumerate(specs):
            yield index, search_mod._run_replay_detailed(spec, runner)

    events = tmp_path / "events.jsonl"
    monkeypatch.setattr("aisim.supervision.runtime_budget", lambda: {"events_path": str(events)})
    monkeypatch.setattr("aisim.resource_scheduler.evaluate_waves", in_order)

    result = Sweeper(
        runner_factory=ResourceFactory(AgenticRunner()), sampler_factory=_FakeSampler, show_progress=False
    ).run(_config(parallel_evals=3), top_n=None)

    lines = events.read_text().splitlines()
    assert len(lines) == 3
    assert all("runner_metadata" not in json.loads(line)["value"]["provenance"] for line in lines)
    assert all(record.provenance.runner_metadata["agentic_snapshots"] == snapshots for record in result.candidates)


def test_timed_out_wave_is_gated_and_pool_is_replaced(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    pools = []
    sampler_seen = {}

    class PendingFuture:
        def result(self):
            raise AssertionError("a timed-out future must not be collected")

    class FakeProcessPool:
        def __init__(self, *, initializer, initargs, **kwargs):
            self._processes = {}
            self.shutdown_called = False
            self.shutdown_waits = []
            initializer(*initargs)
            pools.append(self)

        def submit(self, function, *args):
            return PendingFuture()

        def shutdown(self, *, wait, cancel_futures):
            self.shutdown_called = True
            self.shutdown_waits.append(wait)

    def factory(branch, study_id, objectives=None):
        sampler = _FakeSampler(branch, study_id, objectives)
        sampler_seen["sampler"] = sampler
        return sampler

    monkeypatch.setattr(search_mod, "ProcessPoolExecutor", FakeProcessPool)
    monkeypatch.setattr(search_mod, "wait", lambda pending, **kwargs: (set(), set(pending)))

    candidates = _run_sweep(
        _config(parallel_evals=2, max_eval_seconds=0.01),
        runner_factory=_FakeRunnerFactory(),
        sampler_factory=factory,
        show_progress=False,
    )

    assert candidates == []
    assert len(pools) > 1
    assert all(pool.shutdown_called for pool in pools)
    assert all(True in pool.shutdown_waits for pool in pools[:-1])
    assert pools[-1].shutdown_waits == [False]
    assert all(result[0] == "infeasible" and "exceed runtime" in result[1] for result in sampler_seen["sampler"].scored)


def test_broken_worker_pool_is_friendly_and_always_cleaned_up(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    pools = []

    class BrokenFuture:
        def result(self):
            raise search_mod.BrokenProcessPool("worker exited")

    class FakeProcessPool:
        def __init__(self, *, initializer, initargs, **kwargs):
            self._processes = {}
            self.shutdown_called = False
            self.shutdown_waits = []
            initializer(*initargs)
            pools.append(self)

        def submit(self, function, *args):
            return BrokenFuture()

        def shutdown(self, *, wait, cancel_futures):
            self.shutdown_called = True
            self.shutdown_waits.append(wait)

    monkeypatch.setattr(search_mod, "ProcessPoolExecutor", FakeProcessPool)
    monkeypatch.setattr(search_mod, "wait", lambda pending, **kwargs: (set(pending), set()))

    with pytest.raises(RuntimeError, match="guard a script entrypoint"):
        _run_sweep(
            _config(parallel_evals=2),
            runner_factory=_FakeRunnerFactory(),
            sampler_factory=_FakeSampler,
            show_progress=False,
        )

    assert pools[0].shutdown_called
    assert pools[0].shutdown_waits == [True]


class _CleanupProbeRunner(_FakeRunner):
    """Exercise real worker lifecycles without allocating a simulation workload."""

    def __init__(self, directory, mode, start_barrier=None):
        super().__init__()
        self.directory = directory
        self.mode = mode
        self.start_barrier = start_barrier

    def _mark(self, event):
        import os

        Path(self.directory, f"{os.getpid()}.{event}").touch()

    def run(self, spec):
        if self.start_barrier is not None:
            self.start_barrier.wait()
        if self.mode == "reuse":
            self._mark(f"replay-{self.calls}")
        if self.mode == "timeout":
            import signal
            import time

            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            self._mark("running")
            time.sleep(30)
        return super().run(spec)

    def close(self):
        if self.mode == "hung_finalizer":
            import signal
            import time

            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            self._mark("closing")
            time.sleep(30)
        self._mark("closed")


class _ReusableFactory(_FakeRunnerFactory):
    def __init__(self, runner):
        super().__init__(runner)
        self.peaks = []

    def admit_wave(self, specs):
        return {}

    def wave_reuse_key(self, specs):
        return len(specs)

    def live_pressure(self):
        return None

    def record_peak(self, spec, peak_bytes):
        self.peaks.append(peak_bytes)


@pytest.mark.parametrize("guarded", [False, True], ids=["raw", "resource-guarded"])
def test_direct_native_sweeper_uses_admitted_workers_only_with_guard(monkeypatch, guarded):
    from aisim import resource_scheduler
    from aisim.config.common import ResourceConfig
    from aisim.resources import GuardedRunnerFactory
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.sampler import RandomBranchSampler

    pc = _pc()
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=(pc,),
        supported_backends={pc: frozenset({"vllm"})},
        knob_choices={"backend": ["vllm"], "agg_max_num_seqs": [256, 512, 768], "agg_max_num_batched_tokens": [8192]},
    )
    _stub(monkeypatch, branch)
    runner = _FakeRunner()
    pools = []

    class Pool:
        def __init__(self, *, max_workers, **kwargs):
            pools.append(max_workers)

        def submit(self, fn, spec):
            future = Future()
            future.set_result(search_mod._run_replay_detailed(spec, runner))
            return future

    monkeypatch.setattr(resource_scheduler, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(resource_scheduler, "close_pool", lambda pool: None)
    monkeypatch.setattr(EngineReplayRunnerFactory, "create", lambda self, worker_id: runner)
    monkeypatch.setattr(GuardedRunnerFactory, "admit_wave", lambda self, specs: {})
    factory = EngineReplayRunnerFactory(trace_graph_cache=True)
    if guarded:
        factory = GuardedRunnerFactory(factory, "engine", ResourceConfig())
    config = _config()
    config.workload.trace_format = "weka"
    config.workload.trace_path = str(
        Path(__file__).parents[1] / "e2e/configs/unified_cli/fixtures/traces/weka-two-plays.jsonl"
    )
    candidates = _run_sweep(
        config,
        runner_factory=factory,
        sampler_factory=lambda branch, **kwargs: RandomBranchSampler(branch, seed=1),
        show_progress=False,
    )

    assert len(candidates) == runner.calls == 3
    assert pools == ([1] if guarded else [])


@pytest.mark.parametrize("exit_mode", ["completed", "callback", "interrupted", "dead-worker"])
def test_sweeper_reuses_and_reaps_admitted_workers(monkeypatch, tmp_path, exit_mode):
    from contextlib import nullcontext

    import psutil

    _stub(monkeypatch, _branch(_pc()))
    factory = _ReusableFactory(_CleanupProbeRunner(tmp_path, "reuse"))

    class Sampler(_FakeSampler):
        def suggest(self, count):
            if self.scored and exit_mode == "dead-worker":
                (first,) = tmp_path.glob("*.replay-0")
                psutil.Process(int(first.name.split(".")[0])).kill()
            return super().suggest(len(self.scored) + count)[-count:]

    abort = exit_mode == "interrupted"

    def on_round(round_number, candidates):
        workers = list(tmp_path.glob("*.replay-0"))
        assert len(workers) == round_number
        assert all(not psutil.pid_exists(int(path.name.split(".")[0])) for path in workers)
        if round_number == 2 and abort:
            raise RuntimeError("stop after second wave")

    with pytest.raises(RuntimeError, match="stop after second wave") if abort else nullcontext():
        _run_sweep(
            _config(max_rounds=2, candidates_per_round=1),
            runner_factory=factory,
            sampler_factory=Sampler,
            show_progress=False,
            on_round=on_round if exit_mode in {"callback", "interrupted"} else None,
        )

    pids = [int(path.name.split(".")[0]) for path in tmp_path.glob("*.replay-0")]
    assert len(factory.peaks) == 2
    assert all(not psutil.pid_exists(pid) for pid in pids)
    if exit_mode == "dead-worker":
        assert len(pids) == 2
        assert len(list(tmp_path.glob("*.closed"))) == 1
    elif exit_mode in {"callback", "interrupted"}:
        assert len(pids) == len(list(tmp_path.glob("*.closed"))) == 2
    else:
        (pid,) = pids
        assert (tmp_path / f"{pid}.replay-1").exists()
        assert 0 < factory.peaks[0] <= factory.peaks[1]
        assert (tmp_path / f"{pid}.closed").exists()


def _reap_test_pools(pools, workers):
    """Keep the regression safe even when testing the old leaking implementation."""
    import psutil

    for worker in workers:
        try:
            psutil.Process(worker.pid).kill()
        except psutil.NoSuchProcess:
            pass
    for pool in pools:
        pool.shutdown(wait=True, cancel_futures=True)


def test_direct_sweeper_reaps_term_resistant_workers_before_replacement(monkeypatch, tmp_path):
    import time
    from concurrent.futures import ProcessPoolExecutor

    import psutil

    from aisim import supervision

    _stub(monkeypatch, _branch(_pc()))
    monkeypatch.setattr(supervision, "_GRACE_SECONDS", 0.5)
    pools, workers = [], []

    def make_pool(**kwargs):
        assert all(not psutil.pid_exists(worker.pid) for worker in workers), "replacement overlaps old workers"
        pool = ProcessPoolExecutor(**kwargs)
        pools.append(pool)
        return pool

    def timeout_when_running(pending, **kwargs):
        workers.extend(pools[-1]._processes.values())
        deadline = time.monotonic() + 15
        while len(list(tmp_path.glob("*.running"))) < 2:
            assert time.monotonic() < deadline, "workers did not reach the controlled timeout"
            time.sleep(0.01)
        return set(), set(pending)

    monkeypatch.setattr(search_mod, "ProcessPoolExecutor", make_pool)
    monkeypatch.setattr(search_mod, "wait", timeout_when_running)
    try:
        result = Sweeper(
            runner_factory=_FakeRunnerFactory(_CleanupProbeRunner(str(tmp_path), "timeout")),
            sampler_factory=lambda branch, study_id, objectives=None, **kwargs: _FakeSampler(
                branch, study_id, objectives
            ),
            show_progress=False,
        ).run(_config(parallel_evals=2, candidates_per_round=2, max_eval_seconds=10, max_trials=2))
        assert result.counts.timed_out == 2
        assert not result.selected_candidates
        assert len(pools) == 2
        assert all(not psutil.pid_exists(worker.pid) for worker in workers)
    finally:
        _reap_test_pools(pools, workers)


@pytest.mark.parametrize("mode", ["normal", "hung_finalizer"])
def test_direct_sweeper_bounds_shutdown_and_preserves_completed_results(monkeypatch, tmp_path, mode):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    import psutil

    from aisim import supervision

    _stub(monkeypatch, _branch(_pc()))
    # Only the hung finalizer needs a short grace, to keep the test fast. A healthy shutdown returns as soon as
    # the workers exit, and a spawned worker that is still starting when the sweep ends needs longer than 0.5 s
    # on a loaded host: when the grace expires first, the worker is terminated before its finalizer runs.
    monkeypatch.setattr(supervision, "_GRACE_SECONDS", 0.5 if mode == "hung_finalizer" else 30.0)
    pools, workers = [], []
    real_wait = search_mod.wait
    # Both runners must exist before these instant tasks can trigger shutdown;
    # otherwise the grace period can expire while the second worker is importing.
    start_barrier = get_context("spawn").Barrier(2, timeout=15)

    def make_pool(**kwargs):
        pool = ProcessPoolExecutor(**kwargs)
        pools.append(pool)
        return pool

    def capture_workers(pending, **kwargs):
        workers.extend(worker for worker in pools[-1]._processes.values() if worker not in workers)
        return real_wait(pending, **kwargs)

    monkeypatch.setattr(search_mod, "ProcessPoolExecutor", make_pool)
    monkeypatch.setattr(search_mod, "wait", capture_workers)
    try:
        candidates = _run_sweep(
            _config(parallel_evals=2, candidates_per_round=2),
            runner_factory=_FakeRunnerFactory(_CleanupProbeRunner(str(tmp_path), mode, start_barrier)),
            sampler_factory=_FakeSampler,
            show_progress=False,
        )
        assert [candidate.score for candidate in candidates] == [512.0, 256.0]
        assert len(workers) == 2
        assert all(not psutil.pid_exists(worker.pid) for worker in workers)
        if mode == "hung_finalizer":
            assert list(tmp_path.glob("*.closing"))
            assert not list(tmp_path.glob("*.closed")), "shutdown waited for the hung finalizer"
        else:
            assert len(list(tmp_path.glob("*.closed"))) == 2
    finally:
        _reap_test_pools(pools, workers)


def test_over_budget_candidates_are_observed_infeasible(monkeypatch):
    branch = _branch(_pc(tp=16, replicas=4))  # 64 GPUs
    _stub(monkeypatch, branch)
    sampler_seen = {}

    def factory(branch, study_id, objectives=None):
        sampler = _FakeSampler(branch, study_id, objectives)
        sampler_seen["sampler"] = sampler
        return sampler

    candidates = _run_sweep(
        _config(gpu_budget=32),
        runner_factory=_FakeRunnerFactory(),
        sampler_factory=factory,
        show_progress=False,
    )

    assert candidates == []
    scored = sampler_seen["sampler"].scored
    assert len(scored) == 33
    assert all(item[0] == "infeasible" for item in scored)
    assert all("over gpu_budget" in item[1] for item in scored)


def test_runner_failure_is_observed_infeasible(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    sampler_seen = {}

    class BoomRunner(_FakeRunner):
        def run(self, spec):
            raise RuntimeError("replay blew up")

    def factory(branch, study_id, objectives=None):
        sampler = _FakeSampler(branch, study_id, objectives)
        sampler_seen["sampler"] = sampler
        return sampler

    candidates = _run_sweep(
        _config(),
        runner_factory=_FakeRunnerFactory(BoomRunner()),
        sampler_factory=factory,
        show_progress=False,
    )

    assert candidates == []
    assert all(item[0] == "infeasible" for item in sampler_seen["sampler"].scored)


@pytest.mark.parametrize("invalid_metric", [float("nan"), float("inf"), True, "1"])
def test_runner_report_rejects_non_finite_or_non_numeric_metrics(invalid_metric):
    spec = ReplaySpec(
        backend_deployment=BackendDeploymentSpec(
            deployment_mode="agg",
            backend="vllm",
            backend_version="test",
        ),
        workload={},
        goal={},
    )

    class InvalidRunner:
        def run(self, replay_spec):
            assert replay_spec is spec
            return ReplayReport(metrics={"objective": invalid_metric})

    metrics, outcome, reason = search_mod._run_replay(spec, InvalidRunner())

    assert metrics is None
    assert outcome == "failed"
    assert "runner metric" in reason


def test_runner_report_requires_replay_report_and_strict_json_metadata():
    spec = ReplaySpec(
        backend_deployment=BackendDeploymentSpec(
            deployment_mode="agg",
            backend="vllm",
            backend_version="test",
        ),
        workload={},
        goal={},
    )

    class WrongTypeRunner:
        def run(self, replay_spec):
            return {"output_throughput_tok_s": 1.0}

    class InvalidMetadataRunner:
        def run(self, replay_spec):
            return ReplayReport(
                metrics={"output_throughput_tok_s": 1.0},
                metadata={"not_json": (1, 2)},
            )

    assert search_mod._run_replay(spec, WrongTypeRunner())[1] == "failed"
    result = search_mod._run_replay(spec, InvalidMetadataRunner())
    assert result[1] == "failed"
    assert "metadata" in result[2]


def test_goodput_goal_fails_closed_when_runner_omits_metric(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    sampler_seen = {}

    def factory(branch, study_id, objectives=None):
        sampler = _FakeSampler(branch, study_id, objectives)
        sampler_seen["sampler"] = sampler
        return sampler

    config = _config(candidates_per_round=1).model_copy(
        update={
            "goal": OptimizationGoal(
                target="goodput_per_gpu",
                sla={"ttft_ms": 2000.0, "itl_ms": 30.0},
            )
        }
    )
    candidates = _run_sweep(
        config,
        runner_factory=_FakeRunnerFactory(),
        sampler_factory=factory,
        show_progress=False,
    )

    assert candidates == []
    assert sampler_seen["sampler"].scored
    assert all(
        item[0] == "infeasible" and "goodput_output_throughput_tok_s" in item[1]
        for item in sampler_seen["sampler"].scored
    )


def test_strict_aggregate_sla_gates_before_sampler_observation_and_ranking(
    monkeypatch,
):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    sampler_seen = {}

    def sampler_factory(branch, study_id, objectives=None):
        sampler = _FakeSampler(branch, study_id, objectives)
        sampler_seen["sampler"] = sampler
        return sampler

    class LatencyRunner(_FakeRunner):
        def run(self, spec: ReplaySpec) -> ReplayReport:
            self.calls += 1
            self.specs.append(spec)
            args = spec.backend_deployment.agg_engine_args
            assert args is not None
            max_seqs = float(args["max_num_seqs"])
            return ReplayReport(
                metrics={
                    "completed_requests": 1.0,
                    "num_ttft_samples": 1.0,
                    "num_tpot_samples": 1.0,
                    "output_throughput_tok_s": max_seqs,
                    "mean_ttft_ms": 100.0,
                    "mean_tpot_ms": max_seqs / 32.0,
                }
            )

    base = _config()
    config = SmartSearchConfig(
        search_space=base.search_space,
        workload={
            "isl": 1024,
            "osl": 128,
            "concurrency": 16,
            "num_request_ratio": 2,
        },
        sweep=base.sweep,
        goal={
            "target": "throughput",
            "sla": {"itl_ms": 16.0},
            "strict_sla": True,
        },
    )
    candidates = _run_sweep(
        config,
        runner_factory=_FakeRunnerFactory(runner=LatencyRunner()),
        sampler_factory=sampler_factory,
        show_progress=False,
    )

    assert [candidate.score for candidate in candidates] == [512.0, 256.0]
    assert any(
        isinstance(item, tuple) and item[0] == "infeasible" and "strict aggregate SLA violation" in item[1]
        for item in sampler_seen["sampler"].scored
    )


def test_strict_aggregate_sla_rejects_reports_without_latency_samples(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    sampler_seen = {}

    def sampler_factory(branch, study_id, objectives=None):
        sampler = _FakeSampler(branch, study_id, objectives)
        sampler_seen["sampler"] = sampler
        return sampler

    class EmptyLatencyRunner(_FakeRunner):
        def run(self, spec: ReplaySpec) -> ReplayReport:
            self.calls += 1
            self.specs.append(spec)
            return ReplayReport(
                metrics={
                    "completed_requests": 0.0,
                    "num_e2e_latency_samples": 0.0,
                    "output_throughput_tok_s": 0.0,
                    "mean_e2e_latency_ms": 0.0,
                }
            )

    base = _config(candidates_per_round=1)
    config = base.model_copy(
        update={
            "goal": OptimizationGoal(
                target="throughput",
                sla=SLATarget(e2e_ms=100.0),
                strict_sla=True,
            )
        }
    )
    candidates = _run_sweep(
        config,
        runner_factory=_FakeRunnerFactory(runner=EmptyLatencyRunner()),
        sampler_factory=sampler_factory,
        show_progress=False,
    )

    assert candidates == []
    assert any(
        isinstance(item, tuple) and item[0] == "infeasible" and "no qualifying samples" in item[1]
        for item in sampler_seen["sampler"].scored
    )


def test_replay_spec_version_is_checked_before_runner_creation(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)

    class IncompatibleFactory(_FakeRunnerFactory):
        def capabilities(self):
            return RunnerCapabilities(
                replay_spec_api_version=3,
                supported_backend_topologies=(("*", "*"),),
            )

    factory = IncompatibleFactory()
    with pytest.raises(ValueError, match="runner version 3"):
        _run_sweep(
            _config(),
            runner_factory=factory,
            sampler_factory=_FakeSampler,
            show_progress=False,
        )

    assert factory.worker_ids == []


def test_unsupported_backend_pair_never_reaches_runner(monkeypatch):
    pc = _pc()
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=(pc,),
        supported_backends={pc: frozenset({"vllm"})},
        knob_choices={"backend": ["vllm", "trtllm"]},
    )
    _stub(monkeypatch, branch)
    sampler_seen = {}

    class NeverCalledRunner(_FakeRunner):
        def run(self, spec):
            raise AssertionError("unsupported pairs must not reach replay")

    def factory(branch, study_id, objectives=None):
        sampler = _FakeSampler(branch, study_id, objectives)
        sampler_seen["sampler"] = sampler
        return sampler

    candidates = _run_sweep(
        _config(),
        runner_factory=_FakeRunnerFactory(NeverCalledRunner()),
        sampler_factory=factory,
        show_progress=False,
    )

    assert candidates == []
    scored = sampler_seen["sampler"].scored
    assert len(scored) == 33
    assert all(item[0] == "infeasible" for item in scored)
    assert all("does not support" in item[1] for item in scored)


def test_study_id_is_unique_per_run(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    seen = []

    def factory(branch, study_id, objectives=None):
        seen.append(study_id)
        return _FakeSampler(branch, study_id, objectives)

    sweeper = Sweeper(
        runner_factory=_FakeRunnerFactory(),
        sampler_factory=factory,
        show_progress=False,
    )
    for _ in range(2):
        sweeper.run(_config())

    assert len(seen) == 2 and seen[0] != seen[1]
    assert all(study_id.startswith("sweeper_agg_") for study_id in seen)


def test_candidate_build_error_is_reported_not_raised(monkeypatch, capsys):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    sampler_seen = {}

    class BadSampler(_FakeSampler):
        def suggest(self, count):
            selection = {
                "deployment_mode": "agg",
                "backend": "trtllm",
                "agg_max_num_batched_tokens": 8192,
            }
            return [
                Suggestion(
                    selection=selection,
                    parallel_config=self.branch.parallel_configs[0],
                    handle=selection,
                )
                for _ in range(count)
            ]

    def factory(branch, study_id, objectives=None):
        sampler = BadSampler(branch, study_id, objectives)
        sampler_seen["sampler"] = sampler
        return sampler

    candidates = _run_sweep(
        _config(),
        runner_factory=_FakeRunnerFactory(),
        sampler_factory=factory,
        show_progress=True,
    )

    assert candidates == []
    scored = sampler_seen["sampler"].scored
    assert len(scored) == 33
    assert scored[0][0] == "infeasible"
    assert "candidate build failed" in scored[0][1]
    output = capsys.readouterr().out
    assert "Sweeper failure reason(s): candidate build failed" in output
    assert "(x11)" in output
    assert "22 cache hit(s)" in output


def test_duplicate_full_samples_use_cache_and_are_replaced(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    seen = {}

    class DuplicateThenUniqueSampler(_FakeSampler):
        def __init__(self, branch, study_id, objectives=None):
            super().__init__(branch, study_id, objectives)
            self.ask_no = 0

        def suggest(self, count):
            self.ask_no += 1
            seqs = [256] * count if self.ask_no == 1 else [512, 768][:count]
            return [
                Suggestion(
                    selection=(selection := _selection(value)),
                    parallel_config=self.branch.parallel_configs[0],
                    handle=selection,
                )
                for value in seqs
            ]

    def factory(branch, study_id, objectives=None):
        sampler = DuplicateThenUniqueSampler(branch, study_id, objectives)
        seen["sampler"] = sampler
        return sampler

    runner = _FakeRunner()
    candidates = _run_sweep(
        _config(),
        runner_factory=_FakeRunnerFactory(runner),
        sampler_factory=factory,
        show_progress=False,
    )

    assert runner.calls == 3
    assert {candidate.config["agg_max_num_seqs"] for candidate in candidates} == {
        256,
        512,
        768,
    }
    assert len(seen["sampler"].scored) == 5


def test_cache_identity_preserves_distinct_json_scalar_types():
    parallel = _pc()
    boolean = Suggestion(
        selection={"adapter::example::choice": True},
        parallel_config=parallel,
        handle=None,
    )
    integer = Suggestion(
        selection={"adapter::example::choice": 1},
        parallel_config=parallel,
        handle=None,
    )
    floating = Suggestion(
        selection={"adapter::example::choice": 1.0},
        parallel_config=parallel,
        handle=None,
    )

    keys = {
        search_mod._suggestion_cache_key(suggestion, ("same-context",)) for suggestion in (boolean, integer, floating)
    }
    assert len(keys) == 3


def test_projection_stall_only_stops_current_branch(monkeypatch):
    parallel = _pc()
    agg = _branch(parallel)
    disagg = BranchSpace(
        deployment_mode="disagg",
        parallel_configs=(parallel,),
        supported_backends={parallel: frozenset({"trtllm"})},
        knob_choices={"backend": ["trtllm"]},
    )
    monkeypatch.setattr(
        search_mod,
        "enumerate_branches",
        lambda config, *, max_seq_len=None, runner_capabilities=None: [agg, disagg],
    )
    monkeypatch.setattr(search_mod, "resolve_backend_version", lambda hw, be, systems_paths=None: "1.3.0rc10")
    seen = []

    class RepeatingSampler(_FakeSampler):
        def suggest(self, count):
            suggestions = super().suggest(1)
            return suggestions * count

    class EmptySampler(_FakeSampler):
        def suggest(self, count):
            return []

    def factory(branch, study_id, objectives=None):
        seen.append(branch.deployment_mode)
        sampler_type = RepeatingSampler if branch.deployment_mode == "agg" else EmptySampler
        return sampler_type(branch, study_id, objectives)

    _run_sweep(
        _config(),
        runner_factory=_FakeRunnerFactory(),
        sampler_factory=factory,
        show_progress=False,
    )

    assert seen == ["agg", "disagg"]


def _pareto_config():
    return SmartSearchConfig(
        search_space={
            "model_name": "deepseek-ai/DeepSeek-V3",
            "hardware_sku": "gb200",
            "backend": ["trtllm"],
            "deployment_mode": ["agg"],
            "gpu_budget": 32,
        },
        workload={
            "isl": 1024,
            "osl": 1024,
            "kv_load_ratio": [0.0, 1.0],
            "num_request_ratio": 10,
        },
        sweep={"max_rounds": 1, "candidates_per_round": 3, "parallel_evals": 1},
        goal={"target": "pareto"},
    )


_PARETO_POINTS = {4: (100.0, 40.0), 8: (150.0, 25.0), 16: (180.0, 12.0)}


class _ParetoSampler:
    def __init__(self, branch, study_id, objectives=None):
        self.branch = branch
        self.objectives = objectives
        self.observed: list = []

    def suggest(self, count):
        return [
            Suggestion(
                selection={
                    **_selection(256),
                    "kv_load_ratio": ratio,
                },
                parallel_config=self.branch.parallel_configs[0],
                handle={"kv_load_ratio": ratio},
            )
            for ratio in (0.25, 0.5, 1.0)
        ]

    def observe(self, suggestion, metrics):
        self.observed.append(metrics)

    def observe_infeasible(self, suggestion, reason):
        self.observed.append(("infeasible", reason))


class _ParetoRunner(_FakeRunner):
    def run(self, spec):
        assert spec.concurrency is not None
        throughput, per_user = _PARETO_POINTS[spec.concurrency]
        return ReplayReport(
            metrics={
                "num_tpot_samples": 3.0,
                "output_throughput_tok_s": throughput,
                "mean_output_token_throughput_per_user": per_user,
                "gpu_hours": 1.0,
                "duration_ms": 3_600_000.0,
            }
        )


def test_pareto_sweep_preserves_kv_load_and_returns_front(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    concurrency_by_ratio = {0.25: 4, 0.5: 8, 1.0: 16}

    def fake_resolve(sample, *, workload, parallel_config, ratio, backend_version):
        return KVLoadResolution(
            ratio=ratio,
            concurrency=concurrency_by_ratio[ratio],
            concurrency_capacity=16,
            role_capacity_tokens={"agg": 24_576},
        )

    monkeypatch.setattr(search_mod, "resolve_kv_load", fake_resolve)
    seen = {}

    def factory(branch, study_id, objectives=None):
        sampler = _ParetoSampler(branch, study_id, objectives)
        seen["sampler"] = sampler
        return sampler

    front = _run_sweep(
        _pareto_config(),
        runner_factory=_FakeRunnerFactory(_ParetoRunner()),
        sampler_factory=factory,
        show_progress=False,
    )

    assert [c.objectives["throughput_per_user"] for c in front] == [12.0, 25.0, 40.0]
    assert [c.objectives["throughput_per_gpu"] for c in front] == [
        180.0,
        150.0,
        100.0,
    ]
    assert {candidate.config["concurrency"] for candidate in front} == {4, 8, 16}
    assert {candidate.config["kv_load_ratio"] for candidate in front} == {
        0.25,
        0.5,
        1.0,
    }
    assert seen["sampler"].objectives == [
        ("throughput_per_gpu", True),
        ("throughput_per_user", True),
    ]
    assert all(set(metrics) == {"throughput_per_gpu", "throughput_per_user"} for metrics in seen["sampler"].observed)


@pytest.fixture(autouse=True)
def _isolate_estimator_data_for_orchestration(monkeypatch):
    # These tests use synthetic models/runners. Native construction is exercised
    # by the estimator contract tests and CLI round trips.
    from aisim.sweeper.forward_pass_estimator import ForwardPassEstimatorResolver

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_candidate", lambda self, sample: {})


@pytest.mark.parametrize("fail", [False, True])
def test_materialization_preserves_resolved_estimator_or_reports_failure(monkeypatch, fail):
    from aisim.sweeper.forward_pass_estimator import (
        ForwardPassEstimatorResolutionError,
        ForwardPassEstimatorResolver,
    )
    from aisim.sweeper.replay import ForwardPassEstimatorSpec

    config = _config()
    config.search_space.agg_num_gpu_blocks = 128
    identity = {
        "model": "model",
        "system": "system",
        "backend": "trtllm",
        "backend_version": "resolved-version",
        "database_mode": "SILICON",
        "estimation_mode": "op_level",
        "fallback_policy": "deny",
        "tp": 4,
        "pp": 1,
        "attention_dp_size": 1,
        "moe_tp_size": 1,
        "moe_ep_size": 4,
        "systems_paths": ["root"],
        "enable_eplb": False,
        "moe_backend": None,
        "wideep_num_slots": None,
    }
    resolved = ForwardPassEstimatorSpec(config=identity)

    def resolve(self, sample):
        if fail:
            raise ForwardPassEstimatorResolutionError("fixture resolution failed")
        return {"agg": resolved}

    monkeypatch.setattr(ForwardPassEstimatorResolver, "resolve_candidate", resolve)

    def artifact(sample, spec):
        assert sample["forward_pass_estimators"]["agg"]["config"] == identity
        assert spec.backend_deployment.forward_pass_estimators["agg"].config == identity
        return {"resolved": identity}

    prepared, error = search_mod._materialize_one(
        _selection(256),
        _pc(),
        config=config,
        goal=config.goal,
        providers={},
        provider_plans={},
        runner_factory=_FakeRunnerFactory(),
        prediction_config_factory=artifact,
    )
    if fail:
        assert prepared is None
        assert error.outcome == "failed"
        assert "fixture resolution failed" in error.reason
    else:
        assert error is None
        assert prepared.sample["backend_version"] == "resolved-version"
        assert prepared.prediction_config == {"resolved": identity}
        payload = prepared.replay_spec.backend_deployment.agg_engine_args["timing_model"]["config"]
        assert payload == {
            k: v for k, v in identity.items() if k not in {"enable_eplb", "moe_backend", "wideep_num_slots"}
        }


@pytest.mark.parametrize(
    "message,outcome,category",
    [
        ("Invalid quantized MoE configuration: expert shard is not aligned", "infeasible", "kv_capacity"),
        ("num_heads must be divisible by tp_size", "failed", "candidate_materialization"),
        ("unexpected memory estimation failure", "failed", "candidate_materialization"),
    ],
)
def test_kv_load_materialization_preserves_shard_capacity_outcome(monkeypatch, tmp_path, message, outcome, category):
    from aisim.sweeper import kv_estimate, kv_load

    config = _pareto_config()
    config.search_space.backend_version = "preflight-version"
    config.search_space.agg_timing_model = {
        "type": "external",
        "provider": "aic",
        "config": {"backend_version": "custom-version", "systems_paths": [str(tmp_path)]},
    }
    seen_versions = []

    def reject_shard(*args, backend_version, **kwargs):
        seen_versions.append(backend_version)
        raise ValueError(message)

    monkeypatch.setattr(kv_estimate, "estimate_kv_cache", reject_shard)
    kv_load._per_rank_capacity_tokens.cache_clear()
    try:
        prepared, error = search_mod._materialize_one(
            {**_selection(256), "kv_load_ratio": 1.0},
            _pc(),
            config=config,
            goal=config.goal,
            providers={},
            provider_plans={},
            runner_factory=_FakeRunnerFactory(),
        )
    finally:
        kv_load._per_rank_capacity_tokens.cache_clear()

    assert seen_versions == ["custom-version"]
    assert prepared is None
    assert error.outcome == outcome
    assert error.reason_category.value == category
    assert message in error.reason


def test_on_candidate_fires_once_per_feasible_outcome_in_suggestion_order(monkeypatch):
    branch = _branch(_pc())  # 8 GPUs
    _stub(monkeypatch, branch)
    factory = _FakeRunnerFactory()
    seen: list[CandidateRecord] = []

    result = Sweeper(
        runner_factory=factory,
        sampler_factory=_FakeSampler,
        show_progress=False,
    ).run(_config(), top_n=None, on_candidate=seen.append)

    assert [record.status for record in seen] == [CandidateStatus.FEASIBLE] * 3
    # Suggestion order (increasing max_num_seqs), not the best-first ranked order.
    assert [record.score for record in seen] == [256.0, 512.0, 768.0]

    # on_candidate must receive a detached copy: mutating it must not reach the
    # ledger record returned in the SweepResult. A shallow copy (or handing out
    # the ledger record itself) would let this mutation leak through.
    mutated = seen[0]
    original_config = deepcopy(mutated.config)
    mutated.config["max_num_seqs"] = "mutated-by-callback"

    ledger_record = next(r for r in result.candidates if r.candidate_id == mutated.candidate_id)
    assert ledger_record.config == original_config
    assert ledger_record.config is not mutated.config


def test_on_candidate_reports_infeasible_outcomes_too(monkeypatch):
    branch = _branch(_pc(tp=16, replicas=4))  # 64 GPUs, exceeds a 32 GPU budget
    _stub(monkeypatch, branch)
    seen: list[CandidateRecord] = []

    Sweeper(
        runner_factory=_FakeRunnerFactory(),
        sampler_factory=_FakeSampler,
        show_progress=False,
    ).run(_config(gpu_budget=32), top_n=None, on_candidate=seen.append)

    assert len(seen) == 33
    assert all(record.status == CandidateStatus.INFEASIBLE for record in seen)
    assert all("over gpu_budget" in (record.reason or "") for record in seen)


@pytest.mark.parametrize("transient", [False, True])
def test_duplicate_failure_cache_preserves_transient_retries(monkeypatch, capsys, transient):
    from dataclasses import replace

    from aisim.sweeper.result import ReasonCategory

    _stub(monkeypatch, _branch(_pc()))
    runner = _FakeRunner()
    score = search_mod._score_prepared

    def controlled_score(prepared, replay_result, **kwargs):
        result = score(prepared, replay_result, **kwargs)
        if transient and runner.calls > 1:
            return result
        return replace(
            result,
            candidate=None,
            observe_metrics=None,
            outcome="resource_limited" if transient else "infeasible",
            reason="test host admission" if transient else "test fixed SLA violation",
            reason_category=ReasonCategory.RESOURCE_LIMIT if transient else ReasonCategory.SLA_CONSTRAINT,
        )

    monkeypatch.setattr(search_mod, "_score_prepared", controlled_score)
    sampler_seen = []

    def factory(branch, study_id, objectives=None, **kwargs):
        sampler = _FakeSampler(branch, study_id, objectives)
        sampler_seen.append(sampler)
        return sampler

    result = Sweeper(runner_factory=_FakeRunnerFactory(runner), sampler_factory=factory, show_progress=True).run(
        _config(max_rounds=4, max_trials=4, candidates_per_round=1, max_eval_seconds=None),
        top_n=None,
    )
    assert len(sampler_seen[0].scored) == 4
    assert runner.calls == (2 if transient else 1)
    assert result.counts.cache_hits == (2 if transient else 3)
    assert result.counts.resource_limited == (1 if transient else 0)
    assert result.counts.infeasible == (0 if transient else 1)
    assert len(result.selected_candidates) == (1 if transient else 0)
    captured = capsys.readouterr()
    assert "4/4" in captured.err
    assert "Search coverage: 4/4 suggestions" in captured.out


def test_budgeted_bayesian_search_finishes_a_nine_point_space_in_one_round(monkeypatch):
    branch = _branch(_pc())
    branch.knob_choices.update(agg_max_num_batched_tokens=[2048, 4096, 8192], agg_max_num_seqs=[32, 64, 128])
    _stub(monkeypatch, branch)
    runner = _FakeRunner()
    result = Sweeper(runner_factory=_FakeRunnerFactory(runner), show_progress=False).run(
        _config(max_trials=320, candidates_per_round=16, max_eval_seconds=None, algorithm="bayesian"),
    )
    assert runner.calls == result.counts.feasible == 9
    assert result.counts.cache_hits == 0


@pytest.mark.parametrize("max_trials", [16, 320])
@pytest.mark.parametrize("conditional", [False, True])
def test_finite_bayesian_bounds_persistent_scheduler_timeouts(monkeypatch, max_trials, conditional):
    from collections import Counter
    from dataclasses import replace

    from aisim.sweeper.result import ReasonCategory
    from aisim.sweeper.search_space import ConditionalDimensionSpace

    branch = _branch(_pc())
    branch.knob_choices.update(agg_max_num_batched_tokens=[8192], agg_max_num_seqs=[32])
    if conditional:
        branch.knob_choices["agg_max_num_seqs"] = [32, 64]
        branch = replace(
            branch,
            conditional_dimensions=(
                ConditionalDimensionSpace(
                    selector="agg_max_num_seqs", values=(32,), knob_choices={"agg_max_num_batched_tokens": [8192]}
                ),
            ),
        )
    _stub(monkeypatch, branch)
    pools = []
    attempted = []

    class PendingPool:
        def __init__(self, **kwargs):
            self._processes = {}
            self.shutdown_waits = []
            pools.append(self)

        def submit(self, function, spec):
            attempted.append(spec.backend_deployment.agg_engine_args["max_num_seqs"])
            return Future()

        def shutdown(self, *, wait, cancel_futures):
            self.shutdown_waits.append(wait)

    monkeypatch.setattr(search_mod, "ProcessPoolExecutor", PendingPool)
    monkeypatch.setattr(search_mod, "wait", lambda pending, **kwargs: (set(), set(pending)))
    rounds = []
    result = Sweeper(runner_factory=_FakeRunnerFactory(), show_progress=False).run(
        _config(max_rounds=20, max_trials=max_trials, candidates_per_round=16, parallel_evals=16, algorithm="bayesian"),
        on_round=lambda number, candidates: rounds.append(number),
    )

    assert Counter(attempted) == ({32: 2, 64: 2} if conditional else {32: 2})
    assert result.counts.timed_out == len(attempted)
    assert result.counts.feasible == result.counts.cache_hits == 0
    assert result.selected_candidates == []
    assert all(record.status is CandidateStatus.TIMED_OUT for record in result.candidates)
    assert all(record.reason_category is ReasonCategory.RUNTIME_TIMEOUT for record in result.candidates)
    assert rounds == [1]
    assert all(pool.shutdown_waits == [True] for pool in pools[:-1])
    assert pools[-1].shutdown_waits == [False]


def test_budgeted_bayesian_search_finishes_mixed_backend_space_in_one_round(monkeypatch):
    first, second, third = (_pc(tp=tp, replicas=1) for tp in (1, 2, 4))
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=(first, second, third),
        supported_backends={
            first: frozenset({"vllm"}),
            second: frozenset({"vllm"}),
            third: frozenset({"vllm", "trtllm"}),
        },
        knob_choices={
            "backend": ["vllm", "trtllm"],
            "agg_max_num_batched_tokens": [8192],
            "agg_max_num_seqs": [32, 64, 128],
        },
    )
    _stub(monkeypatch, branch)
    base = _config(max_trials=320, candidates_per_round=16, max_eval_seconds=None, algorithm="bayesian")
    config = SmartSearchConfig(
        search_space={
            **base.search_space.model_dump(),
            "model_name": "Qwen/Qwen3-30B-A3B",
            "hardware_sku": "h200_sxm",
            "backend": ["vllm", "trtllm"],
        },
        workload=base.workload,
        sweep=base.sweep,
        goal=base.goal,
    )
    runner = _FakeRunner()
    result = Sweeper(runner_factory=_FakeRunnerFactory(runner), show_progress=False).run(config)
    assert runner.calls == result.counts.feasible == 12
    assert result.counts.cache_hits == 0
    assert [spec.backend_deployment.backend for spec in runner.specs].count("vllm") == 9
    assert [spec.backend_deployment.backend for spec in runner.specs].count("trtllm") == 3


@pytest.mark.parametrize("algorithm", ["bayesian", "random"])
@pytest.mark.parametrize("timed_out", [False, True])
def test_finite_sampler_retries_transient_failure_before_exhausting_space(monkeypatch, algorithm, timed_out):
    from dataclasses import replace

    from aisim.sweeper.result import ReasonCategory
    from aisim.sweeper.sampler import make_branch_sampler

    branch = _branch(_pc())
    branch.knob_choices.update(agg_max_num_batched_tokens=[8192], agg_max_num_seqs=[256])
    _stub(monkeypatch, branch)
    runner = _FakeRunner()
    score = search_mod._score_prepared

    def refuse_first(prepared, replay_result, **kwargs):
        result = score(prepared, replay_result, **kwargs)
        if runner.calls == 1:
            return replace(
                result,
                candidate=None,
                observe_metrics=None,
                outcome="infeasible" if timed_out else "resource_limited",
                reason="exceed runtime" if timed_out else "temporary host pressure",
                reason_category=ReasonCategory.RUNTIME_TIMEOUT if timed_out else ReasonCategory.RESOURCE_LIMIT,
            )
        return result

    monkeypatch.setattr(search_mod, "_score_prepared", refuse_first)
    result = Sweeper(
        runner_factory=_FakeRunnerFactory(runner), sampler_factory=make_branch_sampler, show_progress=False
    ).run(
        _config(max_rounds=3, max_trials=3, candidates_per_round=1, max_eval_seconds=None, algorithm=algorithm),
    )
    assert runner.calls == 2
    assert result.counts.feasible == 1
    assert result.counts.resource_limited == (0 if timed_out else 1)
    assert result.counts.timed_out == (1 if timed_out else 0)
    assert result.counts.cache_hits == 0
    assert len(result.selected_candidates) == 1


@pytest.mark.parametrize("strict, expected", [(False, [768.0, 512.0, 256.0]), (True, [512.0, 256.0])])
def test_aiperf_constraint_filters_before_optimizer_feedback(monkeypatch, strict, expected):
    _stub(monkeypatch, _branch(_pc()))
    seen = {}

    def sampler_factory(branch, study_id, objectives=None):
        sampler = _FakeSampler(branch, study_id, objectives)
        seen["sampler"] = sampler
        return sampler

    class MetricRunner(_FakeRunner):
        def run(self, spec):
            report = super().run(spec)
            seqs = report.metrics["output_throughput_tok_s"]
            return ReplayReport(metrics={**report.metrics, "num_e2e_latency_samples": 2.0, "p99_e2e_latency_ms": seqs})

    base = _config()
    config = SmartSearchConfig(
        search_space=base.search_space,
        workload=base.workload,
        sweep=base.sweep,
        goal={
            "target": "throughput",
            "strict_sla": strict,
            "metric_constraints": [{"metric": "request_latency.p99", "operator": "lte", "threshold": 512}],
        },
    )
    result = Sweeper(
        runner_factory=_FakeRunnerFactory(MetricRunner()), sampler_factory=sampler_factory, show_progress=False
    ).run(config, top_n=None)
    assert [candidate.score for candidate in result.selected_candidates] == expected
    rejected = [item for item in seen["sampler"].scored if isinstance(item, tuple)]
    assert len(rejected) == int(strict)
    if strict:
        assert "request_latency.p99" in rejected[0][1]
    restored = type(result).model_validate_json(result.model_dump_json())
    assert [candidate.score for candidate in restored.selected_candidates] == expected


def test_strict_constraint_failure_wins_over_missing_objective_samples(monkeypatch):
    from aisim.sweeper.result import ReasonCategory

    _stub(monkeypatch, _branch(_pc()))
    base = _config()
    # The fake report has no latency samples: the objective and the constraint both lack them.
    config = SmartSearchConfig(
        search_space=base.search_space,
        workload=base.workload,
        sweep=base.sweep,
        goal={
            "target": "request_latency.p99",
            "strict_sla": True,
            "metric_constraints": [{"metric": "request_latency.p99", "operator": "lte", "threshold": 512}],
        },
    )
    result = Sweeper(
        runner_factory=_FakeRunnerFactory(_FakeRunner()), sampler_factory=_FakeSampler, show_progress=False
    ).run(config, top_n=None)
    assert result.candidates
    assert {candidate.reason_category for candidate in result.candidates} == {ReasonCategory.SLA_CONSTRAINT}


@pytest.mark.parametrize(
    "goal",
    [
        {"target": "request_latency.p99"},
        {"target": "pareto", "pareto_objectives": ["throughput", "request_latency.p99"]},
    ],
)
@pytest.mark.parametrize(
    "metrics, outcome, category",
    [
        ({}, "infeasible", "no_samples"),
        ({"num_e2e_latency_samples": 2.0}, "failed", "invalid_metrics"),
        ({"num_e2e_latency_samples": 2.0, "p99_e2e_latency_ms": -1.0}, "failed", "invalid_metrics"),
    ],
)
def test_aiperf_objective_separates_missing_samples_from_invalid_values(monkeypatch, goal, metrics, outcome, category):
    _stub(monkeypatch, _branch(_pc()))
    seen = {}

    def sampler_factory(branch, study_id, objectives=None):
        seen["sampler"] = _FakeSampler(branch, study_id, objectives)
        return seen["sampler"]

    class MetricRunner(_FakeRunner):
        def run(self, spec):
            return ReplayReport(metrics={**super().run(spec).metrics, **metrics})

    base = _config()
    config = SmartSearchConfig(search_space=base.search_space, workload=base.workload, sweep=base.sweep, goal=goal)
    result = Sweeper(
        runner_factory=_FakeRunnerFactory(MetricRunner()), sampler_factory=sampler_factory, show_progress=False
    ).run(config, top_n=None)
    assert {(c.status.value, c.reason_category.value) for c in result.candidates} == {(outcome, category)}
    # Neither case is ranked: the optimizer only receives infeasible feedback.
    assert all(isinstance(item, tuple) and item[0] == "infeasible" for item in seen["sampler"].scored)
    # Rejected candidates keep every reported value, including the invalid one.
    for candidate in result.candidates:
        assert candidate.metrics["gpu_hours"] == 1.0
        assert {key: candidate.metrics.get(key) for key in metrics} == metrics
        assert ("p99_e2e_latency_ms" in candidate.metrics) == ("p99_e2e_latency_ms" in metrics)
    if category == "invalid_metrics":
        assert all(
            c.reason.startswith("runner contract violation:") and "is invalid" in c.reason for c in result.candidates
        )


@pytest.mark.parametrize(
    "goal",
    [
        {"target": "total_throughput"},
        {"target": "pareto", "pareto_objectives": ["total_throughput_per_gpu", "throughput"]},
    ],
)
def test_total_token_objective_never_falls_back_to_a_missing_total(monkeypatch, goal):
    _stub(monkeypatch, _branch(_pc()))

    class TotalRunner(_FakeRunner):
        def run(self, spec):
            # 9 input tokens per output token over one hour on one GPU.
            metrics = super().run(spec).metrics
            total = metrics["output_throughput_tok_s"] * 10.0
            return ReplayReport(metrics={**metrics, "total_throughput_tok_s": total, "duration_ms": 3_600_000.0})

    base = _config()
    config = SmartSearchConfig(search_space=base.search_space, workload=base.workload, sweep=base.sweep, goal=goal)

    def sweep(runner):
        return Sweeper(
            runner_factory=_FakeRunnerFactory(runner), sampler_factory=_FakeSampler, show_progress=False
        ).run(config, top_n=None)

    # A report without the total is a contract failure, not a zero score.
    missing = sweep(_FakeRunner())
    assert {(c.status.value, c.reason_category.value) for c in missing.candidates} == {("failed", "runner_contract")}
    assert all("total_throughput_tok_s" in c.reason for c in missing.candidates)

    reported = sweep(TotalRunner())
    assert reported.candidates
    for candidate in reported.candidates:
        assert candidate.status.value == "feasible"
        total = candidate.metrics["total_throughput_tok_s"]
        assert total == candidate.metrics["output_throughput_tok_s"] * 10.0
        if candidate.objectives is None:
            assert candidate.score == total
        else:
            assert candidate.objectives == {
                "total_throughput_per_gpu": total,
                "throughput": candidate.metrics["output_throughput_tok_s"],
            }


def test_per_user_objective_with_no_tpot_samples_feeds_infeasible_not_observe(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    seen = {}

    def sampler_factory(branch, study_id, objectives=None):
        seen["sampler"] = _FakeSampler(branch, study_id, objectives)
        return seen["sampler"]

    class NoTpotRunner(_FakeRunner):
        def run(self, spec: ReplaySpec) -> ReplayReport:
            self.calls += 1
            self.specs.append(spec)
            return ReplayReport(
                metrics={
                    "completed_requests": 1.0,
                    "num_tpot_samples": 0.0,
                    "output_throughput_tok_s": 256.0,
                    "gpu_hours": 1.0,
                }
            )

    config = _config(candidates_per_round=1).model_copy(update={"goal": OptimizationGoal(target="throughput_per_user")})
    result = Sweeper(
        runner_factory=_FakeRunnerFactory(runner=NoTpotRunner()),
        sampler_factory=sampler_factory,
        show_progress=False,
    ).run(config, top_n=None)

    # Canonical result: typed infeasible with NO_SAMPLES, no candidate produced.
    assert result.candidates
    assert {(c.status.value, c.reason_category.value) for c in result.candidates} == {("infeasible", "no_samples")}
    assert all("throughput_per_user objective has no qualifying samples" in c.reason for c in result.candidates)
    # The sampler must see observe_infeasible, never a fabricated observe() metric.
    assert all(item[0] == "infeasible" for item in seen["sampler"].scored)


def test_pareto_with_per_user_and_no_tpot_samples_feeds_infeasible_not_observe(monkeypatch):
    branch = _branch(_pc())
    _stub(monkeypatch, branch)
    seen = {}

    def sampler_factory(branch, study_id, objectives=None):
        seen["sampler"] = _FakeSampler(branch, study_id, objectives)
        return seen["sampler"]

    class NoTpotRunner(_FakeRunner):
        def run(self, spec: ReplaySpec) -> ReplayReport:
            self.calls += 1
            self.specs.append(spec)
            return ReplayReport(
                metrics={
                    "completed_requests": 1.0,
                    "num_tpot_samples": 0.0,
                    "output_throughput_tok_s": 256.0,
                    "gpu_hours": 1.0,
                }
            )

    # Default Pareto pair is (throughput_per_gpu, throughput_per_user).
    config = _config(candidates_per_round=1).model_copy(update={"goal": OptimizationGoal(target="pareto")})
    result = Sweeper(
        runner_factory=_FakeRunnerFactory(runner=NoTpotRunner()), sampler_factory=sampler_factory, show_progress=False
    ).run(config, top_n=None)

    assert result.candidates
    assert {(c.status.value, c.reason_category.value) for c in result.candidates} == {("infeasible", "no_samples")}
    assert all("throughput_per_user objective has no qualifying samples" in c.reason for c in result.candidates)
    # The per-user member of the Pareto vector is unusable, so no observe() feedback.
    assert all(item[0] == "infeasible" for item in seen["sampler"].scored)


@pytest.mark.parametrize("strict", [False, True])
def test_min_gpus_applies_aiperf_constraints_only_when_strict(monkeypatch, strict):
    shapes = tuple(_pc(tp=gpus, replicas=1) for gpus in (4, 1, 2))
    branch = BranchSpace(
        deployment_mode="agg",
        parallel_configs=shapes,
        supported_backends={shape: frozenset({"trtllm"}) for shape in shapes},
        knob_choices={"backend": ["trtllm"]},
    )
    _stub(monkeypatch, branch)
    seen = {}

    class Sampler(_FakeSampler):
        def __init__(self, branch, study_id, objectives=None, **kwargs):
            super().__init__(branch, study_id, objectives)
            seen["sampler"] = self

        def suggest(self, count):
            return [
                Suggestion(selection=_selection(256), parallel_config=shape, handle=None) for shape in shapes[:count]
            ]

    class Runner(_FakeRunner):
        def run(self, spec):
            # The mean SLA and goodput floor pass; the user TPS p50 constraint fails.
            return ReplayReport(
                metrics={
                    "completed_requests": 10.0,
                    "num_e2e_latency_samples": 10.0,
                    "mean_e2e_latency_ms": 50.0,
                    "goodput_request_throughput_rps": 5.0,
                    "num_tpot_samples": 10.0,
                    "median_output_token_throughput_per_user": 10.0,
                }
            )

    config = SmartSearchConfig(
        search_space=_config().search_space,
        workload={"isl": 1024, "osl": 128, "request_rate": 10, "num_request_ratio": 2},
        sweep={"max_trials": 3, "parallel_evals": 1, "candidates_per_round": 3, "max_eval_seconds": None},
        goal={
            "target": "min_gpus",
            "sla": {"e2e_ms": 100},
            "min_goodput_rps": 5,
            "strict_sla": strict,
            "metric_constraints": [
                {"metric": "output_token_throughput_per_user.p50", "operator": "gte", "threshold": 50}
            ],
        },
    )
    result = Sweeper(runner_factory=_FakeRunnerFactory(Runner()), sampler_factory=Sampler, show_progress=False).run(
        config, top_n=1
    )
    rejected = [item for item in seen["sampler"].scored if isinstance(item, tuple)]
    if strict:
        assert not result.selected_candidates
        assert len(rejected) == 3 and all("output_token_throughput_per_user.p50" in item[1] for item in rejected)
    else:
        assert [candidate.used_gpus for candidate in result.selected_candidates] == [1]
        assert not rejected


@pytest.mark.parametrize(
    ("context", "page_size", "second_capacity", "fits"),
    [
        (512, 16, 128, False),
        (512, 16, 1024, True),
        (90, 64, 100, False),
        (90, 64, 128, True),
        (90, 64, float("inf"), True),
    ],
)
@pytest.mark.parametrize("memory_domain", [0.8, [0.8], [0.8, 0.9]])
def test_cached_score_rechecks_supplied_capacity(
    tmp_path, monkeypatch, context, page_size, second_capacity, fits, memory_domain
):
    from aisim.sweeper.result import ReasonCategory
    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 32,
                "max_position_embeddings": 8192,
            }
        )
    )
    branch = _branch(_pc(tp=1, replicas=1))
    _stub(monkeypatch, branch)
    monkeypatch.setattr(search_mod, "enumerate_branches", lambda *args, **kwargs: [branch])
    config = _config(max_rounds=2, max_trials=2, candidates_per_round=1, max_eval_seconds=None)
    config.search_space.model_name = str(model)
    config.search_space.systems_paths = [str(PACKAGED_SYSTEMS_DIR)]
    config.search_space.backend_version = "1.3.0rc10"
    config.search_space.context_length = context
    config.search_space.agg_gpu_memory_utilization = memory_domain
    config.search_space.agg_max_num_batched_tokens = [8192]
    config.search_space.agg_max_num_seqs = [256]
    config.search_space.agg_block_size = page_size
    config.search_space.agg_num_gpu_blocks = 64
    config.search_space.agg_timing_model = {"type": "fixed", "prefill_ms": 1.0, "decode_ms": 1.0}
    make_selection = _selection
    monkeypatch.setitem(
        globals(),
        "_selection",
        lambda n: {**make_selection(n), "agg_gpu_memory_utilization": 0.8},
    )
    runner = _FakeRunner()
    calls = []

    def capacity(backend, role, shape):
        assert role == "aggregated"
        calls.append(shape)
        return 1024 if not runner.calls else second_capacity

    sampler = _FakeSampler(branch, "capacity")
    result = Sweeper(
        runner_factory=_FakeRunnerFactory(runner),
        sampler_factory=lambda *args, **kwargs: sampler,
        fixed_capacity_resolver=capacity,
        show_progress=False,
    ).run(config, top_n=None)
    assert runner.calls == 1
    assert len(sampler.scored) == 2
    # A 100-token bound on 64-token pages has only 64 usable tokens.
    if not fits:
        assert sampler.scored[1][0] == "infeasible"
        assert result.candidates[-1].reason_category == ReasonCategory.KV_CAPACITY
    else:
        assert sampler.scored[1] == sampler.scored[0]
        assert result.counts.cache_hits == 1
    assert len(calls) >= 2
