# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure native Weka replays through AISim's supervised wave scheduler."""

import hashlib
import json
import os
import sys
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch


def evaluate(spec):
    from aisim import resources
    from aisim.sweeper.search import _worker_eval

    with patch.object(resources.ijson, "parse", wraps=resources.ijson.parse) as parse:
        result = _worker_eval(spec)
    if result.outcome != "replayed":
        raise RuntimeError(result.reason)
    report = result.metadata["native_report"]
    for key in ("wall_time_ms", "processed_tokens_per_s", "processed_output_tokens_per_s"):
        report.pop(key)
    assert report["completed_requests"] > 0
    normalized = json.dumps(report, sort_keys=True).replace(os.environ["BENCHMARK_CHECKOUT"], "<checkout>")
    return {
        "lanes": spec.workload["agentic_lanes"],
        "requests": report["completed_requests"],
        "tokens": report["total_output_tokens"],
        "scan_count": parse.call_count,
        "report_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
    }


def replay(trace, checkout, variant):
    import yaml

    from aisim import _runtime, resources
    from aisim.compiler import prediction_to_replay_spec
    from aisim.config import CorePredictionConfig
    from aisim.config.common import ResourceConfig
    from aisim.resource_scheduler import WavePool, evaluate_waves
    from aisim.runner import EngineReplayRunnerFactory
    from aisim.sweeper.replay import ReplayOutputRequirements
    from aisim.sweeper.search import _init_worker

    assert Path(resources.__file__).is_relative_to(checkout), resources.__file__
    os.environ["BENCHMARK_CHECKOUT"] = str(checkout)
    config = yaml.safe_load((checkout / "benchmarks/evidence/weka-worker-reuse/kimi-k3.yaml").read_text())
    for key in ("optimization", "optimizer", "execution"):
        config.pop(key)
    config["engine"]["backend_version"] = "0.32.0"
    worker = config["engine"]["workers"]["aggregated"]
    worker["parallelism"].pop("preset")
    worker["scheduler"] = {"max_batched_tokens": 8192, "max_sequences": 128}
    worker["kv_cache"]["state_cache"] = {}
    config["traffic"]["source"]["paths"] = [str(trace.resolve())]
    specs = []
    for lanes in (4, 6, 8, 10, 12, 14):
        config["traffic"]["load"]["agentic_lanes"] = lanes
        specs.append(prediction_to_replay_spec(CorePredictionConfig.model_validate(config)))
    engine = EngineReplayRunnerFactory(determinism="canonical_v1", trace_graph_cache=True)
    factory = resources.GuardedRunnerFactory(engine, "engine", ResourceConfig(memory_limit_gb=12, cpu_limit=2))
    opts = ReplayOutputRequirements(include_raw_report=True)
    pool = WavePool()
    with patch.object(resources.ijson, "parse", wraps=resources.ijson.parse) as parse:
        start = time.perf_counter()
        try:
            results = dict(
                evaluate_waves(
                    specs,
                    factory=factory,
                    initializer=partial(_init_worker, output_requirements=opts),
                    evaluate=evaluate,
                    workers=2,
                    timeout=120,
                    pool_state=pool,
                )
            )
        finally:
            pool.close()
        elapsed = time.perf_counter() - start
    print(
        json.dumps(
            {
                "trace": trace.name,
                "checkout": variant,
                "wall_s": elapsed,
                "coordinator_scans": parse.call_count,
                "native_sha256": hashlib.sha256(Path(_runtime.__file__).read_bytes()).hexdigest(),
                "results": [results[i] for i in range(len(specs))],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        replay(Path(sys.argv[2]), Path(sys.argv[3]).resolve(), sys.argv[4])
    else:
        from aisim.config.common import ResourceConfig
        from aisim.supervision import run_process

        outcome = run_process(
            [sys.executable, __file__, "worker", *sys.argv[2:]],
            policy=ResourceConfig(memory_limit_gb=12, cpu_limit=2),
            timeout=480,
        )
        if outcome["status"] != "completed":
            raise RuntimeError(outcome)
        print(
            json.dumps({"supervisor": outcome["status"], "peak_observed_rss_bytes": outcome["peak_observed_rss_bytes"]})
        )
