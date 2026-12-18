# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import importlib.util
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

# Real collector modules, imported before the stubs below replace collector.helper.
import collector.case_generator
import collector.op_plans  # noqa: F401
import pytest
from tests.unit.collector._real_torch import real_torch

pytestmark = pytest.mark.unit

COLLECTOR_ROOT = Path(__file__).resolve().parents[4] / "collector"


@pytest.mark.parametrize("initial_torch", ["missing", "mock", "unavailable"])
def test_collection_preserves_later_collector_imports(initial_torch):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from unittest.mock import MagicMock

if sys.argv[1] == "mock":
    previous = MagicMock()
    sys.modules["torch"] = previous
elif sys.argv[1] == "unavailable":
    sys.modules["torch"] = None

import tests.unit.collector.vllm.test_xpu_moe_worker
import collector.collect

if sys.argv[1] == "mock":
    assert sys.modules["torch"] is previous
elif sys.argv[1] == "unavailable":
    assert collector.collect.torch is None
elif collector.collect.torch is not None:
    import torch
    assert torch.arange(3).sum().item() == 3
""",
            initial_torch,
        ],
        cwd=COLLECTOR_ROOT.parent,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _noop(*_args, **_kwargs):
    return None


def _stub_module(monkeypatch, name: str, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.fixture(params=["stub", "real"])
def worker_torch(request, monkeypatch):
    """Always exercise the sweep, and repeat with real CPU tensors where available."""
    if request.param == "stub":
        torch = MagicMock()
        torch.OutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
        torch.xpu.is_available.return_value = False
        torch.topk.return_value = (MagicMock(), MagicMock())
        monkeypatch.setitem(sys.modules, "torch.nn", torch.nn)
        monkeypatch.setitem(sys.modules, "torch.nn.functional", torch.nn.functional)
    else:
        # Resolve only at execution so a missing optional wheel cannot skip test discovery.
        with real_torch() as torch:
            pass
        # Keep the first real import registered to avoid initializing PyTorch twice.
        # An inherited mock is restored by monkeypatch after this test.
        sys.modules.setdefault("torch", torch)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def _load_moe_worker(monkeypatch, torch, timings, logged):
    """Run the real sweep with stand-ins for the XPU kernel, timing and logging."""
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.layers.fused_moe"):
        _stub_module(monkeypatch, name)
    _stub_module(
        monkeypatch,
        "vllm.model_executor.layers.fused_moe.layer",
        determine_expert_map=lambda ep_size, _rank, num_experts: (num_experts // ep_size, None),
    )
    _stub_module(monkeypatch, "vllm.version", __version__="0.28.0")

    @contextlib.contextmanager
    def benchmark_with_power(**_kwargs):
        timing = timings.pop(0)
        if isinstance(timing, BaseException):
            raise timing
        yield {"latency_ms": timing, "power_stats": None, "used_cuda_graph": False}

    _stub_module(
        monkeypatch,
        "collector.helper",
        balanced_logits=lambda num_tokens, num_experts, _topk: torch.randn(num_tokens, num_experts),
        benchmark_with_power=benchmark_with_power,
        get_device_module=lambda: types.SimpleNamespace(
            set_device=_noop, empty_cache=_noop, get_device_name=lambda: "Intel(R) Arc(TM) Pro B60 Graphics"
        ),
        log_perf=lambda **kwargs: logged.append(kwargs["item_list"][0]),
        power_law_logits_v3=_noop,
        xpu_graph_measure_enabled=lambda: False,
    )
    module_name = "collector.vllm.collect_moe_xpu"
    spec = importlib.util.spec_from_file_location(module_name, COLLECTOR_ROOT / "vllm" / "collect_moe_xpu.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    # The XPU fused MoE kernel exists only on an XPU host; the sweep logic under test does not need it.
    monkeypatch.setattr(module, "XpuFusedMoe", lambda **_kwargs: types.SimpleNamespace(apply=_noop), raising=False)
    monkeypatch.setattr(module, "resolve_moe_activation", lambda _model_name: "silu")
    return module


def test_an_oom_at_a_later_token_count_fails_the_case_and_keeps_earlier_rows(monkeypatch, worker_torch):
    # The worker records a raised task as failed (test_parallel_run.py::test_oom_records_once_and_restarts_worker).
    oom = worker_torch.OutOfMemoryError("XPU out of memory")
    logged = []
    worker = _load_moe_worker(monkeypatch, worker_torch, timings=[0.5, oom], logged=logged)
    with pytest.raises(worker_torch.OutOfMemoryError, match="XPU out of memory"):
        worker.run_moe_torch(
            "bfloat16",
            (1, 2, 4),
            64,
            32,
            2,
            8,
            1,
            1,
            "Qwen/Qwen3-30B-A3B",
            "balanced",
            0.0,
            perf_filename="moe_perf.txt",
            device="cpu",
        )
    assert [row["num_tokens"] for row in logged] == [1]
    assert logged[0]["distribution"] == "balanced"
