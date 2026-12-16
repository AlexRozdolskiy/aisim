# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standard-library launcher for the pinned engine container."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TRTLLM_RUNTIME_VERSION = "1.3.0rc29"


def _serve(command, shutdown_request):
    """Keep signal delivery inside Pyxis, independent of srun's signal policy."""
    with subprocess.Popen(command) as engine:
        while engine.poll() is None:
            if shutdown_request.is_file():
                # rc29 grpc/openengine/server.py:launch_server handles SIGTERM
                # by stopping gRPC and calling llm.shutdown(). Signal only that
                # server, leaving its MPI workers alive for executor shutdown.
                try:
                    engine.terminate()
                except ProcessLookupError:
                    pass  # The server exited between poll and signal delivery.
                break
            time.sleep(0.1)
        # The host's bounded wait retains forced Slurm termination for a stuck
        # server; allow normal shutdown to join the MPI workers here.
        return engine.wait()


def _engine(args):
    # Executed by the allocation's Pyxis step. CUDA enumeration verifies the
    # rank-visible GPUs before MPI starts, including when the job owns more.
    import importlib.metadata

    import torch

    if importlib.metadata.version("tensorrt_llm") != TRTLLM_RUNTIME_VERSION:
        raise RuntimeError(f"pilot requires TensorRT-LLM {TRTLLM_RUNTIME_VERSION}")
    devices = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 2 or any("H200" not in device.name for device in devices):
        raise RuntimeError("TRT-LLM pilot requires exactly two visible H200 GPUs")
    uuids = [str(device.uuid) for device in devices]
    uuids = [uuid if uuid.startswith("GPU-") else f"GPU-{uuid}" for uuid in uuids]
    Path(args.gpus).write_text(json.dumps({"uuids": uuids, "model": [device.name for device in devices]}))
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "tensorrt_llm.commands.serve",
            args.snapshot,
            "--grpc",
            "--grpc-protocol",
            "openengine",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--tp_size",
            "2",
            "--max_batch_size",
            "4",
            "--max_num_tokens",
            "8192",
            "--max_seq_len",
            "40960",
            "--free_gpu_memory_fraction",
            "0.85",
            "--extra_llm_api_options",
            args.options,
        ],
    )


def _parser():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--engine", action="store_true")
    mode.add_argument("--supervise", action="store_true")
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--options", required=True)
    parser.add_argument("--shutdown-request", required=True, type=Path)
    return parser


def _main(argv=None):
    args = _parser().parse_args(argv)
    if args.engine:
        return _engine(args)
    # Keep CUDA enumeration in the child that execs the server. The supervisor
    # must not retain torch or a CUDA context while the serving arm is measured.
    return _serve(
        [
            sys.executable,
            "-P",
            __file__,
            "--engine",
            "--snapshot",
            args.snapshot,
            "--port",
            str(args.port),
            "--gpus",
            args.gpus,
            "--options",
            args.options,
            "--shutdown-request",
            str(args.shutdown_request),
        ],
        args.shutdown_request,
    )


if __name__ == "__main__":
    raise SystemExit(_main())
