# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM 0.35.0 adapter; source mapping and limitations are in vllm-0.35.0.md."""

from dynamo.vllm.instrumented_scheduler import InstrumentedScheduler
from vllm.v1.worker.gpu_worker import Worker

from .hooks import SchedulerObservation, WorkerObservation


class ObservedWorker(WorkerObservation, Worker):
    observation_version = "0.35.0"

    def compile_or_warm_up_model(self):
        if self.vllm_config.cache_config.enable_extensible_kv_cache:
            raise ValueError("vLLM 0.35.0 grouped probe requires --no-enable-extensible-kv-cache")
        return super().compile_or_warm_up_model()


class ObservedInstrumentedScheduler(SchedulerObservation, InstrumentedScheduler):
    observation_version = "0.35.0"
