# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only worker hooks; the audited API contract is in fpm_memory_observer."""

import logging

from fpm_memory_observer import compilation_config, observe, observe_cpu, observe_execution

try:
    from vllm.distributed import get_pp_group, get_tp_group
    from vllm.v1.worker.gpu_worker import Worker
except ImportError as error:
    # Already imported above; the version tuples are needed only for this message.
    from fpm_memory_observer import EXECUTION_SUPPORTED_VERSIONS, MEMORY_SUPPORTED_VERSIONS

    raise RuntimeError(
        "FPM observation requires a compatible vLLM V1 GPU-worker image; "
        f"execution observation supports vLLM {'/'.join(EXECUTION_SUPPORTED_VERSIONS)}, "
        f"memory supports {'/'.join(MEMORY_SUPPORTED_VERSIONS)}"
    ) from error


class FpmExecutionWorker(Worker):
    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        parallel = self.vllm_config.parallel_config
        dp_rank = getattr(parallel, "data_parallel_index", None)
        if dp_rank is None:
            dp_rank = parallel.data_parallel_rank
        observe_cpu(
            "worker", dp_rank=dp_rank, tp_rank=get_tp_group().rank_in_group, pp_rank=get_pp_group().rank_in_group
        )
        observe_execution(
            self, dp_rank=dp_rank, tp_rank=get_tp_group().rank_in_group, pp_rank=get_pp_group().rank_in_group
        )
        return result


class FpmResourceWorker(FpmExecutionWorker):
    def determine_available_memory(self):
        # vLLM 0.27.0 profiles a minimal cache and resolves graph mode here,
        # before initialize_from_config. Retain the first snapshot on repeats.
        if not hasattr(self, "_fpm_initial_compilation_config"):
            try:
                self._fpm_initial_compilation_config = compilation_config(self.vllm_config)
            except (AttributeError, TypeError) as error:
                self._fpm_initial_compilation_config = None
                logging.getLogger(__name__).warning("FPM initial graph configuration is unavailable: %s", error)
        result = super().determine_available_memory()
        self._fpm_available_cache_bytes = result
        return result

    def initialize_from_config(self, kv_cache_config):
        result = super().initialize_from_config(kv_cache_config)
        self._fpm_cache_initialized = True
        return result

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        # vLLM 0.35.0 gpu_worker.py:1298-1316 reports the measured limit here.
        # engine/core.py:408-422 commits the minimum across ranks in a later RPC.
        self._fpm_measured_blocks = getattr(result, "num_kv_blocks", None)
        if self._fpm_measured_blocks is None:
            self._observe_memory()
        return result

    def extend_kv_cache(self, num_blocks):
        result = super().extend_kv_cache(num_blocks)
        self._observe_memory()
        return result

    def _observe_memory(self):
        parallel = self.vllm_config.parallel_config
        dp_rank = getattr(parallel, "data_parallel_index", None)
        if dp_rank is None:
            dp_rank = parallel.data_parallel_rank
        observe(
            "worker", self, dp_rank=dp_rank, tp_rank=get_tp_group().rank_in_group, pp_rank=get_pp_group().rank_in_group
        )
