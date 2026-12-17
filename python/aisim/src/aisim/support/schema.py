# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declared onboarding inputs; validity does not establish simulation readiness."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from pydantic import (
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from aisim.config.common import PositiveFiniteFloat, PositiveStrictInt, StrictModel, load_yaml
from aisim.fpm_contract import FPM_K8S_DNS_SUBDOMAIN, FPM_K8S_DNS_SUBDOMAIN_MAX_LENGTH, FPM_K8S_LABEL_KEY
from aisim.fpm_profile import FpmModelProfile

AGENTX_REFERENCE_CONTEXT = 256000
CUDAGRAPH_MODES = ("NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
EXTERNAL_SYSTEM_COLLECTION = (
    "Caller-supplied system specs support planning and prediction using existing FPM data. "
    "Use a separately qualified launcher to collect timings for this system."
)


class SupportIdentity(StrictModel):
    model: str
    model_revision: str
    model_kind: Literal["dense", "moe"]
    framework: Literal["vllm"] = "vllm"
    framework_version: str | None = None
    runtime_framework_version: str | None = None
    gpu: str
    interconnect: str
    sm: PositiveStrictInt | None = None
    system_device_name: str | None = None
    tokenizer_revision: str | None = None
    chat_template_revision: str | None = None
    aisimulate_revision: str | None = None

    @field_validator(
        "model",
        "model_revision",
        "framework_version",
        "runtime_framework_version",
        "gpu",
        "interconnect",
        "tokenizer_revision",
        "chat_template_revision",
        "aisimulate_revision",
    )
    @classmethod
    def _nonempty(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value or "\x00" in value:
            raise ValueError("identity values must be nonempty and contain no NUL characters")
        return value

    @field_validator(
        "model_revision", "framework_version", "tokenizer_revision", "chat_template_revision", "aisimulate_revision"
    )
    @classmethod
    def _pinned_revision(cls, value: str | None) -> str | None:
        if value is not None and value.lower() in {"main", "master", "latest", "head"}:
            raise ValueError("declare a pinned revision or version rather than a mutable default")
        return value

    @field_validator("framework_version", "runtime_framework_version")
    @classmethod
    def _version_label(cls, value: str | None) -> str | None:
        if value is not None and (
            value in {".", ".."} or any(c.isspace() for c in value) or any(c in value for c in ("/", "\\", "\x00"))
        ):
            raise ValueError("backend version must be a literal, path-safe version label")
        return value

    @model_serializer(mode="wrap")
    def _preserve_legacy_identity(self, handler):
        values = handler(self)
        if self.runtime_framework_version is None:
            values.pop("runtime_framework_version", None)
        if self.system_device_name is None:
            values.pop("system_device_name", None)
        return values

    @field_validator("system_device_name")
    @classmethod
    def _device_name(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or any(ord(char) < 32 for char in value)):
            raise ValueError("system_device_name must be a nonempty single-line CUDA device name")
        return value.strip() if value is not None else None

    @field_validator("gpu")
    @classmethod
    def _system_name(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
            raise ValueError("gpu must be a packaged system name, not a path")
        return value


class SloSpec(StrictModel):
    ttft_ms: PositiveFiniteFloat = 1000.0
    tpot_ms: PositiveFiniteFloat = 100.0


class WorkloadSpec(StrictModel):
    """One fixed synthetic shape; request_count is not a timing sample count."""

    input_tokens: PositiveStrictInt = 1024
    output_tokens: PositiveStrictInt = 128
    concurrency: PositiveStrictInt = 1
    request_count: PositiveStrictInt = 4
    slo: SloSpec = Field(default_factory=SloSpec)

    @model_validator(mode="after")
    def _request_count(self) -> WorkloadSpec:
        if self.request_count < self.concurrency:
            raise ValueError("request_count must be at least concurrency")
        return self


class SearchProfile(StrictModel):
    tensor_parallel: PositiveStrictInt = 1
    attention_data_parallel: PositiveStrictInt | None = None
    moe_tensor_parallel: PositiveStrictInt | None = None
    moe_expert_parallel: PositiveStrictInt | None = None
    # Historical field location retained for saved requests. This is a runtime
    # limit, independent of the optional synthetic validation workload.
    context_length: PositiveStrictInt = AGENTX_REFERENCE_CONTEXT
    objective: Literal[
        "throughput",
        "throughput_per_gpu",
        "throughput_per_user",
        "goodput",
        "goodput_per_gpu",
        "ttft",
        "e2e_latency",
        "pareto",
    ] = "throughput"
    seed: int = Field(default=42, strict=True, ge=0)

    def parallelism(self, model_kind: Literal["dense", "moe"]) -> dict[str, int]:
        attention_data = self.attention_data_parallel or 1
        moe_expert = self.moe_expert_parallel or 1
        # An omitted MoE TP fills the attention width left by the selected EP.
        default_moe_tensor = max(1, self.tensor_parallel * attention_data // moe_expert)
        return {
            "replicas": 1,
            "tensor": self.tensor_parallel,
            "pipeline": 1,
            "attention_data": attention_data,
            "moe_tensor": self.moe_tensor_parallel or (default_moe_tensor if model_kind == "moe" else 1),
            "moe_expert": moe_expert,
        }


class CollectionSpec(StrictModel):
    """AISim runtime and capture limits for Dynamo's native grid generation."""

    max_num_tokens: PositiveStrictInt | None = None
    max_batch_size: PositiveStrictInt | None = None
    # Missing policy preserves saved requests' explicit-2048 collector behavior.
    # Fresh onboarding sets runtime explicitly at the CLI input boundary.
    prefill_cudagraph_policy: Literal["runtime", "explicit"] = "explicit"
    max_prefill_cudagraph_size: PositiveStrictInt | None = None
    gpu_memory_utilization: float | None = Field(default=None, strict=True, gt=0, le=1, allow_inf_nan=False)
    cudagraph_mode: Literal["NONE", "PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"] | None = None
    cudagraph_capture_sizes: list[PositiveStrictInt] | None = None
    max_cudagraph_capture_size: PositiveStrictInt | None = None
    # Collector power window (--fpm-measure-power). False opts out, for a
    # Dynamo image whose self-benchmark predates the window.
    measure_power: bool = Field(default=True, strict=True)
    # Global warm-up iterations of the collector. Without a value the collector keeps its default. The GLM-5.3-Flash
    # producer runs its own warm-ups, so a collection of that model needs 0.
    warmup_iterations: int | None = Field(default=None, strict=True, ge=0)

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        values = handler(self)
        # Preserve old request hashes and generated-plan verification. An
        # explicitly reviewed policy is always serialized, including explicit.
        if "prefill_cudagraph_policy" not in self.model_fields_set:
            values.pop("prefill_cudagraph_policy", None)
        if self.measure_power:
            values.pop("measure_power", None)
        for name in ("cudagraph_mode", "cudagraph_capture_sizes", "max_cudagraph_capture_size", "warmup_iterations"):
            if getattr(self, name) is None:
                values.pop(name, None)
        return values

    @model_validator(mode="after")
    def _capture_policy(self) -> CollectionSpec:
        if self.prefill_cudagraph_policy == "runtime" and self.max_prefill_cudagraph_size is not None:
            raise ValueError("runtime prefill_cudagraph_policy rejects max_prefill_cudagraph_size; use explicit")
        sizes = self.cudagraph_capture_sizes
        if sizes is not None:
            if not sizes or sizes != sorted(set(sizes)):
                raise ValueError("cudagraph_capture_sizes must be a nonempty, increasing list of distinct sizes")
            if self.max_cudagraph_capture_size is not None and sizes[-1] != self.max_cudagraph_capture_size:
                raise ValueError("max_cudagraph_capture_size must equal the largest cudagraph_capture_sizes value")
        if self.cudagraph_mode == "NONE" and (
            sizes is not None
            or self.max_cudagraph_capture_size is not None
            or self.prefill_cudagraph_policy == "explicit"
        ):
            raise ValueError("cudagraph_mode=NONE rejects CUDA graph capture settings")
        if (sizes is not None or self.max_cudagraph_capture_size is not None) and (
            self.prefill_cudagraph_policy == "explicit" or self.max_prefill_cudagraph_size is not None
        ):
            raise ValueError("generic CUDA graph capture settings require prefill_cudagraph_policy=runtime")
        return self

    @property
    def memory_fraction(self) -> float:
        """vLLM's fraction of total GPU memory, shared with simulation admission."""
        return self.gpu_memory_utilization if self.gpu_memory_utilization is not None else 0.9

    @field_validator("max_num_tokens")
    @classmethod
    def _collector_token_minimum(cls, value: int | None) -> int | None:
        if value is not None and value < 2:
            raise ValueError("FPM collection requires max_num_tokens >= 2")
        return value


_DNS_LABEL = r"[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?"
_DNS_SUBDOMAIN = rf"{_DNS_LABEL}(?:\.{_DNS_LABEL})*"


class FPMDeployment(StrictModel):
    """Deployment-only inputs included in the collector's frozen-plan identity."""

    model_config = ConfigDict(hide_input_in_errors=True)

    executor: Literal["kubernetes", "slurm"] = "kubernetes"
    dynamo_version: str | None = None
    image: str | None = Field(default=None, pattern=r"^[^\s\x00]+$")
    container_mount: list[str] = Field(default_factory=list)
    extra_env: list[dict[str, str]] | None = None
    cpus_per_task: int | None = Field(default=None, strict=True, gt=0)
    cpu_bind: Literal["cores", "none"] | None = None
    namespace: str | None = Field(default=None, pattern=rf"^{_DNS_LABEL}$")
    model_cache: str | None = None
    transport: Literal["nvlink", "ib", "efa"] | None = None
    image_pull_secret: str | None = Field(default=None, pattern=rf"^{_DNS_SUBDOMAIN}$", max_length=253)
    # ResourceClaimTemplate of an existing ComputeDomain for multi-node MNNVL workers; omitted keeps the
    # ComputeDomain that the generated manifest owns.
    compute_domain_claim_template: str | None = Field(
        default=None, pattern=rf"^{FPM_K8S_DNS_SUBDOMAIN}$", max_length=FPM_K8S_DNS_SUBDOMAIN_MAX_LENGTH
    )
    # Node label key of the NVLink clique that every pod of a multi-node MNNVL worker must share.
    nvlink_clique_label: str | None = Field(default=None, pattern=rf"^{FPM_K8S_LABEL_KEY}$")

    @field_validator("nvlink_clique_label")
    @classmethod
    def _clique_label_prefix(cls, value: str | None) -> str | None:
        if value is not None and len(value.rpartition("/")[0]) > FPM_K8S_DNS_SUBDOMAIN_MAX_LENGTH:
            raise ValueError(f"Kubernetes label prefix must be at most {FPM_K8S_DNS_SUBDOMAIN_MAX_LENGTH} characters")
        return value

    @field_validator("extra_env")
    @classmethod
    def _environment(cls, values: list[dict[str, str]] | None) -> list[dict[str, str]] | None:
        names = set()
        for item in values or ():
            if item.get("name") == "PYTHONHOME":
                raise ValueError("extra_env does not support PYTHONHOME; use the image's Python prefix")
            if (
                set(item) not in ({"name", "value"}, {"name", "value_from_env", "value_sha256"})
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item["name"])
                or "\x00" in item.get("value", "")
                or item["name"] in names
            ):
                raise ValueError(
                    "extra_env requires unique environment names and entries of the form "
                    "{name, value} or {name, value_from_env, value_sha256}"
                )
            names.add(item["name"])
        if values:
            from collector.fpm_forward.config import archive_generator_overrides

            archive_generator_overrides({"K8sConfig": {"extra_env": values}})
        return values

    @model_validator(mode="after")
    def _executor_options(self) -> FPMDeployment:
        if self.executor == "slurm":
            incompatible = [
                "--" + name.replace("_", "-")
                for name in (
                    "namespace",
                    "model_cache",
                    "image_pull_secret",
                    "compute_domain_claim_template",
                    "nvlink_clique_label",
                )
                if getattr(self, name) is not None
            ]
            if incompatible:
                raise ValueError("--executor slurm rejects Kubernetes options: " + ", ".join(incompatible))
            if self.image is None:
                raise ValueError("--executor slurm requires --image for the Pyxis container")
        elif self.container_mount:
            raise ValueError("--container-mount requires --executor slurm; use --model-cache for Kubernetes")
        elif self.cpus_per_task is not None or self.cpu_bind is not None:
            raise ValueError("--cpus-per-task and --cpu-bind require --executor slurm")
        return self

    @field_validator("container_mount")
    @classmethod
    def _container_mounts(cls, values: list[str]) -> list[str]:
        if any(
            not value.strip() or any(ord(char) < 32 or ord(char) == 127 or char == "," for char in value)
            for value in values
        ):
            raise ValueError("container mounts must be nonempty and contain no control characters or commas")
        return values

    @field_validator("dynamo_version")
    @classmethod
    def _release_version(cls, value: str | None) -> str | None:
        if value is not None and (not value.strip() or "\x00" in value):
            raise ValueError("dynamo_version must be nonempty metadata without NUL characters")
        return value

    @field_validator("model_cache")
    @classmethod
    def _model_cache(cls, value: str | None) -> str | None:
        if value is None:
            return None
        parts = value.split(":")
        if len(parts) > 3 or len(parts[0]) > 253 or not re.fullmatch(_DNS_SUBDOMAIN, parts[0]):
            raise ValueError("model_cache must be NAME[:MOUNT[:SUBPATH]] with a valid PVC name")
        if len(parts) > 1 and parts[1] and not PurePosixPath(parts[1]).is_absolute():
            raise ValueError("model_cache MOUNT must be an absolute container path")
        if "\x00" in value or "\n" in value or "\r" in value:
            raise ValueError("model_cache must contain no NUL characters or newlines")
        return value


def normalize_system_spec(system_spec: str, identity: SupportIdentity) -> dict[str, Any]:
    """Share hardware defaults and identity checks between probes and accepted requests."""
    from aisim_core.sdk.system_spec import parse_system_spec_yaml

    try:
        spec = parse_system_spec_yaml(system_spec)
        json.dumps(spec, allow_nan=False, sort_keys=True)
    except (yaml.YAMLError, TypeError, ValueError) as exc:
        raise ValueError("system_spec must contain a finite system YAML mapping") from exc
    if not isinstance(spec, dict) or any(not isinstance(spec.get(key), dict) for key in ("gpu", "node")):
        raise ValueError("system_spec requires gpu and node mappings")
    data_dir = f"data/{identity.gpu}"
    if spec.setdefault("data_dir", data_dir) != data_dir:
        raise ValueError(f"system_spec.data_dir must be {data_dir}")
    for section, key in (("gpu", "sm_version"), ("gpu", "mem_capacity"), ("node", "num_gpus_per_node")):
        value = spec[section].get(key)
        if type(value) is not int or value < 1:
            raise ValueError(f"system_spec.{section}.{key} must be a positive integer")
    sm = spec["gpu"]["sm_version"]
    if identity.sm is not None and identity.sm != sm:
        raise ValueError("--sm differs from system_spec.gpu.sm_version")
    return spec


class SupportRequest(StrictModel):
    # Keep serialized requests and their acceptance/context hashes stable.
    schema_version: Literal["aisimulate-support-request/v2"] = "aisimulate-support-request/v2"
    identity: SupportIdentity
    workload: WorkloadSpec = Field(default_factory=WorkloadSpec)
    search: SearchProfile = Field(default_factory=SearchProfile)
    collection: CollectionSpec = Field(default_factory=CollectionSpec)
    fpm_profile: FpmModelProfile | None = None
    # Store normalized YAML to preserve numeric YAML keys such as misc.nccl_mem TP sizes.
    system_spec: str | None = None
    worker_type: Literal["aggregated", "prefill", "decode"] | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        values = handler(self)
        if self.worker_type is None:
            values.pop("worker_type", None)
        if self.system_spec is None:
            values.pop("system_spec", None)
        return values

    @model_validator(mode="after")
    def _validate_system_spec(self) -> SupportRequest:
        if self.system_spec is None:
            if self.identity.system_device_name is not None:
                raise ValueError("--system-device-name requires --system-spec")
            return self
        if self.identity.framework_version is None:
            raise ValueError("--system-spec requires --framework-version for the existing FPM data")
        spec = normalize_system_spec(self.system_spec, self.identity)
        self.system_spec = yaml.safe_dump(spec, sort_keys=True)
        self.identity = self.identity.model_copy(update={"sm": spec["gpu"]["sm_version"]})
        return self

    @property
    def collection_phases(self) -> tuple[str, ...]:
        return (self.worker_type,) if self.worker_type in {"prefill", "decode"} else ("prefill", "decode")

    @model_validator(mode="before")
    @classmethod
    def _legacy_allocation(cls, values: Any) -> Any:
        if isinstance(values, Mapping):
            identity = values.get("identity")
            supplied_profile = values.get("fpm_profile")
            if isinstance(identity, Mapping) and identity.get("framework_version") is None and supplied_profile:
                profile = FpmModelProfile.model_validate(supplied_profile)
                versions = {
                    dep.backend_version
                    for dep in profile.deployments
                    if dep.system == identity.get("gpu")
                    and dep.backend == identity.get("framework", "vllm")
                    and dep.backend_version is not None
                }
                if len(versions) > 1:
                    raise ValueError("select --framework-version for a profile with multiple backend version labels")
                if versions:
                    values = {**values, "identity": {**identity, "framework_version": next(iter(versions))}}
            obsolete = []
            for section, fields in (
                ("identity", ("gpu_count", "node_count", "gpus_per_node")),
                ("search", ("max_candidates",)),
            ):
                fields_in_request = values.get(section)
                if isinstance(fields_in_request, Mapping):
                    obsolete.extend(f"{section}.{name}" for name in fields if name in fields_in_request)
            if obsolete:
                raise ValueError(
                    "Legacy onboarding fields are no longer supported: " + ", ".join(obsolete) + ". "
                    "Copy the request, remove these fields, and regenerate the plan in a new output directory. "
                    "Set deployment replicas and GPU budgets in ordinary predict/recommend configs."
                )
            if values.get("schema_version") == "aisimulate-support-request/v1":
                search = values.get("search", {})
                values = {**values, "schema_version": "aisimulate-support-request/v2"}
                if isinstance(search, Mapping):
                    search = dict(search)
                    search.setdefault("context_length", 16384)
                    values["search"] = search
            # Preserve explicit legacy limits and profile resource bounds. Do
            # not infer collection limits from a saved validation workload.
            profile = values.get("fpm_profile")
            search = values.get("search", {})
            if profile is not None and isinstance(search, Mapping) and "context_length" not in search:
                context = (
                    profile.get("context_length")
                    if isinstance(profile, Mapping)
                    else getattr(profile, "context_length", None)
                )
                if type(context) is int and context > 0:
                    values = {**values, "search": {**search, "context_length": min(context, AGENTX_REFERENCE_CONTEXT)}}
        return values

    def parallelism(self) -> dict[str, int]:
        return self.search.parallelism(self.identity.model_kind)

    @property
    def worker_gpus(self) -> int:
        """Minimum GPUs required for the selected collection worker, not available capacity."""
        parallel = self.parallelism()
        return parallel["tensor"] * parallel["attention_data"]

    @property
    def parallel_preset(self) -> str:
        parallel = self.parallelism()
        if self.identity.model_kind == "dense":
            return "tp"
        if parallel["attention_data"] > 1:
            return "dep" if parallel["tensor"] == 1 else "tdep"
        return "tep" if parallel["moe_expert"] > 1 else "pure_tp"

    def profile_deployment(self):
        if self.fpm_profile is None:
            return None
        parallel = self.parallelism()
        return self.fpm_profile.select(
            model=self.identity.model,
            system=self.identity.gpu,
            backend=self.identity.framework,
            backend_version=self.identity.framework_version,
            tp_size=parallel["tensor"],
            pp_size=parallel["pipeline"],
            attention_dp_size=parallel["attention_data"],
            moe_tp_size=parallel["moe_tensor"],
            moe_ep_size=parallel["moe_expert"],
            worker_type=self.worker_type or "aggregated",
        )

    def scheduler_limits(self) -> dict[str, int]:
        """Rank-local limits shared by generated configs and collection bounds."""
        deployment = self.profile_deployment()
        limits = {
            "max_batched_tokens": self.collection.max_num_tokens
            or (deployment.resources.max_num_tokens if deployment is not None else 8192),
            "max_sequences": self.collection.max_batch_size
            or (deployment.resources.max_batch_size if deployment is not None else 256),
        }
        if limits["max_batched_tokens"] < limits["max_sequences"]:
            raise ValueError(
                f"resolved collection max_num_tokens ({limits['max_batched_tokens']}) must be at least "
                f"max_batch_size ({limits['max_sequences']}); edit the collection or profile bounds"
            )
        return limits

    def collection_settings(self) -> dict[str, Any]:
        """Resolved runtime inputs and the source of each proposed bound."""
        scheduler = self.scheduler_limits()
        profile = self.fpm_profile is not None
        settings: dict[str, Any] = {
            "context_length": self.search.context_length,
            **scheduler,
            "max_prefill_cudagraph_size": self.collection.max_prefill_cudagraph_size or 2048,
            "sources": {
                "context_length": (
                    "reviewed runtime limit; model/profile context capped at the 256000-token AgentX reference "
                    "unless explicitly overridden"
                ),
                "max_batched_tokens": "user collection override"
                if self.collection.max_num_tokens is not None
                else "reviewed profile resource bound"
                if profile
                else "initial vLLM collection policy (8192); review for the target runtime",
                "max_sequences": "user collection override"
                if self.collection.max_batch_size is not None
                else "reviewed profile resource bound"
                if profile
                else "initial vLLM collection policy (256); independent of validation concurrency",
                "max_prefill_cudagraph_size": "user collection override"
                if self.collection.max_prefill_cudagraph_size is not None
                else "collector default (2048); review against the target runtime CUDA graph configuration",
            },
        }
        for name in ("cudagraph_mode", "cudagraph_capture_sizes", "max_cudagraph_capture_size"):
            value = getattr(self.collection, name)
            if value is not None:
                settings[name] = value
                settings["sources"][name] = "reviewed serving configuration for this worker role"
        if "prefill_cudagraph_policy" in self.collection.model_fields_set:
            policy = self.collection.prefill_cudagraph_policy
            settings["prefill_cudagraph_policy"] = policy
            settings["sources"]["prefill_cudagraph_policy"] = (
                "reviewed runtime selection; CUDA graph sizes resolve in the initialized vLLM engine"
                if policy == "runtime"
                else "reviewed explicit capture override; match the intended serving configuration"
            )
            if policy == "runtime":
                settings["max_prefill_cudagraph_size"] = None
                settings["sources"]["max_prefill_cudagraph_size"] = (
                    "deferred to the pinned runtime; onboarding does not prescribe CUDA graph sizes"
                )
        if self.collection.gpu_memory_utilization is not None:
            settings["gpu_memory_utilization"] = self.collection.gpu_memory_utilization
            settings["sources"]["gpu_memory_utilization"] = (
                "reviewed fraction of total GPU memory; initial policy is 0.90; runtime fit remains unverified"
            )
        deployment = self.profile_deployment()
        runtime = deployment.resources.runtime_memory if deployment is not None else None
        if runtime is not None:
            settings["sources"]["context_length"] = (
                f"reviewed context within the observed runtime memory limit of {runtime.max_model_len} tokens"
            )
            settings["sources"]["gpu_memory_utilization"] = (
                f"recorded runtime memory fraction {runtime.gpu_memory_utilization}; reused without scaling capacity"
            )
        return settings

    @model_validator(mode="after")
    def _shape(self) -> SupportRequest:
        if self.worker_type is None and any(
            getattr(self.collection, name) is not None
            for name in ("cudagraph_mode", "cudagraph_capture_sizes", "max_cudagraph_capture_size")
        ):
            raise ValueError("generic CUDA graph settings require an explicit worker_type")
        parallel = self.parallelism()
        tp, dp, mtp, ep = (parallel[name] for name in ("tensor", "attention_data", "moe_tensor", "moe_expert"))
        if self.identity.model_kind == "dense":
            valid = dp == mtp == ep == 1
        else:
            # Attention TP x DP with MoE EP across every rank (TDEP) generalizes DEP and TEP. vLLM does not combine
            # MoE TP with EP, and attention DP with MoE TP remains outside the guided route.
            valid = (dp == 1 and mtp == tp and ep == 1) or (mtp == 1 and ep == tp * dp)
        if not valid:
            raise ValueError(
                "onboarding requires a complete TP, DEP, TEP or TDEP (attention TP x DP with MoE EP = TP * DP) "
                "topology; set the attention and MoE sizes"
            )
        if self.workload.input_tokens + self.workload.output_tokens > self.search.context_length:
            raise ValueError("search.context_length must cover the input and output tokens")
        if self.fpm_profile is not None:
            deployment = self.profile_deployment()
            # Onboarding sizes caches and plans recommendation searches; these
            # layouts support a concrete prediction or timing queries only.
            if deployment.resources.cache_layout in ("mamba_align", "unmodeled"):
                raise ValueError(f"onboarding does not support {deployment.resources.cache_layout} FPM caches")
            if self.worker_type is not None and deployment.worker_type != self.worker_type:
                raise ValueError(
                    "an explicit worker_type requires a matching role-tagged FPM deployment; "
                    "do not relabel a legacy shared profile as independent role evidence"
                )
            scheduler = self.scheduler_limits()
            deployment.resources.validate_envelope(
                max_num_tokens=scheduler["max_batched_tokens"], max_batch_size=scheduler["max_sequences"]
            )
            if self.identity.model_revision != self.fpm_profile.model_revision:
                raise ValueError("identity.model_revision must match fpm_profile.model_revision")
            if (self.fpm_profile.num_experts > 0) != (self.identity.model_kind == "moe"):
                raise ValueError("identity.model_kind must match fpm_profile.num_experts")
            if self.search.context_length > self.fpm_profile.context_length:
                raise ValueError("search.context_length exceeds fpm_profile.context_length")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> SupportRequest:
        return cls.model_validate(load_yaml(path))
