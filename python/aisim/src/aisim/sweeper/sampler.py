# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vizier-backed sampler over a :class:`aisim.sweeper.search_space.BranchSpace`.

One Vizier study per branch (per the design). The study's parameters are:

- structured parallel features projected onto the branch's KV-feasible config
  pool.
- a continuous ``kv_load_ratio`` when a Pareto workload supplies a range.
- one parameter per multi-choice searchable knob (categorical for string choices
  and discrete for numeric choices). Adapter parameters are already namespaced
  when they reach the sampler. Single-choice knobs are injected as constants
  rather than Vizier parameters.

``suggest`` decodes each trial into a ``selection`` dict (the shape
:func:`aisim.sweeper.sample.unroll_sample` consumes) plus the chosen parallel-config
object; ``observe`` reports the (higher-is-better) score back to Vizier.

The sampler is swappable behind the :class:`BranchSampler` Protocol so another
optimizer can replace Vizier without touching orchestration.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from bisect import bisect_left
from collections import deque
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass, field, replace
from itertools import product
from numbers import Real
from typing import Any, Protocol

from ._quiet import configure_vizier_runtime
from .afd_parallel import AFDTopology
from .parallel_enum import DisaggParallelConfig, ReplicaParallelConfig
from .parallel_projection import (
    InfeasibleParallelSelection,
    ParallelConfigProjector,
    ParallelProjection,
)
from .replay import canonical_json
from .search_space import (
    MAX_DISCRETE_SCHEDULER_VALUES,
    BranchSpace,
    IntegerRangeUnion,
    matches_parallel_domains,
    prefill_interval_arms,
)

_CONSTANT_PARAM = "_sweeper_constant"
_METRIC = "objective"
_SWEEPER_VIZIER_ALGO_ENV = "AISIM_SWEEPER_VIZIER_ALGO"
_LEGACY_SWEEPER_VIZIER_ALGO_ENV = "AISIMULATE_SWEEPER_VIZIER_ALGO"
_LEGACY_SPICA_VIZIER_ALGO_ENV = "SPICA_VIZIER_ALGO"


class InvalidSuggestionError(RuntimeError):
    """The optimizer returned missing or non-finite search parameters."""


def _validate_vizier_parameters(params: dict[str, Any], required: frozenset[str]) -> None:
    # Vizier drops non-finite coordinates during conversion, so check missing
    # parameters as well as NaN/inf before decoding or parallel projection.
    missing = sorted(required - params.keys())
    nonfinite = sorted(name for name, value in params.items() if isinstance(value, Real) and not math.isfinite(value))
    if missing or nonfinite:
        details = []
        if missing:
            details.append(f"missing parameters: {', '.join(missing)}")
        if nonfinite:
            details.append(f"non-finite parameters: {', '.join(nonfinite)}")
        raise InvalidSuggestionError(
            f"Vizier returned an invalid suggestion ({'; '.join(details)}); the optimizer may be numerically unstable"
        )


def _vizier_algorithm() -> str:
    """Resolve the experimental Vizier override with legacy compatibility."""
    if _SWEEPER_VIZIER_ALGO_ENV in os.environ:
        return os.environ[_SWEEPER_VIZIER_ALGO_ENV]
    return os.environ.get(_LEGACY_SWEEPER_VIZIER_ALGO_ENV, os.environ.get(_LEGACY_SPICA_VIZIER_ALGO_ENV, "DEFAULT"))


@dataclass
class Suggestion:
    """One sampled candidate: the unroll selection + chosen parallel config,
    plus an opaque handle the sampler uses to report the score."""

    selection: dict[str, Any]
    parallel_config: ReplicaParallelConfig | DisaggParallelConfig | AFDTopology
    handle: Any = field(repr=False)
    projection: ParallelProjection | None = field(default=None, repr=False)
    infeasible_reason: str | None = None


def _project_parallel(
    projector: ParallelConfigProjector,
    params: dict[str, Any],
    backend: str,
) -> tuple[
    ReplicaParallelConfig | DisaggParallelConfig | AFDTopology,
    ParallelProjection | None,
    str | None,
]:
    """Project a suggestion while preserving infeasible samples for ask/tell."""

    try:
        projection = projector.project(params, backend)
        return projection.config, projection, None
    except InfeasibleParallelSelection as exc:
        fallback = next(
            (
                config
                for config in projector.branch.parallel_configs
                if backend in projector.branch.supported_backends.get(config, frozenset())
            ),
            None,
        )
        if fallback is None:
            raise
        return fallback, None, str(exc)


class BranchSampler(Protocol):
    """Stateful optimizer over one branch (swappable: Vizier, random, ...)."""

    branch: BranchSpace

    def suggest(self, count: int) -> list[Suggestion]: ...

    def observe(self, suggestion: Suggestion, metrics: dict[str, float]) -> None: ...

    def observe_infeasible(self, suggestion: Suggestion, reason: str) -> None: ...


def _bind_scheduler_domain(domains, parallel, selection):
    """Project scheduler coordinates onto the selected deployment's domain."""
    for name, values in domains.get(parallel, {}).items():
        value = selection.setdefault(name, values[0])
        if value not in values:
            index = bisect_left(values, value)
            choices = values[max(0, index - 1) : min(len(values), index + 1)]
            selection[name] = min(choices, key=lambda candidate: abs(candidate - value))


def _decoder_for(choices: list[Any]) -> Callable[[Any], Any]:
    """How to turn a Vizier trial value back into the knob's native type."""
    if all(isinstance(c, str) for c in choices):
        return str  # categorical -> already a str
    if all(isinstance(c, int) and not isinstance(c, bool) for c in choices):
        return lambda v: round(float(v))  # discrete int (Vizier stores float)
    return float  # discrete float


def _index_decoder(choices: list[Any]) -> Callable[[Any], Any]:
    """Decode a categorical index back to an arbitrary JSON choice."""
    return lambda v: choices[round(float(v))]


def _add_integer_parameters(root, vz, branch, decoders):
    for knob, bounds in branch.integer_ranges.items():
        scale = vz.ScaleType.LOG if knob in branch.log_integer_ranges else vz.ScaleType.LINEAR
        decoders[knob] = lambda value: round(float(value))
        if not isinstance(bounds, IntegerRangeUnion):
            minimum, maximum = bounds
            values = range(minimum, maximum + 1)
            scheduler = knob.endswith(("_max_num_batched_tokens", "_max_num_seqs"))
            if not scheduler or len(values) <= MAX_DISCRETE_SCHEDULER_VALUES:
                root.add_int_param(knob, min_value=minimum, max_value=maximum, default_value=minimum, scale_type=scale)
                continue
            bounds = IntegerRangeUnion((values,))
        if len(bounds) <= MAX_DISCRETE_SCHEDULER_VALUES:
            root.add_discrete_param(knob, feasible_values=list(bounds), scale_type=scale)
        else:
            # Vizier enumerates integer ranges. A unit interval represents the feasible
            # integer bins without giving the two endpoints of a gap any of its mass.
            root.add_float_param(knob, min_value=0.0, max_value=1.0, default_value=0.0)
            logarithmic = knob in branch.log_integer_ranges
            decoders[knob] = lambda value, domain=bounds, log=logarithmic: domain[
                domain.index_at_fraction(float(value), log)
            ]


def _vizier_modules() -> tuple[Any, Any]:
    """Import the optional Vizier runtime only after the caller opts into sampling.

    Keeping this dependency behind sampler construction lets configuration and package
    imports remain lightweight and free of Vizier/JAX process-wide initialization.
    """
    from vizier.service import clients
    from vizier.service import pyvizier as vz

    return clients, vz


class VizierBranchSampler:
    """A Vizier study over one :class:`BranchSpace`.

    ``objectives`` is the list of ``(metric_name, maximize)`` the study optimizes; the
    default is a single ``("objective", maximize=True)`` (the caller pre-signs the score).
    Pass >=2 objectives for a **multi-objective / Pareto** study: the ``DEFAULT`` algorithm
    (GP-UCB-PE) optimizes the Pareto tradeoff via hypervolume scalarization, and ``observe``
    reports every objective's raw value in one measurement.
    """

    def __init__(
        self,
        branch: BranchSpace,
        *,
        study_id: str,
        objectives: list[tuple[str, bool]] | None = None,
        algorithm: str = "bayesian",
        seed: int = 42,
    ):
        del seed  # Vizier's embedded DEFAULT designer owns its internal RNG.
        configure_vizier_runtime()
        clients, vz = _vizier_modules()

        # Vizier's embedded service defaults its SQLite database to the installed
        # package directory, which can be read-only. Sweeper studies are process-local
        # unless the caller explicitly configures Vizier storage, so use an in-memory
        # database for the default embedded-service path.
        if "database_url" not in clients.environment_variables.servicer_kwargs:
            clients.environment_variables.servicer_use_sql_ram()

        self.branch = branch
        self._scheduler_domains = {
            config: options for configs, options in branch.scheduler_domains for config in configs
        }
        self._objectives = objectives or [(_METRIC, True)]
        self._decoders: dict[str, Callable[[Any], Any]] = {}
        self._constants: dict[str, Any] = {}
        self._parallel_projector = ParallelConfigProjector(branch)
        self._parallel_pinned = branch.parallel_pinned

        problem = vz.ProblemStatement()
        root = problem.search_space.root
        if not self._parallel_pinned:
            for parameter in self._parallel_projector.parameters:
                if parameter.is_constant:
                    continue
                if parameter.kind == "float":
                    root.add_float_param(
                        parameter.name,
                        min_value=parameter.minimum,
                        max_value=parameter.maximum,
                        default_value=parameter.default,
                    )
                elif parameter.kind == "integer":
                    root.add_int_param(
                        parameter.name,
                        min_value=round(parameter.minimum),
                        max_value=round(parameter.maximum),
                        default_value=round(parameter.default),
                        scale_type=(vz.ScaleType.LOG if parameter.log_scale else vz.ScaleType.LINEAR),
                    )
                elif parameter.kind == "discrete":
                    root.add_discrete_param(
                        parameter.name,
                        feasible_values=parameter.values,
                        default_value=parameter.default,
                        scale_type=vz.ScaleType.LOG if parameter.log_scale else vz.ScaleType.LINEAR,
                    )
                else:
                    root.add_categorical_param(
                        parameter.name,
                        feasible_values=parameter.values,
                        default_value=parameter.default,
                    )
        for knob, (minimum, maximum) in branch.float_ranges.items():
            root.add_float_param(
                knob,
                min_value=minimum,
                max_value=maximum,
                default_value=(minimum + maximum) / 2.0,
                scale_type=(vz.ScaleType.LOG if knob in branch.log_float_ranges else vz.ScaleType.LINEAR),
            )
            self._decoders[knob] = float
        _add_integer_parameters(root, vz, branch, self._decoders)
        for knob, choices in branch.knob_choices.items():
            # Dedupe scalar choices before passing them to Vizier. Structured and
            # heterogeneous choices are encoded by index below, so duplicate decoded
            # values are harmless and do not need hashing.
            all_strings = all(isinstance(choice, str) for choice in choices)
            all_numeric = all(isinstance(choice, (int, float)) and not isinstance(choice, bool) for choice in choices)
            if all_strings or all_numeric:
                choices = list(dict.fromkeys(choices))
            if len(choices) <= 1:
                if choices:
                    self._constants[knob] = choices[0]  # fixed -> inject, not a param
                continue
            if all_strings:
                kwargs = {"default_value": choices[0]} if knob == "backend" else {}
                root.add_categorical_param(knob, list(choices), **kwargs)
                self._decoders[knob] = _decoder_for(choices)
            elif all_numeric:
                root.add_discrete_param(
                    knob,
                    sorted(float(c) for c in choices),
                    scale_type=(vz.ScaleType.LOG if knob in branch.log_discrete_choices else vz.ScaleType.LINEAR),
                )
                self._decoders[knob] = _decoder_for(choices)
            else:
                # Preserve arbitrary JSON choices (including booleans, null, lists,
                # dicts, and heterogeneous values) through a categorical index.
                root.add_categorical_param(knob, [str(i) for i in range(len(choices))])
                self._decoders[knob] = _index_decoder(choices)

        # GP designers reject a zero-dimensional study. A fully pinned request still
        # needs one internal constant so it can use the same ask/tell lifecycle.
        if problem.search_space.num_parameters() == 0:
            root.add_categorical_param(_CONSTANT_PARAM, ["0"], default_value="0")

        for name, maximize in self._objectives:
            goal = vz.ObjectiveMetricGoal.MAXIMIZE if maximize else vz.ObjectiveMetricGoal.MINIMIZE
            problem.metric_information.append(vz.MetricInformation(name=name, goal=goal))
        study_config = vz.StudyConfig.from_problem(problem)
        self._required_parameters = frozenset(parameter.name for parameter in problem.search_space.parameters)
        # EXPERIMENT (env-gated; default DEFAULT = GP-bandit). The multi-objective GP suggest
        # can spin/hang at low observation counts; RANDOM_SEARCH bypasses the GP (instant
        # suggest, uniform exploration) to cover the curve ends without that stall.
        study_config.algorithm = "RANDOM_SEARCH" if algorithm == "random" else _vizier_algorithm()
        self._study = clients.Study.from_study_config(study_config, owner="sweeper", study_id=study_id)

    def suggest(self, count: int) -> list[Suggestion]:
        suggestions: list[Suggestion] = []
        for trial in self._study.suggest(count=count):
            params = {name: getattr(value, "value", value) for name, value in dict(trial.parameters).items()}
            _validate_vizier_parameters(params, self._required_parameters)
            # backend is a searched knob now (in knob_choices) -> comes via _constants
            # (single backend) or _decoders (multiple), not a per-branch constant.
            selection: dict[str, Any] = {
                "deployment_mode": self.branch.deployment_mode,
                **self._constants,
            }
            for knob, decode in self._decoders.items():
                selection[knob] = decode(params[knob])
            if self._parallel_pinned:
                parallel_config = self.branch.parallel_configs[0]
                projection = None
                infeasible_reason = None
            else:
                parallel_config, projection, infeasible_reason = _project_parallel(
                    self._parallel_projector, params, selection["backend"]
                )
            _bind_scheduler_domain(self._scheduler_domains, parallel_config, selection)
            suggestions.append(
                Suggestion(
                    selection=selection,
                    parallel_config=parallel_config,
                    handle=trial,
                    projection=projection,
                    infeasible_reason=infeasible_reason,
                )
            )
        return suggestions

    @staticmethod
    def _update_projection_metadata(suggestion: Suggestion) -> None:
        if suggestion.projection is None:
            return
        _, vz = _vizier_modules()

        metadata = vz.Metadata()
        metadata["sweeper_projection"] = json.dumps(suggestion.projection.metadata(), sort_keys=True)
        suggestion.handle.update_metadata(metadata)

    def observe(self, suggestion: Suggestion, metrics: dict[str, float]) -> None:
        _, vz = _vizier_modules()

        self._update_projection_metadata(suggestion)
        suggestion.handle.complete(vz.Measurement(metrics={k: float(v) for k, v in metrics.items()}))

    def observe_infeasible(self, suggestion: Suggestion, reason: str) -> None:
        """Mark a candidate that could not be evaluated (e.g. replay error) so the
        study still closes the trial and the optimizer moves on."""
        _, vz = _vizier_modules()

        self._update_projection_metadata(suggestion)
        suggestion.handle.complete(vz.Measurement(), infeasible_reason=reason)


class _UnseenIndices:
    """Sparse Fisher-Yates pool: memory grows with draws, not domain size."""

    def __init__(self, size: int):
        self.remaining = size
        self._values: dict[int, int] = {}
        self._positions: dict[int, int] = {}
        self._drawn: set[int] = set()

    def take(self, rng: random.Random, preferred: int | None = None) -> int | None:
        if not self.remaining:
            return None
        if preferred is None:
            position = rng.randrange(self.remaining)
            value = self._values.get(position, position)
        else:
            value = preferred
        if value in self._drawn:
            return None
        position = self._positions.pop(value, value)
        self.remaining -= 1
        last = self._values.pop(self.remaining, self.remaining)
        if position != self.remaining:
            self._values[position] = last
            self._positions[last] = position
        self._drawn.add(value)
        return value


class RandomBranchSampler:
    """Cover legal backend/topology pairs before revisiting their knob domains.

    Finite complete configurations are sampled without replacement. Continuous
    domains retain seeded random draws with bounded duplicate rejection.
    """

    def __init__(self, branch: BranchSpace, *, seed: int) -> None:
        self.branch = branch
        self._retries: deque[Suggestion] = deque()
        self._retry_turn = True
        self._stalled = False
        self._arms = self._make_arms(branch, seed)

    def _domain_arms(self, branch: BranchSpace, seed: int) -> deque:
        # Interleave each topology's joint scheduler domains without duplicating ordinary knob tuples.
        domains = deque(
            RandomBranchSampler(arm, seed=(seed + int(arm_id[:8], 16)) % (2**31 - 1))._arms
            for arm_id, arm in _expand_conditional_arms(branch)
        )
        pairs = []
        while domains:
            domain = domains.popleft()
            pairs.append(domain.popleft())
            if domain:
                domains.append(domain)
        return deque(pairs)

    def _make_arms(self, branch: BranchSpace, seed: int) -> deque:
        if branch.scheduler_domains:
            return self._domain_arms(branch, seed)
        self._rng = random.Random(seed)
        self._projector = ParallelConfigProjector(branch)
        self._parallel_pinned = branch.parallel_pinned
        self._domains = []
        for name, choices in branch.knob_choices.items():
            if name == "backend":
                continue
            # JSON identity preserves distinct bool/int/float and structured choices.
            values = list({canonical_json(value): value for value in choices}.values())
            # Adapters can retain a log flag on pinned or categorical choices.
            # Numeric aliases such as 0 and 0.0 remain distinct JSON choices.
            logarithmic = (
                name in branch.log_discrete_choices
                and len(values) > 1
                and all(
                    isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 for value in values
                )
            )
            if logarithmic:
                values.sort(key=float)
            self._domains.append((name, values, len(values), logarithmic))
        for name, bounds in branch.integer_ranges.items():
            values = bounds if isinstance(bounds, IntegerRangeUnion) else range(bounds[0], bounds[1] + 1)
            self._domains.append((name, values, len(values), name in branch.log_integer_ranges))
        self._continuous = any(lower != upper for lower, upper in branch.float_ranges.values())
        self._weighted = any(logarithmic and size > 1 for _, _, size, logarithmic in self._domains)
        size = math.prod(size for _, _, size, _ in self._domains)
        pairs = list(
            dict.fromkeys(
                (backend, config)
                for config in branch.parallel_configs
                for backend in branch.knob_choices["backend"]
                if backend in branch.supported_backends.get(config, frozenset())
                and (branch.gpu_budget is None or config.total_gpus <= branch.gpu_budget)
                and matches_parallel_domains(
                    config, branch.parallel_independent_choices, branch.parallel_independent_log_ranges
                )
            )
        )
        if not pairs or not size:
            raise ValueError("random search has no feasible configuration in the requested domains")
        self._rng.shuffle(pairs)
        if branch.prefer_smallest:
            pairs.sort(key=lambda pair: pair[1].total_gpus)
        return deque((backend, config, _UnseenIndices(size), set(), self._draw) for backend, config in pairs)

    @property
    def exhausted(self) -> bool:
        return not self._arms and not self._retries and not self._stalled

    def _weighted_index(self) -> int:
        index = 0
        for _, values, size, logarithmic in self._domains:
            if logarithmic and isinstance(values, IntegerRangeUnion):
                digit = values.index_at_fraction(self._rng.random(), True)
            elif logarithmic and size > 1:
                sampled = math.exp(self._rng.uniform(math.log(values[0]), math.log(values[-1])))
                if isinstance(values, range):
                    digit = max(0, min(size - 1, round(sampled) - values.start))
                else:
                    digit = min(range(size), key=lambda i: abs(float(values[i]) - sampled))
            else:
                digit = self._rng.randrange(size)
            index = index * size + digit
        return index

    def _selection(self, backend: str, index: int) -> dict[str, Any]:
        selection = {"deployment_mode": self.branch.deployment_mode, "backend": backend}
        for name, values, size, _ in reversed(self._domains):
            index, digit = divmod(index, size)
            selection[name] = values[digit]
        for name, (minimum, maximum) in self.branch.float_ranges.items():
            if minimum == maximum:
                selection[name] = minimum
            elif name in self.branch.log_float_ranges:
                selection[name] = math.exp(self._rng.uniform(math.log(minimum), math.log(maximum)))
            else:
                selection[name] = self._rng.uniform(minimum, maximum)
        return selection

    def _draw(self, backend, parallel, pool, seen) -> Suggestion | None:
        if self._continuous:
            for _ in range(64):
                selection = self._selection(backend, self._weighted_index())
                key = canonical_json(selection)
                if key not in seen:
                    seen.add(key)
                    break
            else:
                return None
        else:
            index = None
            if self._weighted:
                for _ in range(32):
                    index = pool.take(self._rng, self._weighted_index())
                    if index is not None:
                        break
            if index is None:
                # Near exhaustion, a sparse uniform draw guarantees progress.
                index = pool.take(self._rng)
            if index is None:
                return None
            selection = self._selection(backend, index)
        return Suggestion(
            selection=selection,
            parallel_config=parallel,
            handle=None,
            projection=None if self._parallel_pinned else self._projector.for_config(parallel),
        )

    def _retry_before_fresh(self, count: int) -> bool:
        return count > 1 or self._retry_turn or not self._arms

    def suggest(self, count: int) -> list[Suggestion]:
        if count <= 0:
            return []
        suggestions = []
        # Reserve retry capacity even when fresh arms never exhaust. For one
        # slot, alternate so a persistent failure cannot starve exploration.
        if self._retries and self._retry_before_fresh(count):
            suggestions.append(self._retries.popleft())
            self._retry_turn = False
        else:
            self._retry_turn = True
        while self._arms and len(suggestions) < count:
            arm = self._arms.popleft()
            backend, parallel, pool, seen, draw = arm
            suggestion = draw(backend, parallel, pool, seen)
            if suggestion is None:
                # A continuous arm can run out of distinct draws before its pool is exhausted.
                self._stalled |= bool(pool.remaining)
                continue
            suggestions.append(suggestion)
            if pool.remaining:
                self._arms.append(arm)
        while self._retries and len(suggestions) < count:
            suggestions.append(self._retries.popleft())
        return suggestions

    def retry(self, suggestion: Suggestion) -> None:
        """Interleave a transient retry with new configurations within the ask budget."""
        self._retries.append(deepcopy(suggestion))

    def observe(self, suggestion: Suggestion, metrics: dict[str, float]) -> None:
        del suggestion, metrics

    def observe_infeasible(self, suggestion: Suggestion, reason: str) -> None:
        del suggestion, reason


class _FiniteBayesianBranchSampler(RandomBranchSampler):
    """Exhaust a first-batch finite space with at most one transient retry per point."""

    def __init__(self, branch: BranchSpace, *, seed: int) -> None:
        super().__init__(branch, seed=seed)
        self._retried: set[tuple[Any, str]] = set()

    def retry(self, suggestion: Suggestion) -> None:
        key = (suggestion.parallel_config, canonical_json(suggestion.selection))
        if key not in self._retried:
            self._retried.add(key)
            super().retry(suggestion)


class _QualifyingBound:
    """Smallest qualifying GPU count seen by any sampler that shares this object."""

    def __init__(self) -> None:
        self.gpus: int | None = None

    def offer(self, gpus: int) -> None:
        if self.gpus is None or gpus < self.gpus:
            self.gpus = gpus


class SmallestFirstBranchSampler(RandomBranchSampler):
    """Ascending-GPU search for the ``min_gpus`` target.

    The Bayesian samplers ignore ``prefer_smallest``, so they can spend a
    finite budget on larger shapes and never try the smallest ones. This
    sampler visits legal backend/topology pairs in ascending GPU count, then
    revisits their knob domains.

    Once a configuration qualifies with ``n`` provisioned GPUs, a pair whose
    topology alone needs more than ``n`` GPUs cannot improve the result and is
    no longer suggested or retried. The topology count is a lower bound: other
    choices, such as an encoder pool, can only add GPUs. The bound comes from the
    observed objective (``-used_gpus``) across all conditional arms of the branch.
    """

    def __init__(self, branch: BranchSpace, *, seed: int, bound: _QualifyingBound | None = None) -> None:
        super().__init__(replace(branch, prefer_smallest=True), seed=seed)
        self._bound = bound if bound is not None else _QualifyingBound()
        self._pruned_bound: int | None = None
        self._visits: dict[tuple[str, Any], int] = {}
        self._selectors = tuple(dict.fromkeys(condition.selector for condition in branch.conditional_dimensions))
        self._unvisited = (
            {canonical_json(values) for values in product(*(branch.knob_choices[name] for name in self._selectors))}
            if self._selectors
            else set()
        )

    def _make_arms(self, branch: BranchSpace, seed: int) -> deque:
        if not (branch.scheduler_domains or branch.conditional_dimensions):
            return super()._make_arms(branch, seed)
        return deque(sorted(self._domain_arms(branch, seed), key=lambda arm: arm[1].total_gpus))

    @property
    def best_gpus(self) -> int | None:
        """Smallest provisioned GPU count observed to qualify, or ``None``."""
        return self._bound.gpus

    def _within_bound(self, parallel_config: Any) -> bool:
        return self._bound.gpus is None or parallel_config.total_gpus <= self._bound.gpus

    def _prune(self) -> None:
        if self._bound.gpus == self._pruned_bound:
            return
        self._arms = deque(arm for arm in self._arms if self._within_bound(arm[1]))
        self._retries = deque(retry for retry in self._retries if self._within_bound(retry.parallel_config))
        self._pruned_bound = self._bound.gpus

    @property
    def next_priority(self) -> tuple[int, int] | None:
        """Next coverage pass and GPU count, without consuming a suggestion.

        Passes take precedence so a continuous small arm cannot starve larger
        topologies in other arms. Match RandomBranchSampler's single-slot retry
        choice, including its alternation between retries and fresh candidates.
        """
        self._prune()
        if self._retries and self._retry_before_fresh(1):
            suggestion = self._retries[0]
            backend, parallel = suggestion.selection["backend"], suggestion.parallel_config
        elif self._arms:
            backend, parallel, *_ = self._arms[0]
        else:
            return None
        return self._visits.get((backend, parallel), 0), parallel.total_gpus

    @property
    def exhausted(self) -> bool:
        self._prune()
        return super().exhausted

    def _retry_before_fresh(self, count: int) -> bool:
        return not self._unvisited and super()._retry_before_fresh(count)

    def suggest(self, count: int) -> list[Suggestion]:
        self._prune()
        suggestions = super().suggest(count)
        for suggestion in suggestions:
            self._unvisited.discard(canonical_json([suggestion.selection[name] for name in self._selectors]))
            pair = suggestion.selection["backend"], suggestion.parallel_config
            self._visits[pair] = self._visits.get(pair, 0) + 1
        return suggestions

    def retry(self, suggestion: Suggestion) -> None:
        if self._within_bound(suggestion.parallel_config):
            super().retry(suggestion)

    def observe(self, suggestion: Suggestion, metrics: dict[str, float]) -> None:
        # The sweeper calls observe() only for candidates that passed every
        # min_gpus gate (budget, aggregate SLA, goodput floor); gated trials go
        # through observe_infeasible(). The objective is -used_gpus, which
        # includes any GPUs beyond the topology, such as an encoder pool.
        objective = metrics.get(_METRIC)
        if isinstance(objective, Real) and math.isfinite(objective) and objective < 0:
            gpus = round(-float(objective))
        else:
            gpus = suggestion.parallel_config.total_gpus
        self._bound.offer(gpus)
        self._prune()


class SeededBayesianBranchSampler:
    """Local Vizier GP-UCB-PE designer with an explicit reproducible seed.

    Constructing a sampler enables JAX's process-wide ``jax_enable_x64`` option.
    It is not restored afterward, so subsequent JAX computations can use float64.
    """

    def __init__(
        self,
        branch: BranchSpace,
        *,
        objectives: list[tuple[str, bool]] | None,
        seed: int,
    ) -> None:
        configure_vizier_runtime()
        import jax

        # Match Vizier's Pythia service initialization, which this local designer
        # bypasses. GP fitting/acquisition can produce NaN proposals in float32.
        jax.config.update("jax_enable_x64", True)
        _, vz = _vizier_modules()
        from vizier import algorithms as vza
        from vizier._src.algorithms.designers import gp_ucb_pe

        self.branch = branch
        self._scheduler_domains = {
            config: options for configs, options in branch.scheduler_domains for config in configs
        }
        self._vz = vz
        self._vza = vza
        self._decoders: dict[str, Callable[[Any], Any]] = {}
        self._constants: dict[str, Any] = {}
        self._parallel_projector = ParallelConfigProjector(branch)
        self._parallel_pinned = branch.parallel_pinned
        self._next_trial_id = 1
        self._active: dict[int, Any] = {}

        problem = vz.ProblemStatement()
        root = problem.search_space.root
        if not self._parallel_pinned:
            for parameter in self._parallel_projector.parameters:
                if parameter.is_constant:
                    continue
                if parameter.kind == "float":
                    root.add_float_param(
                        parameter.name,
                        min_value=parameter.minimum,
                        max_value=parameter.maximum,
                        default_value=parameter.default,
                    )
                elif parameter.kind == "integer":
                    root.add_int_param(
                        parameter.name,
                        min_value=round(parameter.minimum),
                        max_value=round(parameter.maximum),
                        default_value=round(parameter.default),
                        scale_type=(vz.ScaleType.LOG if parameter.log_scale else vz.ScaleType.LINEAR),
                    )
                elif parameter.kind == "discrete":
                    root.add_discrete_param(
                        parameter.name,
                        feasible_values=parameter.values,
                        default_value=parameter.default,
                        scale_type=(vz.ScaleType.LOG if parameter.log_scale else vz.ScaleType.LINEAR),
                    )
                else:
                    root.add_categorical_param(
                        parameter.name,
                        feasible_values=parameter.values,
                        default_value=parameter.default,
                    )
        for knob, (minimum, maximum) in branch.float_ranges.items():
            root.add_float_param(
                knob,
                min_value=minimum,
                max_value=maximum,
                default_value=(minimum + maximum) / 2.0,
                scale_type=(vz.ScaleType.LOG if knob in branch.log_float_ranges else vz.ScaleType.LINEAR),
            )
            self._decoders[knob] = float
        _add_integer_parameters(root, vz, branch, self._decoders)
        for knob, raw_choices in branch.knob_choices.items():
            choices = list(raw_choices)
            all_strings = all(isinstance(choice, str) for choice in choices)
            all_numeric = all(isinstance(choice, (int, float)) and not isinstance(choice, bool) for choice in choices)
            if all_strings or all_numeric:
                choices = list(dict.fromkeys(choices))
            if len(choices) <= 1:
                if choices:
                    self._constants[knob] = choices[0]
                continue
            if all_strings:
                root.add_categorical_param(knob, choices)
                self._decoders[knob] = _decoder_for(choices)
            elif all_numeric:
                root.add_discrete_param(
                    knob,
                    sorted(float(choice) for choice in choices),
                    scale_type=(vz.ScaleType.LOG if knob in branch.log_discrete_choices else vz.ScaleType.LINEAR),
                )
                self._decoders[knob] = _decoder_for(choices)
            else:
                root.add_categorical_param(knob, [str(i) for i in range(len(choices))])
                self._decoders[knob] = _index_decoder(choices)
        if problem.search_space.num_parameters() == 0:
            root.add_categorical_param(_CONSTANT_PARAM, ["0"], default_value="0")
        for name, maximize in objectives or [(_METRIC, True)]:
            problem.metric_information.append(
                vz.MetricInformation(
                    name=name,
                    goal=(vz.ObjectiveMetricGoal.MAXIMIZE if maximize else vz.ObjectiveMetricGoal.MINIMIZE),
                )
            )
        self._required_parameters = frozenset(parameter.name for parameter in problem.search_space.parameters)
        self._designer = gp_ucb_pe.VizierGPUCBPEBandit(
            problem,
            rng=jax.random.PRNGKey(seed),
            # Growing trial shapes otherwise retain compiled executables across batches.
            clear_jax_cache=True,
        )

    def suggest(self, count: int) -> list[Suggestion]:
        suggestions: list[Suggestion] = []
        for raw in self._designer.suggest(count):
            trial = raw.to_trial(self._next_trial_id)
            self._next_trial_id += 1
            params = {name: getattr(value, "value", value) for name, value in dict(trial.parameters).items()}
            _validate_vizier_parameters(params, self._required_parameters)
            selection: dict[str, Any] = {
                "deployment_mode": self.branch.deployment_mode,
                **self._constants,
            }
            for knob, decode in self._decoders.items():
                selection[knob] = decode(params[knob])
            if self._parallel_pinned:
                parallel_config = self.branch.parallel_configs[0]
                projection = None
                infeasible_reason = None
            else:
                parallel_config, projection, infeasible_reason = _project_parallel(
                    self._parallel_projector, params, selection["backend"]
                )
            _bind_scheduler_domain(self._scheduler_domains, parallel_config, selection)
            suggestions.append(
                Suggestion(
                    selection=selection,
                    parallel_config=parallel_config,
                    handle=trial,
                    projection=projection,
                    infeasible_reason=infeasible_reason,
                )
            )
        # An invalid batch must not leave partially registered active trials.
        self._active.update((suggestion.handle.id, suggestion.handle) for suggestion in suggestions)
        return suggestions

    def _complete(self, suggestion: Suggestion, measurement, reason=None) -> None:
        trial = suggestion.handle
        if reason is None:
            trial.complete(measurement)
        else:
            trial.complete(measurement, infeasibility_reason=reason)
        self._active.pop(trial.id, None)
        self._designer.update(
            completed=self._vza.CompletedTrials([trial]),
            all_active=self._vza.ActiveTrials(list(self._active.values())),
        )

    def observe(self, suggestion: Suggestion, metrics: dict[str, float]) -> None:
        self._complete(
            suggestion,
            self._vz.Measurement(metrics={name: float(value) for name, value in metrics.items()}),
        )

    def observe_infeasible(self, suggestion: Suggestion, reason: str) -> None:
        self._complete(suggestion, self._vz.Measurement(), reason)


@dataclass(frozen=True)
class _ConditionalSuggestionHandle:
    arm_index: int
    inner_suggestion: Suggestion = field(repr=False)


def _conditional_arm_id(assignments: dict[str, Any]) -> str:
    payload = json.dumps(assignments, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _expand_conditional_arms(branch: BranchSpace) -> list[tuple[str, BranchSpace]]:
    """Expand conditional selectors into flat sampler-compatible branch arms."""

    if branch.scheduler_domains:
        arms = []
        for index, (topologies, allowed) in enumerate(branch.scheduler_domains):
            choices = dict(branch.knob_choices)
            integers = dict(branch.integer_ranges)
            floats = dict(branch.float_ranges)
            supported = {config: branch.supported_backends[config] for config in topologies}
            choices["backend"] = [
                b for b in choices["backend"] if any(b in backends for backends in supported.values())
            ]
            for name, values in allowed.items():
                if name in integers and len(values) > 1:
                    integers[name] = (values[0], values[-1])
                else:
                    integers.pop(name, None)
                    floats.pop(name, None)
                    choices[name] = list(values)
            scoped = replace(
                branch,
                parallel_configs=topologies,
                # A scheduler-specific pool can correlate independently authored role choices.
                # Let the optimizer select only complete topologies belonging to this envelope.
                flat_parallel_choices=branch.flat_parallel_choices or len(topologies) < len(branch.parallel_configs),
                supported_backends=supported,
                knob_choices=choices,
                float_ranges=floats,
                integer_ranges=integers,
                scheduler_domains=(),
            )
            for selector_id, arm in _expand_conditional_arms(scoped):
                arms.append((_conditional_arm_id({"scheduler": index, "selectors": selector_id}), arm))
        return arms

    if branch.prefill_interval_choices:
        return [
            (_conditional_arm_id({"prefill": group, "arm": arm_id}), arm)
            for group, subspace in prefill_interval_arms(branch)
            for arm_id, arm in _expand_conditional_arms(subspace)
        ]
    selectors = tuple(dict.fromkeys(condition.selector for condition in branch.conditional_dimensions))
    selector_choices = (
        list({canonical_json(value): value for value in branch.knob_choices[selector]}.values())
        for selector in selectors
    )
    arms: list[tuple[str, BranchSpace]] = []
    for raw_values in product(*selector_choices):
        assignments = dict(zip(selectors, raw_values, strict=True))
        choices = {name: list(values) for name, values in branch.knob_choices.items()}
        for selector, value in assignments.items():
            choices[selector] = [value]
        float_ranges = dict(branch.float_ranges)
        log_float_ranges = set(branch.log_float_ranges)
        log_discrete_choices = set(branch.log_discrete_choices)
        for condition in branch.conditional_dimensions:
            if assignments[condition.selector] not in condition.values:
                continue
            choices.update({name: list(values) for name, values in condition.knob_choices.items()})
            float_ranges.update(condition.float_ranges)
            log_float_ranges.update(condition.log_float_ranges)
            log_discrete_choices.update(condition.log_discrete_choices)
        arms.append(
            (
                _conditional_arm_id(assignments),
                replace(
                    branch,
                    knob_choices=choices,
                    float_ranges=float_ranges,
                    log_float_ranges=frozenset(log_float_ranges),
                    log_discrete_choices=frozenset(log_discrete_choices),
                    conditional_dimensions=(),
                ),
            )
        )
    return arms


class ConditionalBranchSampler:
    """Stable round-robin facade over flat conditional selector arms.

    The installed Vizier designers reject hierarchical search spaces.  Each
    selector assignment therefore owns a normal flat sampler study, while this
    facade preserves the external one-branch lifecycle and delegates observations
    to the arm that produced the suggestion. Smallest-first samplers instead
    share ascending-GPU coverage order across arms, with round-robin ties.
    """

    def __init__(
        self,
        branch: BranchSpace,
        *,
        sampler_factory: Callable[[BranchSpace, str, int], BranchSampler],
        study_id: str,
        seed: int,
        arms: list[tuple[str, BranchSpace]] | None = None,
    ) -> None:
        self.branch = branch
        self._cursor = 0
        self._samplers: list[BranchSampler] = []
        self._fixed_arms: set[int] = set()
        self._used_fixed_arms: set[int] = set()
        for arm_id, arm in arms if arms is not None else _expand_conditional_arms(branch):
            if (
                arm.parallel_pinned
                and all(len(values) == 1 for values in arm.knob_choices.values())
                and not arm.integer_ranges
                and not arm.float_ranges
            ):
                self._fixed_arms.add(len(self._samplers))
            arm_seed = (seed + int(arm_id[:8], 16)) % (2**31 - 1)
            self._samplers.append(sampler_factory(arm, f"{study_id}_conditional_{arm_id}", arm_seed))
        if not self._samplers:
            raise ValueError("a conditional branch must produce at least one selector arm")

    def _wrap(self, arm_index: int, inner: Suggestion) -> Suggestion:
        if arm_index in self._fixed_arms:
            self._used_fixed_arms.add(arm_index)
        return Suggestion(
            selection=inner.selection,
            parallel_config=inner.parallel_config,
            handle=_ConditionalSuggestionHandle(arm_index, inner),
            projection=inner.projection,
            infeasible_reason=inner.infeasible_reason,
        )

    def _suggest_smallest_first(self, count: int) -> list[Suggestion]:
        suggestions = []
        stalled = set()
        while len(suggestions) < count:
            priorities = []
            for offset in range(len(self._samplers)):
                index = (self._cursor + offset) % len(self._samplers)
                sampler = self._samplers[index]
                if (
                    index not in stalled
                    and index not in self._used_fixed_arms
                    and isinstance(sampler, SmallestFirstBranchSampler)
                ):
                    priority = sampler.next_priority
                    if priority is not None:
                        priorities.append((priority, index))
            if not priorities:
                break
            # min() preserves round-robin order for equal priorities. Advance
            # one arm at a time so a batch also respects the global order.
            _, arm_index = min(priorities, key=lambda item: item[0])
            batch = self._samplers[arm_index].suggest(1)
            self._cursor = (arm_index + 1) % len(self._samplers)
            if batch:
                suggestions.append(self._wrap(arm_index, batch[0]))
            else:
                stalled.add(arm_index)
        return suggestions

    def suggest(self, count: int) -> list[Suggestion]:
        if count <= 0:
            return []
        if self.branch.prefer_smallest:
            return self._suggest_smallest_first(count)
        size = len(self._samplers)
        suggestions: list[Suggestion] = []
        stalled: set[int] = set()
        while len(suggestions) < count:
            active = deque(
                index
                for offset in range(size)
                if (index := (self._cursor + offset) % size) not in self._used_fixed_arms
                and index not in stalled
                and not getattr(self._samplers[index], "exhausted", False)
            )
            arm_order = []
            while active and len(arm_order) < count - len(suggestions):
                index = active.popleft()
                arm_order.append(index)
                if index not in self._fixed_arms:
                    active.append(index)
            if not arm_order:
                break
            self._cursor = (arm_order[-1] + 1) % size
            counts = [arm_order.count(index) for index in range(size)]
            batches = {}
            for index, requested in enumerate(counts):
                if requested:
                    batch = self._samplers[index].suggest(requested)
                    if not batch:
                        # Try other arms, but never spin on an empty continuous arm.
                        stalled.add(index)
                    batches[index] = iter(batch)
            for arm_index in arm_order:
                inner = next(batches[arm_index], None)
                if inner is not None:
                    suggestions.append(self._wrap(arm_index, inner))
            # Reallocate unused slots after short or exhausted arms. This must
            # happen before observations can enqueue retries into the next ask.
        return suggestions

    @property
    def exhausted(self) -> bool:
        return all(
            index in self._used_fixed_arms or getattr(sampler, "exhausted", False)
            for index, sampler in enumerate(self._samplers)
        )

    @staticmethod
    def _inner(suggestion: Suggestion) -> _ConditionalSuggestionHandle:
        handle = suggestion.handle
        if not isinstance(handle, _ConditionalSuggestionHandle):
            raise TypeError("suggestion was not created by this conditional sampler")
        return handle

    def observe(self, suggestion: Suggestion, metrics: dict[str, float]) -> None:
        handle = self._inner(suggestion)
        self._samplers[handle.arm_index].observe(handle.inner_suggestion, metrics)

    def observe_infeasible(self, suggestion: Suggestion, reason: str) -> None:
        handle = self._inner(suggestion)
        self._samplers[handle.arm_index].observe_infeasible(handle.inner_suggestion, reason)

    def retry(self, suggestion: Suggestion) -> None:
        handle = self._inner(suggestion)
        self._used_fixed_arms.discard(handle.arm_index)
        retry = getattr(self._samplers[handle.arm_index], "retry", None)
        if retry is not None:
            retry(handle.inner_suggestion)


def _fits_in_batch(arms: Iterable[BranchSpace], batch_size: int) -> bool:
    """A conservative upper bound. Correlated or repeated choices can only reduce it."""
    remaining = batch_size
    for arm in arms:
        if any(lo != hi for lo, hi in arm.float_ranges.values()):
            return False
        # Backend support is correlated with topology, so their full Cartesian
        # product can overcount an otherwise exhaustive first batch.
        pair_count = sum(
            backend in arm.supported_backends.get(config, ())
            for config in arm.parallel_configs
            for backend in arm.knob_choices["backend"]
        )
        points = pair_count * math.prod(len(values) for knob, values in arm.knob_choices.items() if knob != "backend")
        for bounds in arm.integer_ranges.values():
            points *= len(bounds) if isinstance(bounds, IntegerRangeUnion) else bounds[1] - bounds[0] + 1
        remaining -= points
        if remaining < 0:
            return False
    return True


def make_branch_sampler(
    branch: BranchSpace,
    *,
    study_id: str,
    objectives: list[tuple[str, bool]] | None = None,
    algorithm: str | None = None,
    seed: int = 42,
    first_batch_size: int | None = None,
) -> BranchSampler:
    """Construct the default (Vizier) sampler for a branch. ``objectives`` (name, maximize)
    pairs default to a single maximized ``"objective"``; pass >=2 for a Pareto study."""

    if branch.prefer_smallest and not branch.prefill_interval_choices:
        return SmallestFirstBranchSampler(branch, seed=seed)

    bound = _QualifyingBound() if branch.prefer_smallest else None
    conditional = branch.conditional_dimensions or branch.scheduler_domains or branch.prefill_interval_choices
    arms = _expand_conditional_arms(branch) if conditional else None
    # With every legal point in the first ask, no observation can guide a
    # later choice. The finite sampler visits each point once and signals exhaustion.
    finite_fallback = (
        algorithm == "bayesian"
        and first_batch_size is not None
        and _fits_in_batch((arm for _, arm in arms) if arms is not None else (branch,), first_batch_size)
    )

    def construct(flat_branch: BranchSpace, flat_study_id: str, flat_seed: int) -> BranchSampler:
        if flat_branch.prefer_smallest:
            # min_gpus: ascending GPU-count search, whatever optimizer was requested.
            return SmallestFirstBranchSampler(flat_branch, seed=flat_seed, bound=bound)
        if finite_fallback:
            return _FiniteBayesianBranchSampler(flat_branch, seed=flat_seed)
        # A fully pinned interval arm has exactly one trial. Retire it after that trial
        # so the optimizer can spend the remaining budget on arms with choices.
        if algorithm == "random" or (
            branch.prefill_interval_choices
            and len(flat_branch.parallel_configs) == 1
            and all(len(values) == 1 for values in flat_branch.knob_choices.values())
            and all(lo == hi for lo, hi in (*flat_branch.float_ranges.values(), *flat_branch.integer_ranges.values()))
        ):
            return RandomBranchSampler(flat_branch, seed=flat_seed)
        if algorithm == "bayesian":
            return SeededBayesianBranchSampler(
                flat_branch,
                objectives=objectives,
                seed=flat_seed,
            )
        return VizierBranchSampler(
            flat_branch,
            study_id=flat_study_id,
            objectives=objectives,
            algorithm="bayesian",
            seed=flat_seed,
        )

    if arms is not None:
        return ConditionalBranchSampler(
            branch,
            sampler_factory=construct,
            arms=arms,
            study_id=study_id,
            seed=seed,
        )
    return construct(branch, study_id, seed)
