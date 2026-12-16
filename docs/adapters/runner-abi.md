<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Runner ABI

Source contracts:
[`sweeper/replay.py`](../../python/aisim/src/aisim/sweeper/replay.py),
[stack discovery](../../python/aisim/src/aisim/stack.py), and the
[built-in runner](../../python/aisim/src/aisim/runner.py).

## Required interface

```python
class RunnerFactory(Protocol):
    def capabilities(self) -> RunnerCapabilities: ...
    def create(self, worker_id: int) -> Runner: ...

class Runner(Protocol):
    def run(
        self,
        spec: ReplaySpec,
        *,
        output_requirements: ReplayOutputRequirements | None = None,
    ) -> ReplayReport: ...
    def close(self) -> None: ...
```

A factory must be serializable for spawned workers. Each worker creates one
runner and reuses it across candidate replays; worker-local state must not leak
one candidate's requests or caches into another. `close()` releases resources.
The engine factory lazily imports the compiled runtime in its worker.

Optional factories are selected by entry-point name in
`aisim.runner_factories` (`--stack`). Resolution validates `capabilities`
and `create`; unavailable, duplicate or unloadable optional stacks raise
`StackNotFoundError`, `DuplicateStackError` or `StackLoadError`. A factory's
coarse capabilities are checked before runner creation; execution must still
validate finer feature combinations.

## Replay data contract

`REPLAY_SPEC_API_VERSION` is `1`. `ReplaySpec` contains:

| Field | Meaning |
| --- | --- |
| `backend_deployment` | Concrete backend/version, topology, role engine arguments, worker counts, parallel shape and exact estimator identities |
| `workload` | Concrete source/load/stop fields; strict data crossing the process boundary |
| `goal` | Evaluation/optimization requirements including optional SLA |
| `concurrency` | Closed-loop source cap or `None` for open-loop arrivals |
| `adapters` | Adapter-owned `AdapterReplaySpec` values |
| `api_version` | Must equal the runner's replay-spec version |
| `execution_mode` | `offline` by default; `online` only when advertised |
| `data_revisions` | Optional `(repository, requested revision, resolved commit SHA)` triples captured during compilation; omitted from canonical JSON when unset |

Preserve `data_revisions` across process handoff. The engine runner restores these
pins while preparing capacity and timing, so a symbolic dataset revision cannot
advance between compilation and execution. A runner that reconstructs Python
performance models can use `aisim_core.data.ensure.data_download_budget(revisions=spec.data_revisions)`
around that preparation. These pins do not replace snapshot timing inputs.

The built-in engine's internal AIC timing wire separates fitted timing from
inferred capacity:

| Internal field | Behavior |
| --- | --- |
| `capacity_backend_version` | Concrete release agreed for sizing, independent of a saved timing alias. |
| `capacity_systems_paths` | Hardware and policy roots for snapshot or fitted capacity. For snapshots, nonempty capacity roots take precedence over the timing request's roots for sizing. |

A flat rank's `systems_path` remains a sizing input for standalone fitted
timing. When capacity is inferred, lowering carries that choice in
`capacity_systems_paths`, preserving a symbolic `default` for policy resolution
and hardware-only lookup. Explicit block counts need no capacity roots or
operation-data download. These fields are internal execution metadata, not
public estimator configuration.

`runtime_hooks` flattens adapter hook tuples in adapter insertion order.
Each `RuntimeHookSpec` declares `(provider, kind, api_version, config)`.
Compatibility matches all three identity fields, with exact integer version
checks. Config/payload values must be strict JSON: finite numbers, strings,
booleans, null, lists and string-keyed dicts. `canonical_json` provides
stable ordering for serialization/cache keys; it does not license arbitrary
Python objects inside adapter payloads.

## Capabilities

`RunnerCapabilities` declares backend/topology pairs, execution modes, trace
formats and hook identities. Pair/trace declarations may use `"*"` where the
contract allows it. More specific flags cover disaggregated attention-DP,
AgentX backends/topologies/lanes/snapshots/warmup/profiles, offload/speculation,
analytical EPD and its deferred overlay, cached-prefix tokens, state/grouped
cache and model controls.
Generic flag defaults are not qualification evidence for an optional stack.

`supports_state_cache` declares support for explicitly configured state geometry.
It does not delegate cache sizing to the compiler. A runner can separately set
`uses_compiler_state_cache_estimate=True` (default `False`), together with
`supports_state_cache=True`, to opt into `run_prediction`'s
[default Kimi K3 estimate](../replay/engine/kv-cache.md#default-estimate-for-kimi-k3).
The built-in engine opts in. Other runners keep ownership of missing geometry
unless they opt in; explicit state still passes through capability validation.
Saved prediction results retain the compiler's geometry and estimate warning,
including when an opted-in runner reports only metrics.
When a runner supplies `ReplayReport.metadata["native_report"]["state_cache"]`,
prediction output preserves its additional top-level and per-role fields if
the native report is retained through raw-report or detail capture. With both
disabled, runner-only native fields are omitted; compiler geometry and estimate
warnings are still retained. Analytical EPD takes its top-level state diagnostics
from `ReplayReport.metadata["state_cache"]` instead. Compiler-resolved fields take
precedence within each role; the runner's original report is left unchanged.

`supported_worker_types` defaults to `("monolithic",)`; a runner must explicitly
include `"afd"` to accept AFD roles. The built-in engine advertises both types.
Deployment modes are `agg|disagg`, independent of role implementation. Ordinary
and native AFD deployments retain ReplaySpec API 1. Role-local AFD topology and
qualification artifacts use their own schema 2; this does not require downstream
runners to implement AFD or upgrade the common ReplaySpec protocol. The default
monolithic-only capability rejects AFD roles before execution.

Old `afd`/`afd+pd` deployment modes and development API-2 saved inputs must be
regenerated. API-version checks remain exact; API-2 inputs are not silently
converted to API 1.

`supports_generic_speculation` defaults to `False`; the built-in engine factory
sets it to `True` within the [registered-scheme replay limits](../replay/engine/speculation.md#registered-schemes).
Unsupported stacks reject generic scheme inputs before runner creation or
resource preparation. `supports_mtp_expected_acceptance` only declares handling
of MTP/NextN acceptance inputs; it does not establish support for EAGLE or other
schemes' draft costs. A stack must explicitly declare generic speculation
support and retain those costs through its timing provider.

`supports_mtp_host_offload` defaults to `False` and declares the combined
MTP + G2 contract at any attention DP: aggregated, prefill and decode workers
with a local or a shared pool. The built-in engine advertises it; existing external runners,
including Dynamo, must opt in only after their runtime and dependency pins
support the same composition. Generic speculation or G2 support alone does
not enable it.

`supports_kvcr_g3` defaults to `False`; the built-in engine factory advertises
it. A runner must opt in before accepting a role with `kvcr.g3`, including
support for serialized `Disk` residency events.

`supports_kv_connector` defaults to `False`; the built-in engine factory sets
it. A runner must opt in before accepting a role with
`engine.kv_connector`: its pass driver has to call each rank connector's
`start_load` before a pass's forward and, when that call returned `true`,
`wait_for_save` after it, in online execution.

`supports_telemetry` defaults to `False`; the built-in engine factory sets it
to `True`. `run_prediction` calls `require_output_support(output_requirements)`
before runner creation, so a stack without the flag refuses `capture_telemetry`
before the replay starts.

`require_compatible(spec)` checks versions and coarse combinations before
execution. AgentX G2 additionally requires offline vLLM and static workers.
`g3_offload` cannot be combined with AgentX G2; `kvcr.local_g2` and `kvcr.g3`
are accepted but are not qualified for AgentX.
Speculation with G2 is limited to canonical
MTP with prefix caching and synchronous scheduling, and to MTP on a
[hybrid G2](../replay/engine/kv-cache.md#hybrid-g2) with
`disable_eagle_block_drop`. The [feature matrix](../replay/features.md) records the built-in
stack's actual boundary, including limitations stricter than a capability flag.

If every backend/topology pair fails Sweeper preflight, `RunnerIncompatibleError`
(subclass of `NoViableParallelConfig`) is raised before trials, with no
serialized `SweepResult`. Mixed incompatibility and model/memory/data failures
retain `NoViableParallelConfig` with diagnostics. The CLI reports configuration
errors as exit status 2. Candidate-specific build, replay, budget and timeout
failures are recorded as infeasible trials by Sweeper.

## Output and resource lifecycle

`ReplayReport` contains `metrics` and JSON `metadata`. Non-power metrics must
be finite numeric values; null is allowed only for designated power fields.
Report the normalized metric semantics used by scoring, and retain provenance
and limitations rather than substituting zero for unavailable measurements.

`ReplayOutputRequirements` defaults to summary output and can request raw,
per-request, telemetry, memory or timing diagnostics. A runner must reject
unsupported capture combinations. The Engine JSON runner supports telemetry for
offline vLLM/SGLang aggregated and separate prefill/decode replay without encoder
pools. `capture_telemetry` retains all-phase detail under
`metadata["native_report"]["telemetry"]`; it does not change scoring metrics.
See the [telemetry contract](../getting-started/understand-results.md#replay-telemetry).

A factory that sets `supports_deferred_encoder_overlay` accepts
`defer_encoder_overlay=True`. For an analytical EPD spec, the runner then
returns the normalized language report, which carries the metrics
`apply_encoder_overlay` reads, without applying the overlay, and rejects the
flag together with memory diagnostics. Sweeper fails a report that already
carries the overlay as a runner contract violation. It reuses a returned
language report for every encoder pool that shares it and applies the overlay
per pool; a failed, timed-out or refused replay is not reused.

An optional `estimate_host_resources(workload, *, concurrency=None)` factory
method participates in [resource admission](../reference/local-resources.md).
It must return `ResourceEstimate` API version 1 with nonnegative byte counts,
a positive known request count, and an optional positive peak estimate at least
as large as its lower bound. Unknown peak is not zero memory: guarded execution
admits at most one continuously supervised candidate when budgets permit.
Low-level `run()` callers own their supervision; the runner ABI itself does not
spawn a resource monitor or publish CLI artifacts.
