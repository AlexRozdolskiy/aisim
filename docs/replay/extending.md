<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Extending Replay

Keep simulation changes in the layer that owns the behavior. Public Python
runner and native placement/scaling extensions are described by the
[adapter ABI](../adapters/README.md); this page covers in-tree changes and the
[scheduler interface](#scheduler-interface) a Rust crate can implement.

## Ownership and code paths

| Change | Source owner |
| --- | --- |
| Arrival, session or dependency semantics | [`loadgen/`](../../crates/core/src/replay/loadgen/) |
| Event ordering, virtual time and worker lifecycle | [`replayer.rs`](../../crates/core/src/replay/replayer.rs), [`agg.rs`](../../crates/core/src/replay/agg.rs), [`disagg.rs`](../../crates/core/src/replay/disagg.rs) |
| P/D reservations, source holds and transfer protocol | [`handoff.rs`](../../crates/core/src/replay/handoff.rs) and topology runtimes |
| Backend pass selection, allocation, preemption and cache | [`engine/`](../../crates/core/src/engine/) |
| Pass timing and memory estimation | [Performance model](../perf-model/extending.md) |
| Request metrics, aggregate distributions and artifacts | [`report.rs`](../../crates/core/src/replay/report.rs), [`artifact.rs`](../../crates/core/src/replay/artifact.rs), [`canonical.rs`](../../crates/core/src/replay/canonical.rs) |
| Public YAML and runner admission | [`config/`](../../python/aisim/src/aisim/config/), [`compiler.py`](../../python/aisim/src/aisim/compiler.py), [`runner.py`](../../python/aisim/src/aisim/runner.py) |

Do not create a second event loop for a new reporting mode or integration.
Native `Replayer` owns virtual time and both topology runtimes. Scheduler
changes belong in the engine; placement policy should not alter allocation or
pretend pending KV has arrived. A new Python capability must have matching native
validation because direct native callers bypass public configuration.

## Scheduler interface

A Rust crate can replace a backend's scheduler with its own by implementing
[`Scheduler`](../../crates/core/src/engine/scheduler/interface.rs) and handing a
builder to `ReplayEngineFactory::with_scheduler` (or
`EngineFactory::with_scheduler` for one engine). The builder runs once per rank
and receives the rank's identity and its timing provider.
The interface is new and may change between releases. A Rust program that
calls `with_scheduler` is the only entry point: `aisim predict` and the YAML
configuration cannot select a scheduler.

The scheduler owns its request queues and its KV cache, as a vLLM scheduler
does. The replay's shared tiers are not wired into it, and the scheduler owns
its pass end times and internal deadlines. Native engine configuration has
these restrictions when a scheduler is supplied:

| Field | Supplied scheduler |
| --- | --- |
| `host_offload`, `launch`, the Belady eviction policy | Must be unset. |
| KV cache fields | Not read; the scheduler owns its cache. |
| `speedup_ratio` | Only `1` (the default) or `0` are accepted; both keep durations unscaled. Other values fail at rank construction, before the scheduler builder runs. |
| `frontend` (SGLang) | Must be unset: the stages run inside the SGLang scheduler. `engine.tokenization` sits ahead of any scheduler and still applies. |
| `decode_speedup_ratio` | Only `1` (the default) is accepted. Other values fail at rank construction, before the scheduler builder runs. |

The engine does not rescale a supplied scheduler's timestamps. To change its
timing, configure the scheduler or its timing provider.

The first six methods take the names and call order of vLLM's
`SchedulerInterface`; `resolve_pass` and `is_drained` are required too.
`finish_request` is vLLM's `finish_requests` for one request.

| Method | Called |
| --- | --- |
| `add_request`, `finish_request` | When a request arrives or its client leaves |
| `has_requests` | Before each pass: whether to take a step now |
| `schedule` | At the instant a pass starts; returns the pass's model work |
| `resolve_pass` | At the same instant, once the pass has a price; returns its outputs and end time |
| `update_from_output` | When the pass's forward ends |
| `make_stats` | After commands and passes |
| `is_drained` | To decide whether the rank owns anything still |

`schedule` receives `throttle_prefills`: true on the passes of an attention-DP
group where `prefill_schedule_interval` asks ranks to defer new prefills. The
replay only passes the flag; whether to honor it is the scheduler's decision.

A simulated forward returns only a duration, which is known before the forward
ends. A scheduler therefore decides a pass and its outputs in `schedule`,
receives the duration in `resolve_pass`, and releases what the pass finished in
`update_from_output`. To use shared iteration pricing, populate the rank's
`prefill` and/or `decode` with `PrefillWork::new` and `DecodeWork::new`.
The pass fails when the totals of that work disagree with its per-request
shapes.
The timing provider receives the work of every rank in the attention-DP group
and may return one `IterationMs` for the group. Every rank that scheduled in
this pass then receives it in `resolve_pass`, including a rank that returned
`RankWork::idle`. A rank that did not schedule, because it was not ready or
waits for an external command, receives no `resolve_pass`. When no rank
returns model work, or the provider returns
none, `resolve_pass` receives `None`: the scheduler sets `end_ms` itself and
can call the provider it was built with. A pass's first result for
a request must list it in `admissions`, because the replay counts a request's
tokens and completion only after its admission.

In `resolve_pass`, call `EnginePassResult::set_forward_pass_metrics` with the
public `ForwardPassMetrics` to report the selected prefill/decode work and the
requests left queued. This also applies to self-priced passes that return idle
`RankWork`. Set `duration_ms` to the forward duration before any attention-DP
barrier wait; these statistics do not set the pass's price or end time. Replay
publishes them at pass completion for telemetry and scaling policies. Omitting
the snapshot retains the default zero-valued statistics.
Set the result's `decode_acceptance` on a pass that decodes: the tokens it
accepted and the request-forwards behind them, one token per request for a
plain decode. The replay averages these into `avg_accept_length`, which stays
empty when no pass reports any.

For a supplied scheduler, a self-priced forward spans from the `now_ms`
passed to `schedule` through the result's `end_ms`. Replay uses this duration
to record attention-DP wait through the timing provider's power evidence;
there is no separate forward-duration field. Transfers between passes belong
in the internal-work hooks below.

The remaining methods have defaults. A scheduler that models transfers reports
their end through `next_internal_deadline_ms` and advances them in
`process_internal_work`. The replay asks every rank with a custom scheduler for
that deadline at each timestamp, whether or not the scheduler ever has one.
While a pass of the worker is in flight the replay does not ask: a deadline
that falls inside the pass is served when the pass completes.
P/D handoff commands reach `apply_handoff_command`, whose default rejects
them: in a disaggregated replay every request then ends as failed. A decode
rank placed by load (`load_balance_method: total_tokens`) is asked for its
tokens and requests through `decode_load`. Only aggregated replay has completed
requests with a supplied scheduler so far; a scheduler that implements the
handoff commands is untested in P/D.
[`scheduler_interface.rs`](../../crates/core/tests/scheduler_interface.rs) holds
a complete FIFO example.

## Timestamp and lifecycle invariants

Same-time phases are engine completion, worker ready, transfer completion,
admission, telemetry, then scaling. Stable worker/pass/handoff identities break
ties before insertion order. Each topology's internal `step()` returns only
after the semantic timestamp reaches a fixed point and retains all state.
This is an internal seam, not a separate stable public stepping API.

A grouped attention-DP engine publishes completion at the slowest-rank
boundary, including idle ranks. P/D moves request ownership through its
coordinator; a client terminal does not imply that source holds, destination
reservations or transfer work have settled. Completion, cancellation and scale-in
must release each owned resource exactly once. Preserve these distinctions when
adding events, cache tiers or early exits.

The agentic driver applies feedback in immutable graph order: output progress,
causal terminals, then quiescence. Lanes count entire plays including background
children. Failures skip undispatched nodes; already-dispatched siblings become
terminal before client lane release. Server settlement may happen later.
Canonical failure is minimum `(causal_terminal_ms, graph_node_ordinal)`, not
status severity or callback order. HTTP/SSE delivery and client teardown latency
are outside the in-process timing model.

## Reporting and memory

Summary batch replay folds terminal requests after callbacks and spills exact
latency samples beyond 4096 values per distribution to anonymous temporary
files. Quantiles use the detailed report's rounded rank; counts and quantiles
remain exact. Means and standard deviations may differ at floating-point
roundoff due to accumulation order. Filesystem failure returns
`ReplayError::ResourceLimited`, not a partial success report.

Detailed output keeps its ordered records without a request cap. Inputs, active
engine state, long agentic lifecycle evidence and capture options still consume
host memory. A generated concurrency source can defer prompt materialization
until admission; it does not bound active state or requested output capture.
Telemetry must remain observational: it neither keeps a deadlocked replay alive
nor advances beyond the configured virtual-time cap. Rust observers and Python
JSON reports have distinct supported fields.

## Validation

Use deterministic fixed timing to isolate scheduler, cache and lifecycle
changes. Cover both aggregated and P/D where supported, asymmetric attention-DP,
coincident events, preemption, cancellation, source/destination cleanup, and
invalid compositions. Test defaults as well as explicit controls so old inputs
retain their behavior. Compare ordinary reports, captured artifacts and repeated
canonical runs; a digest match alone does not validate an excluded metric.

For agentic changes, cover joins, overlapping/background children, source token
identity, snapshots, warm/cold cache, barrier failure, cutoff/grace and late
cleanup after lane reuse. Representative source-built checks include:

```bash
cargo test --locked -p aisim-core --test agentx_qualification --example qualify_weka
cargo test --locked -p aisim-core --lib agentic_pd_qualification
python/aisim/.venv/bin/pytest -q tests/test_unified_traffic_runtime.py tests/e2e/test_unified_cli_engine.py -k 'weka or agentx_replay or agentic_snapshot or agentic_warmup'
```

The optional `scripts/prediction_regression/qualify_agentx_replay.py` checks
revision-pinned published Weka samples through Python and CLI. Its default
scope is aggregated, turn-zero replay; use `--trace <local-weka-path>` for local
input. It is not a substitute for warmup/P/D/G2/profile composition tests or
hardware accuracy measurements. Rebuild the native extension after Rust changes;
on macOS follow the repository's pytest-timeout guidance.
