# Shared vLLM/TRT-LLM Scheduler

This directory implements the shared scheduler simulation for both vLLM and
TRT-LLM. `EngineType::Trtllm` uses the same `VllmCore` with a different
`SchedulingPolicy`.

## Ownership

- `core.rs` owns common queue mechanics, KV allocation, state transitions,
  completion, and event emission.
- `policy.rs` is the sole location for behavior that differs between vLLM and
  TRT-LLM.
- `interface.rs` puts `VllmCore` behind `scheduler::Scheduler`, the interface
  any scheduler implements. Each method forwards to the core's own method;
  `schedule` first records the prefill throttle it is given.
- vLLM admits based on the current known sequence and permits decode-time
  preemption.
- TRT-LLM `GUARANTEED_NO_EVICT` reserves prompt plus maximum output and forbids
  preemption.

## Guardrails

- Write out every `Scheduler` method in `interface.rs`, so that a default of
  the interface never stands in for the core's behavior.
- Do not recreate a separate TRT-LLM scheduler or scatter `EngineType` checks
  through `core.rs`; extend `SchedulingPolicy` and `policy.rs`.
- Compute prefix cost once per waiting candidate and pass it through the
  admission path.
- Discount only active cached prefix blocks from physical capacity. Inactive
  cached blocks must consume capacity when reactivated.
- Preserve FIFO waiting behavior. A candidate that cannot be admitted now must
  remain queued without preempting running work.
