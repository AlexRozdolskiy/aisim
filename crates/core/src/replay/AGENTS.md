# AISim Replay Liveness

Offline replay is a discrete-event simulation. Real runtime scheduling must
not be mistaken for virtual-time progress or quiescence.

## Balanced liveness contract

- **Tight-spin/livelock extreme:** do not repeatedly report an effect-free,
  queued-only zero-duration pass as progress at the same virtual timestamp.
  Preserve the `made_progress` filtering introduced by PR #10919. Do not emit
  an unconditional immediate completion, poll/spin, sleep, or synthesize time.
- **Dead-end/lost-wakeup extreme:** an empty effects/event queue is not proof of
  quiescence while workers own unfinished requests. Every unfinished request
  must have a concrete future wakeup: a scheduled worker completion, modeled
  deadline, or dependency notification.
- Stop same-time iteration when no observable state changed, but only after the
  owning subsystem can account for how unfinished work will wake.

For now, preserve the current replay behavior and the balanced checks above.
Changes to async settlement belong to DEP #11018; do not approximate them here
with replay-level timing tricks or new hard assertions.

## Wall-clock runs

`Replayer::with_wall_clock` paces the same event loop: `advance_now_ms` sleeps
until the wall clock reaches the next virtual time. This is the one place
replay sleeps, and it changes no virtual time.

Real I/O is the one source of times the loop does not know in advance. A pass
with a KV connector step has no scheduled completion while its loads or saves
run on their threads. Its wakeup is the I/O's end: `step` waits for it
alongside the next scheduled event and the run's time limit, and `finish_connector_io` then schedules
the completion. Keep that pairing: a pass in flight must have a scheduled
completion or connector I/O in flight.

A late loop can find I/O that ended after the next scheduled event or the time
limit. `finish_connector_io` leaves it unfinished until the loop has reached
its end time, so events keep their order whatever the host does. Nothing that
follows a reply, such as writing the requests registered during the call, may
run on the I/O thread.

## Eager forward-pass execution

Starting an epoch commits one non-preemptive batch. Later arrivals or commands
cannot interrupt that batch or change its committed request membership.
Offline replay executes the batch eagerly at epoch start and buffers its
completion effects.

Before the shared completion boundary, cancellation can still suppress
pending outputs for a request. Replay assembles the final completion payload
at the boundary. Visibility is split:

- Admission observations and `PassStart` events are visible at epoch start.
- Request outputs, lifecycle events, FPM publications, and `PassEnd` events
  wait for the shared completion boundary. With vLLM `launch`, a rank holds a
  pass's outputs past that boundary until its engine loop would return them;
  the driver releases them through `take_due_emissions`, outside any pass.
  With a KV connector that vLLM runs in the engine process, the worker holds
  them until the next pass is issued and its connector step has run, or
  until that step's loads have ended when the worker reports that the step
  moves no KV data. That release time is the end of real I/O, which only the driver sees, so
  `EngineComponent` holds them (`held_completions`), not the engine.
- All ranks in an attention-DP group, including ranks with no work in the
  current epoch, share the slowest-rank completion boundary.
- Do not generalize this guarantee to the whole `EngineComponent` or to other
  replay components. Disaggregated handoffs, worker startup, scaling actions,
  and placement queues may have independent deadlines or explicitly revocable
  events.
- Preserve eager pass execution unless the modeled engine gains genuinely
  preemptive behavior. Do not add engine-core snapshotting, transactional
  rollback, or speculative-state recovery without a demonstrated semantic
  need.
