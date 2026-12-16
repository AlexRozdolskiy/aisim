// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project.
// The first group of `Scheduler` methods adapts and modifies the names and
// call order of vLLM v0.34.0 (62d4bc3c7e33b1b6c906e233e6af2d3506c482ca),
// vllm/v1/core/sched/interface.py, and the prefill cadence of
// vllm/v1/engine/core.py; see THIRD_PARTY_NOTICES.md.

//! The scheduler interface one rank's engine loop drives.
//!
//! The first group of methods follows vLLM's `SchedulerInterface`
//! (`vllm/v1/core/sched/interface.py`, v0.34.0) in name and call order. The
//! second group exists because a simulated scheduler has no wall clock and no
//! worker threads, and because P/D handoff is commanded from outside the
//! rank. Every method of that group but [`Scheduler::resolve_pass`] and
//! [`Scheduler::is_drained`] has a default, so a scheduler that needs none of
//! the rest implements eight methods.
//! Tiers and observers that the replay shares between ranks are wired into a
//! scheduler when it is built, not through this interface.
//!
//! [`EngineFactory::with_scheduler`](crate::engine::EngineFactory::with_scheduler)
//! puts an implementation behind every rank the factory builds.

use std::sync::Arc;

use uuid::Uuid;

use super::{
    EnginePassResult, MockerMetrics, SchedulerCommand, SchedulerCommandEffects,
    SchedulerLifecycleEvent,
};
use crate::engine::common::protocols::DirectRequest;
use crate::engine::generalized::RankIdentity;
use crate::engine::{HandoffId, HostCacheMetrics, IterationMs, KvEvent, RankWork, TimingModel};

/// Builds the scheduler of one rank from the rank's identity and the timing
/// provider its engine prices passes with, which the scheduler may also call
/// itself.
pub type SchedulerBuilder = Arc<
    dyn Fn(RankIdentity, Arc<dyn TimingModel>) -> anyhow::Result<Box<dyn Scheduler>> + Send + Sync,
>;

/// The P/D handoff commands a scheduler receives.
#[derive(Debug)]
pub enum HandoffCommand {
    SubmitPrefill {
        handoff_id: HandoffId,
        request: DirectRequest,
    },
    ReleaseSource {
        handoff_id: HandoffId,
    },
    CancelSource {
        handoff_id: HandoffId,
    },
    ReserveDestination {
        handoff_id: HandoffId,
        request: DirectRequest,
    },
    ActivateDestination {
        handoff_id: HandoffId,
    },
    CancelDestination {
        handoff_id: HandoffId,
    },
}

impl From<HandoffCommand> for SchedulerCommand {
    fn from(command: HandoffCommand) -> Self {
        match command {
            HandoffCommand::SubmitPrefill {
                handoff_id,
                request,
            } => Self::SubmitHandoffPrefill {
                handoff_id,
                request,
            },
            HandoffCommand::ReleaseSource { handoff_id } => Self::ReleaseSource { handoff_id },
            HandoffCommand::CancelSource { handoff_id } => Self::CancelSource { handoff_id },
            HandoffCommand::ReserveDestination {
                handoff_id,
                request,
            } => Self::ReserveDestination {
                handoff_id,
                request,
            },
            HandoffCommand::ActivateDestination { handoff_id } => {
                Self::ActivateDestination { handoff_id }
            }
            HandoffCommand::CancelDestination { handoff_id } => {
                Self::CancelDestination { handoff_id }
            }
        }
    }
}

/// One rank's scheduler: its request queues and the KV cache it allocates
/// from, with whatever lower tiers it connects.
///
/// The rank's engine loop calls, per pass: [`Self::has_requests`], then
/// [`Self::schedule`] and [`Self::resolve_pass`] at the instant the pass
/// starts, then [`Self::update_from_output`] when its forward ends.
pub trait Scheduler: Send + Sync {
    // ---- vLLM `SchedulerInterface` ----

    /// vLLM `add_request`. Returns `Submitted` with the request's ID and must
    /// leave the scheduler unchanged on error. `allow_immediate_admission` is
    /// false while a pass of the rank's group is in flight.
    fn add_request(
        &mut self,
        request: DirectRequest,
        allow_immediate_admission: bool,
        now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects>;

    /// vLLM `finish_requests` for one client abort. Returns `Noop` for an
    /// unknown request and lists a removed one in `retired_requests`. One ID
    /// per call keeps the command error-atomic.
    fn finish_request(
        &mut self,
        request_id: Uuid,
        allow_immediate_admission: bool,
        now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects>;

    /// vLLM `has_requests`, in the role it has in the engine loop: whether to
    /// take a step now. Where vLLM spins on requests that wait for a
    /// transfer, a scheduler that knows when the transfer ends returns false
    /// and reports that time through [`Self::next_internal_deadline_ms`].
    fn has_requests(&self) -> bool;

    /// vLLM `schedule`: commit one pass at `now_ms` and return its model
    /// work, which the timing provider prices when it prices whole
    /// iterations. When every rank of the attention-DP group returns idle
    /// work, the pass is left to the scheduler's own pricing; an idle rank
    /// beside a rank with model work receives the group's price.
    /// `throttle_prefills` asks an attention-DP rank to defer new prefills to
    /// the group's next cadence step; see [`throttles_prefills`].
    fn schedule(&mut self, now_ms: f64, throttle_prefills: bool) -> anyhow::Result<RankWork>;

    /// vLLM `update_from_output`: the forward the latest pass launched ended
    /// at `now_ms`, so release what the pass finished and settle the
    /// transfers that completed meanwhile. `now_ms` is the end of the slowest
    /// rank of the attention-DP group, and a rank that scheduled nothing in
    /// the group's pass is called too. The pass's outputs left earlier,
    /// through [`Self::resolve_pass`].
    fn update_from_output(&mut self, now_ms: f64);

    /// vLLM `make_stats`. The rank overwrites `dp_rank` with its own.
    fn make_stats(&self) -> MockerMetrics;

    // ---- simulation ----

    /// The second half of [`Self::schedule`], called once after it at the
    /// same instant: a simulated forward returns only its duration, which is
    /// known before the forward ends, but only once every rank of the group
    /// has scheduled. `iteration` is the group's shared price; `None` asks
    /// the scheduler for its own. The result carries the pass's outputs; its
    /// `end_ms` must be finite and not before the pass's `now_ms`. The first
    /// result that carries a request must list it in `admissions`: the
    /// replay counts a request's tokens and completion only after that.
    /// Every result must list all requests its pass carries in
    /// [`EnginePassResult::committed_requests`], including requests that
    /// produce no output. Replay uses that membership to defer a canceled
    /// request's quiescence until the pass ends, while suppressing its output.
    fn resolve_pass(&mut self, iteration: Option<&IterationMs>)
    -> anyhow::Result<EnginePassResult>;

    /// Whether the scheduler owns no request, hold or transfer. Not the
    /// negation of [`Self::has_requests`]: a request that waits for a
    /// transfer is neither schedulable nor drained.
    fn is_drained(&self) -> bool;

    /// Whether the only way forward is a command from outside the rank.
    fn waiting_for_external_command(&self) -> bool {
        false
    }

    /// The earliest time [`Self::process_internal_work`] has work, such as a
    /// transfer's end. Not asked while a pass of the worker is in flight: a
    /// deadline inside the pass is served when the pass completes.
    fn next_internal_deadline_ms(&self) -> Option<f64> {
        None
    }

    /// Advance transfers to `now_ms`, between passes.
    fn process_internal_work(&mut self, _now_ms: f64) {}

    /// KV events buffered since the last call.
    fn drain_kv_events(&self) -> Vec<KvEvent> {
        Vec::new()
    }

    // ---- P/D handoff ----

    /// Hold, release, reserve or activate KV for a handoff the replay
    /// coordinates between a prefill rank and a decode rank. Error-atomic,
    /// like [`Self::add_request`].
    fn apply_handoff_command(
        &mut self,
        _command: HandoffCommand,
        _allow_immediate_admission: bool,
        _now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects> {
        anyhow::bail!("this scheduler does not support KV handoff commands")
    }

    /// Reserve the destinations that waited for capacity.
    fn retry_pending_destinations(&mut self) -> Vec<SchedulerLifecycleEvent> {
        Vec::new()
    }

    // ---- telemetry ----

    /// The rank's own G2, when it has one.
    fn per_rank_host_cache_metrics(&self) -> Option<HostCacheMetrics> {
        None
    }

    /// The tokens and requests this rank holds as a P/D decode rank, for
    /// placement by load (`load_balance_method: total_tokens`). That
    /// placement fails on a rank that reports none.
    fn decode_load(&self) -> Option<(usize, usize)> {
        None
    }
}

/// vLLM's DP prefill balancing: whether step `wave_step` of an attention-DP
/// group's wave is off the prefill cadence, so its ranks defer new prefills.
pub(crate) fn throttles_prefills(
    wave_step: u64,
    dp_size: u32,
    prefill_schedule_interval: usize,
) -> bool {
    let interval =
        u64::try_from(prefill_schedule_interval).expect("prefill schedule interval fits in u64");
    dp_size > 1 && !wave_step.is_multiple_of(interval)
}

/// Route one scheduler command to the method of `scheduler` that owns it.
pub(crate) fn apply_command<S: Scheduler + ?Sized>(
    scheduler: &mut S,
    command: SchedulerCommand,
    allow_immediate_admission: bool,
    now_ms: Option<f64>,
) -> anyhow::Result<SchedulerCommandEffects> {
    let handoff = match command {
        SchedulerCommand::Submit(request) => {
            return scheduler.add_request(request, allow_immediate_admission, now_ms);
        }
        SchedulerCommand::CancelRequest { request_id } => {
            return scheduler.finish_request(request_id, allow_immediate_admission, now_ms);
        }
        SchedulerCommand::SubmitHandoffPrefill {
            handoff_id,
            request,
        } => HandoffCommand::SubmitPrefill {
            handoff_id,
            request,
        },
        SchedulerCommand::ReleaseSource { handoff_id } => {
            HandoffCommand::ReleaseSource { handoff_id }
        }
        SchedulerCommand::CancelSource { handoff_id } => {
            HandoffCommand::CancelSource { handoff_id }
        }
        SchedulerCommand::ReserveDestination {
            handoff_id,
            request,
        } => HandoffCommand::ReserveDestination {
            handoff_id,
            request,
        },
        SchedulerCommand::ActivateDestination { handoff_id } => {
            HandoffCommand::ActivateDestination { handoff_id }
        }
        SchedulerCommand::CancelDestination { handoff_id } => {
            HandoffCommand::CancelDestination { handoff_id }
        }
    };
    scheduler.apply_handoff_command(handoff, allow_immediate_admission, now_ms)
}
