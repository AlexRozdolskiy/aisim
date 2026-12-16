// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! [`VllmCore`] behind the scheduler interface.

use uuid::Uuid;

use super::VllmCore;
use crate::engine::common::protocols::DirectRequest;
use crate::engine::scheduler::interface::{HandoffCommand, Scheduler};
use crate::engine::scheduler::{
    EnginePassResult, MockerMetrics, SchedulerCommand, SchedulerCommandEffects,
    SchedulerLifecycleEvent,
};
use crate::engine::{HostCacheMetrics, IterationMs, KvEvent, RankWork};

// Every method is written out, so that a default of the interface never
// stands in for the core's own behavior.
#[deny(clippy::missing_trait_methods)]
impl Scheduler for VllmCore {
    fn add_request(
        &mut self,
        request: DirectRequest,
        allow_immediate_admission: bool,
        now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects> {
        self.apply_command_effects_at(
            SchedulerCommand::Submit(request),
            allow_immediate_admission,
            now_ms,
        )
    }

    fn finish_request(
        &mut self,
        request_id: Uuid,
        allow_immediate_admission: bool,
        now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects> {
        self.apply_command_effects_at(
            SchedulerCommand::CancelRequest { request_id },
            allow_immediate_admission,
            now_ms,
        )
    }

    fn has_requests(&self) -> bool {
        self.is_ready()
    }

    fn schedule(&mut self, now_ms: f64, throttle_prefills: bool) -> anyhow::Result<RankWork> {
        self.throttle_prefills = throttle_prefills;
        self.schedule_pass(None, now_ms)
    }

    fn update_from_output(&mut self, now_ms: f64) {
        self.complete_engine_boundary(now_ms);
    }

    fn make_stats(&self) -> MockerMetrics {
        self.mocker_metrics()
    }

    fn is_drained(&self) -> bool {
        VllmCore::is_drained(self)
    }

    fn waiting_for_external_command(&self) -> bool {
        VllmCore::waiting_for_external_command(self)
    }

    fn next_internal_deadline_ms(&self) -> Option<f64> {
        VllmCore::next_internal_deadline_ms(self)
    }

    fn process_internal_work(&mut self, now_ms: f64) {
        VllmCore::process_internal_work(self, now_ms);
    }

    fn resolve_pass(
        &mut self,
        iteration: Option<&IterationMs>,
    ) -> anyhow::Result<EnginePassResult> {
        VllmCore::resolve_pass(self, iteration)
    }

    fn drain_kv_events(&self) -> Vec<KvEvent> {
        VllmCore::drain_kv_events(self)
    }

    fn apply_handoff_command(
        &mut self,
        command: HandoffCommand,
        allow_immediate_admission: bool,
        now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects> {
        self.apply_command_effects_at(command.into(), allow_immediate_admission, now_ms)
    }

    fn retry_pending_destinations(&mut self) -> Vec<SchedulerLifecycleEvent> {
        VllmCore::retry_pending_destinations(self)
    }

    fn per_rank_host_cache_metrics(&self) -> Option<HostCacheMetrics> {
        VllmCore::per_rank_host_cache_metrics(self)
    }

    fn decode_load(&self) -> Option<(usize, usize)> {
        None
    }
}
