// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One pool generation: an AISim replay on its own thread, advanced in
//! timestamp order with the fleet.

use std::collections::{HashMap, HashSet, VecDeque};
use std::mem;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, anyhow, bail};
use uuid::Uuid;

use crate::fleet::config::LocalRouter;
use crate::fleet::engine::{
    FleetPoolComposition, FleetScaling, PoolEngineConfig, RequestObservations, ScaleTarget,
};
use crate::replay::{
    DirectRequest, OfflineRuntimeEvidence, PerRequestRecord, ReplayCaptureOptions,
    ReplayClockCommand, ReplayDeterminism, ReplayEngineFactory, ReplayKvDelivery, ReplayKvTransfer,
    ReplayReport, ReplayScalingPolicy, ReplaySpec, ReplayTelemetryObserver,
    ReplayTelemetrySnapshot, ReplayTerminalStatus, ReplayWorkloadSource, Replayer,
};

/// Context handed to a pluggable [`FleetPoolRunner`] when starting one pool
/// generation's AISim replay (for example, to plug in Dynamo's KV-aware
/// `KvReplayComposition` as the pool's local router).
pub struct PoolReplayRequest {
    pub pool_id: String,
    pub generation: u64,
    pub local_router: LocalRouter,
    pub engine: PoolEngineConfig,
    pub spec: ReplaySpec,
    pub capture_opts: ReplayCaptureOptions,
    pub telemetry_interval_ms: f64,
    pub telemetry_observer: Box<dyn ReplayTelemetryObserver>,
    pub scaling: Box<dyn ReplayScalingPolicy>,
    pub observations: RequestObservations,
    pub source: Box<dyn ReplayWorkloadSource>,
}

/// Pluggable per-pool AISim replay runner (e.g. Dynamo KV-aware local router).
///
/// Used by pools that select [`LocalRouter::KvRouter`]. The implementation must
/// drive the provided source with `Replayer::run_with_source`. Round-robin
/// pools use Replay's built-in placement.
pub trait FleetPoolRunner: Send + Sync {
    fn run_pool(&self, req: PoolReplayRequest) -> Result<ReplayReport>;
}

/// A request reaching the pool at `at_ms`.
pub(crate) struct Arrival {
    pub(crate) at_ms: f64,
    pub(crate) request: DirectRequest,
}

/// Controls what AISim-native telemetry & evidence a [`PoolReplay`] captures.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PoolCaptureConfig {
    pub(crate) telemetry_interval_ms: f64,
    pub(crate) capture_samples: bool,
    pub(crate) capture_per_request: bool,
    pub(crate) capture_lifecycle_evidence: bool,
}

enum Command {
    Advance {
        at_ms: f64,
        arrivals: Vec<Arrival>,
        kv_deliveries: Vec<ReplayKvDelivery>,
    },
    Stop {
        at_ms: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum PoolEventKind {
    FirstToken,
    Finished {
        status: ReplayTerminalStatus,
        reused_input_tokens: Option<usize>,
        worker_id: Option<usize>,
    },
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PoolEvent {
    pub(crate) uuid: Uuid,
    pub(crate) at_ms: f64,
    pub(crate) kind: PoolEventKind,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct KvGauges {
    pub(crate) active_blocks: u64,
    pub(crate) total_blocks: u64,
}

/// What a replay did since yielding to Fleet at its last timestamp.
#[derive(Debug, Default)]
pub(crate) struct Progress {
    pub(crate) next_ms: Option<f64>,
    pub(crate) quiescent: bool,
    pub(crate) events: Vec<PoolEvent>,
    pub(crate) kv_transfers: Vec<ReplayKvTransfer>,
    /// From the latest telemetry sample, if any yet.
    pub(crate) kv: Option<KvGauges>,
    /// Telemetry samples emitted since the previous advancement.
    pub(crate) samples: Vec<ReplayTelemetrySnapshot>,
}

/// Full AISim-native artifacts harvested when a pool generation finishes.
#[derive(Debug, Default)]
pub(crate) struct PoolReplayArtifacts {
    pub(crate) per_request: Vec<PerRequestRecord>,
    pub(crate) runtime_evidence: OfflineRuntimeEvidence,
}

enum Message {
    Ready(Progress),
    Done(std::result::Result<(Progress, Box<PoolReplayArtifacts>), String>),
}

#[derive(Default)]
struct Shared {
    events: Vec<PoolEvent>,
    kv_transfers: Vec<ReplayKvTransfer>,
    kv: Option<KvGauges>,
    samples: Vec<ReplayTelemetrySnapshot>,
}

impl Shared {
    fn take_progress(&mut self, next_ms: Option<f64>, quiescent: bool) -> Progress {
        Progress {
            next_ms,
            quiescent,
            events: mem::take(&mut self.events),
            kv_transfers: mem::take(&mut self.kv_transfers),
            kv: self.kv,
            samples: mem::take(&mut self.samples),
        }
    }
}

struct FleetWorkloadSource {
    commands: Receiver<Command>,
    messages: Sender<Message>,
    shared: Arc<Mutex<Shared>>,
    observations: RequestObservations,
    pending: VecDeque<Arrival>,
    origin_ms: f64,
    external_kv_transport: bool,
    scale: Arc<ScaleTarget>,
    /// Requests that have emitted a token and not yet terminated.
    started: HashSet<Uuid>,
}

impl FleetWorkloadSource {
    fn push(&self, event: PoolEvent) {
        self.shared.lock().unwrap().events.push(event);
    }
}

impl ReplayWorkloadSource for FleetWorkloadSource {
    fn clock_origin_ms(&self) -> Option<f64> {
        Some(self.origin_ms)
    }

    fn coordinate_clock(
        &mut self,
        now_ms: f64,
        next_ms: Option<f64>,
        quiescent: bool,
    ) -> Result<ReplayClockCommand> {
        let progress = self
            .shared
            .lock()
            .unwrap()
            .take_progress(next_ms, quiescent);
        if self.messages.send(Message::Ready(progress)).is_err() {
            return Ok(ReplayClockCommand::Stop { at_ms: now_ms });
        }
        Ok(match self.commands.recv() {
            Ok(Command::Advance {
                at_ms,
                arrivals,
                kv_deliveries,
            }) => {
                if !arrivals.is_empty() {
                    self.pending.extend(arrivals);
                    self.pending
                        .make_contiguous()
                        .sort_by(|left, right| left.at_ms.total_cmp(&right.at_ms));
                }
                ReplayClockCommand::Advance {
                    at_ms,
                    scaling_ticks: self.scale.pending_count(),
                    kv_deliveries,
                }
            }
            Ok(Command::Stop { at_ms }) => ReplayClockCommand::Stop { at_ms },
            Err(_) => ReplayClockCommand::Stop { at_ms: now_ms },
        })
    }

    fn uses_external_kv_transport(&self) -> bool {
        self.external_kv_transport
    }

    fn on_kv_transfer(&mut self, transfer: ReplayKvTransfer) -> Result<()> {
        self.shared.lock().unwrap().kv_transfers.push(transfer);
        Ok(())
    }

    fn next_wakeup_ms(&mut self) -> Option<f64> {
        self.pending.front().map(|a| a.at_ms)
    }

    fn pop_ready(&mut self, now_ms: f64, _cluster_in_flight: usize) -> Result<Vec<DirectRequest>> {
        let mut ready = Vec::new();
        while self.pending.front().is_some_and(|a| a.at_ms <= now_ms) {
            ready.push(self.pending.pop_front().unwrap().request);
        }
        Ok(ready)
    }

    fn on_output_token(&mut self, uuid: Uuid, _token_id: u32, now_ms: f64) -> Result<()> {
        if self.started.insert(uuid) {
            self.push(PoolEvent {
                uuid,
                at_ms: now_ms,
                kind: PoolEventKind::FirstToken,
            });
        }
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        uuid: Uuid,
        now_ms: f64,
        status: ReplayTerminalStatus,
    ) -> Result<()> {
        self.started.remove(&uuid);
        let obs = self.observations.lock().unwrap().remove(&uuid);
        self.push(PoolEvent {
            uuid,
            at_ms: now_ms,
            kind: PoolEventKind::Finished {
                status,
                reused_input_tokens: obs.and_then(|o| o.reused_input_tokens),
                worker_id: obs.and_then(|o| o.worker_id),
            },
        });
        Ok(())
    }

    fn is_drained(&self) -> bool {
        false
    }
}

struct TelemetryObserver {
    shared: Arc<Mutex<Shared>>,
    capture_samples: bool,
}

impl ReplayTelemetryObserver for TelemetryObserver {
    fn on_sample(&mut self, snapshot: ReplayTelemetrySnapshot) -> anyhow::Result<()> {
        let mut kv = KvGauges::default();
        for rank in &snapshot.decode_scheduler_metrics {
            kv.active_blocks += rank.active_blocks;
            kv.total_blocks += rank.total_blocks;
        }
        let mut shared = self.shared.lock().unwrap();
        shared.kv = Some(kv);
        if self.capture_samples {
            shared.samples.push(snapshot);
        }
        Ok(())
    }
}

/// Handle to a pool generation's replay thread.
pub(crate) struct PoolReplay {
    commands: Option<Sender<Command>>,
    messages: Receiver<Message>,
    thread: Option<JoinHandle<()>>,
    scale: Arc<ScaleTarget>,
    label: String,
    next_ms: Option<f64>,
    quiescent: bool,
    kv_deliveries: Vec<ReplayKvDelivery>,
}

impl PoolReplay {
    /// Start a replay at the pool generation’s initial timestamp.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn(
        pool_id: String,
        generation: u64,
        origin_ms: f64,
        local_router: LocalRouter,
        engine: &PoolEngineConfig,
        external_kv_transport: bool,
        capture: PoolCaptureConfig,
        pool_runner: Option<Arc<dyn FleetPoolRunner>>,
    ) -> Result<Self> {
        let label = format!("{pool_id}#{generation}");
        let pool_runner = match local_router {
            LocalRouter::RoundRobin => None,
            LocalRouter::KvRouter => {
                Some(pool_runner.context("kv_router requires a FleetPoolRunner adapter")?)
            }
        };
        let spec = engine
            .replay_spec(capture.capture_per_request)
            .with_context(|| format!("pool {label}: invalid engine config"))?;
        let engine_cfg = engine.clone();
        let scale = Arc::new(ScaleTarget::default());
        let observations: RequestObservations = Arc::new(Mutex::new(HashMap::new()));
        let (command_tx, command_rx) = mpsc::channel();
        let (message_tx, message_rx) = mpsc::channel();
        let thread_scale = Arc::clone(&scale);
        let thread_pool_id = pool_id.clone();
        let thread = thread::Builder::new()
            .name(format!("fleet-sim-{label}"))
            .spawn(move || {
                let outcome = run_replay(
                    thread_pool_id,
                    generation,
                    origin_ms,
                    external_kv_transport,
                    local_router,
                    engine_cfg,
                    spec,
                    thread_scale,
                    observations,
                    command_rx,
                    &message_tx,
                    capture,
                    pool_runner,
                );
                let outcome = outcome
                    .map(|(progress, artifacts)| (progress, Box::new(artifacts)))
                    .map_err(|e| format!("{e:#}"));
                let _ = message_tx.send(Message::Done(outcome));
            })
            .context("spawn pool replay thread")?;
        let mut pool = Self {
            commands: Some(command_tx),
            messages: message_rx,
            thread: Some(thread),
            scale,
            label,
            next_ms: None,
            quiescent: false,
            kv_deliveries: Vec::new(),
        };
        let initial = pool.progress()?;
        anyhow::ensure!(
            initial.next_ms == Some(origin_ms),
            "pool {}: replay did not start at {origin_ms} ms",
            pool.label
        );
        Ok(pool)
    }

    pub(crate) fn next_ms(&self) -> Option<f64> {
        self.next_ms
    }

    pub(crate) fn is_quiescent(&self) -> bool {
        self.quiescent
    }

    pub(crate) fn has_pending_commands(&self) -> bool {
        self.scale.pending_count() > 0 || !self.kv_deliveries.is_empty()
    }

    pub(crate) fn queue_kv_delivery(&mut self, delivery: ReplayKvDelivery) {
        self.kv_deliveries.push(delivery);
    }

    pub(crate) fn advance(&mut self, at_ms: f64, arrivals: Vec<Arrival>) -> Result<()> {
        self.commands
            .as_ref()
            .context("pool replay already stopped")?
            .send(Command::Advance {
                at_ms,
                arrivals,
                kv_deliveries: mem::take(&mut self.kv_deliveries),
            })
            .map_err(|_| anyhow!("pool {}: replay stopped early", self.label))
    }

    pub(crate) fn progress(&mut self) -> Result<Progress> {
        match self.messages.recv() {
            Ok(Message::Ready(progress)) => {
                self.next_ms = progress.next_ms;
                self.quiescent = progress.quiescent;
                Ok(progress)
            }
            Ok(Message::Done(Err(error))) => bail!("pool {}: replay failed: {error}", self.label),
            Ok(Message::Done(Ok(_))) | Err(_) => {
                self.join()?;
                bail!("pool {}: replay stopped early", self.label)
            }
        }
    }

    pub(crate) fn set_workers(&self, engine: &PoolEngineConfig) {
        self.scale.request(engine);
    }

    /// Finalize Replay without executing work beyond the Fleet clock.
    pub(crate) fn finish(&mut self, at_ms: f64) -> Result<(Progress, PoolReplayArtifacts)> {
        let Some(commands) = self.commands.take() else {
            return Ok((Progress::default(), PoolReplayArtifacts::default()));
        };
        let _ = commands.send(Command::Stop { at_ms });
        let result = self.messages.recv();
        self.next_ms = None;
        self.join()?;
        match result {
            Ok(Message::Done(Ok((progress, artifacts)))) => Ok((progress, *artifacts)),
            Ok(Message::Done(Err(error))) => bail!("pool {}: replay failed: {error}", self.label),
            _ => bail!("pool {}: replay stopped without finalizing", self.label),
        }
    }

    fn join(&mut self) -> Result<()> {
        if let Some(thread) = self.thread.take() {
            thread
                .join()
                .map_err(|_| anyhow!("pool {}: replay thread panicked", self.label))?;
        }
        Ok(())
    }
}

impl Drop for PoolReplay {
    fn drop(&mut self) {
        self.commands.take();
        let _ = self.join();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_replay(
    pool_id: String,
    generation: u64,
    origin_ms: f64,
    external_kv_transport: bool,
    local_router: LocalRouter,
    engine: PoolEngineConfig,
    spec: ReplaySpec,
    scale: Arc<ScaleTarget>,
    observations: RequestObservations,
    commands: Receiver<Command>,
    messages: &Sender<Message>,
    capture: PoolCaptureConfig,
    pool_runner: Option<Arc<dyn FleetPoolRunner>>,
) -> Result<(Progress, PoolReplayArtifacts)> {
    let shared = Arc::new(Mutex::new(Shared::default()));
    let source = FleetWorkloadSource {
        commands,
        messages: messages.clone(),
        shared: Arc::clone(&shared),
        observations: Arc::clone(&observations),
        pending: VecDeque::new(),
        origin_ms,
        external_kv_transport,
        scale: Arc::clone(&scale),
        started: Default::default(),
    };
    let capture_opts = ReplayCaptureOptions {
        capture_per_request: capture.capture_per_request,
        capture_lifecycle_evidence: capture.capture_lifecycle_evidence,
        capture_canonical_evidence: false,
        determinism: ReplayDeterminism::Random,
    };
    let telemetry_observer: Box<dyn ReplayTelemetryObserver> = Box::new(TelemetryObserver {
        shared: Arc::clone(&shared),
        capture_samples: capture.capture_samples,
    });
    let report = if let Some(runner) = pool_runner {
        runner.run_pool(PoolReplayRequest {
            pool_id,
            generation,
            local_router,
            engine,
            spec,
            capture_opts,
            telemetry_interval_ms: capture.telemetry_interval_ms,
            telemetry_observer,
            scaling: Box::new(FleetScaling(scale)),
            observations,
            source: Box::new(source),
        })?
    } else {
        let composition = FleetPoolComposition {
            scale,
            observations,
        };
        Replayer::with_composition(spec, ReplayEngineFactory::default(), composition)?
            .with_capture_options(capture_opts)
            .with_telemetry_observer(capture.telemetry_interval_ms, telemetry_observer)?
            .run_with_source(Box::new(source))?
    };
    let mut guard = shared.lock().unwrap();
    let progress = guard.take_progress(None, false);
    drop(guard);
    Ok((
        progress,
        PoolReplayArtifacts {
            per_request: report.per_request,
            runtime_evidence: report.runtime_evidence,
        },
    ))
}
