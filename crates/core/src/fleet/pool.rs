// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One pool generation: an AISim replay on its own thread, advanced in
//! lockstep with the fleet.

use std::collections::{HashMap, HashSet, VecDeque};
use std::mem;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, anyhow, bail};
use uuid::Uuid;

use crate::fleet::engine::{
    FleetPoolComposition, FleetScaling, PoolEngineConfig, RequestObservations, ScaleTarget,
};
use crate::replay::{
    DirectRequest, OfflineRuntimeEvidence, PerRequestRecord, ReplayCaptureOptions,
    ReplayDeterminism, ReplayEngineFactory, ReplayReport, ReplayScalingPolicy, ReplaySpec,
    ReplayTelemetryObserver, ReplayTelemetrySnapshot, ReplayTerminalStatus, ReplayWorkloadSource,
    Replayer,
};

/// Context handed to a pluggable [`FleetPoolRunner`] when starting one pool
/// generation's AISim replay (for example, to plug in Dynamo's KV-aware
/// `KvReplayComposition` as the pool's local router).
pub struct PoolReplayRequest {
    pub pool_id: String,
    pub generation: u64,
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
/// When omitted, [`crate::fleet::FleetReplayer`] runs AISim's built-in
/// round-robin [`FleetPoolComposition`].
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
    /// Run until `until_ms`, admitting these arrivals, which are all at or
    /// after the end of the previous window and before `until_ms`.
    Advance {
        until_ms: f64,
        arrivals: Vec<Arrival>,
    },
    /// Admit nothing more; finish what is in flight.
    Finish,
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

/// What a replay did during one window.
#[derive(Debug, Default)]
pub(crate) struct Progress {
    pub(crate) events: Vec<PoolEvent>,
    /// From the latest telemetry sample, if any yet.
    pub(crate) kv: Option<KvGauges>,
    /// Telemetry samples emitted during this window (streamed continuously).
    pub(crate) samples: Vec<ReplayTelemetrySnapshot>,
}

/// Full AISim-native artifacts harvested when a pool generation finishes.
#[derive(Debug, Default)]
pub(crate) struct PoolReplayArtifacts {
    pub(crate) per_request: Vec<PerRequestRecord>,
    pub(crate) runtime_evidence: OfflineRuntimeEvidence,
}

enum Message {
    Reached(Progress),
    Done(std::result::Result<(Progress, Box<PoolReplayArtifacts>), String>),
}

#[derive(Default)]
struct Shared {
    events: Vec<PoolEvent>,
    kv: Option<KvGauges>,
    samples: Vec<ReplayTelemetrySnapshot>,
}

impl Shared {
    fn take_progress(&mut self) -> Progress {
        Progress {
            events: mem::take(&mut self.events),
            kv: self.kv,
            samples: mem::take(&mut self.samples),
        }
    }
}

struct LockstepSource {
    commands: Receiver<Command>,
    messages: Sender<Message>,
    shared: Arc<Mutex<Shared>>,
    observations: RequestObservations,
    pending: VecDeque<Arrival>,
    until_ms: f64,
    finishing: bool,
    /// Requests that have emitted a token and not yet terminated.
    started: HashSet<Uuid>,
}

impl LockstepSource {
    fn accept(&mut self, command: Option<Command>) {
        match command {
            Some(Command::Advance { until_ms, arrivals }) => {
                self.until_ms = until_ms;
                self.pending.extend(arrivals);
            }
            Some(Command::Finish) | None => self.finishing = true,
        }
    }

    fn push(&self, event: PoolEvent) {
        self.shared.lock().unwrap().events.push(event);
    }
}

impl ReplayWorkloadSource for LockstepSource {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        let next_arrival = self.pending.front().map(|a| a.at_ms);
        if self.finishing {
            next_arrival
        } else {
            Some(next_arrival.map_or(self.until_ms, |at| at.min(self.until_ms)))
        }
    }

    fn pop_ready(&mut self, now_ms: f64, _cluster_in_flight: usize) -> Result<Vec<DirectRequest>> {
        if !self.finishing && now_ms >= self.until_ms {
            let progress = self.shared.lock().unwrap().take_progress();
            if self.messages.send(Message::Reached(progress)).is_err() {
                self.finishing = true;
            } else {
                let command = self.commands.recv().ok();
                self.accept(command);
            }
        }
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
        self.finishing && self.pending.is_empty()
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
    commands: Sender<Command>,
    messages: Receiver<Message>,
    thread: Option<JoinHandle<()>>,
    scale: Arc<ScaleTarget>,
    label: String,
}

impl PoolReplay {
    /// Start a replay of `engine`, idle until the first [`Self::advance`].
    pub(crate) fn spawn(
        pool_id: String,
        generation: u64,
        engine: &PoolEngineConfig,
        capture: PoolCaptureConfig,
        pool_runner: Option<Arc<dyn FleetPoolRunner>>,
    ) -> Result<Self> {
        let label = format!("{pool_id}#{generation}");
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
        Ok(Self {
            commands: command_tx,
            messages: message_rx,
            thread: Some(thread),
            scale,
            label,
        })
    }

    /// Release the window ending at `until_ms`. Collect the result with
    /// [`Self::progress`], so that all pools can run their windows at once.
    pub(crate) fn advance(&self, until_ms: f64, arrivals: Vec<Arrival>) -> Result<()> {
        self.commands
            .send(Command::Advance { until_ms, arrivals })
            .map_err(|_| anyhow!("pool {}: replay stopped early", self.label))
    }

    pub(crate) fn progress(&mut self) -> Result<Progress> {
        match self.messages.recv() {
            Ok(Message::Reached(progress)) => Ok(progress),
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

    /// Admit nothing more; let the replay finish its in-flight work in the
    /// background. [`Self::finish`] collects it.
    pub(crate) fn retire(&self) {
        self.scale.stop();
        let _ = self.commands.send(Command::Finish);
    }

    /// Finish in-flight work and return trailing events plus AISim telemetry artifacts.
    pub(crate) fn finish(mut self) -> Result<(Progress, PoolReplayArtifacts)> {
        self.retire();
        let mut tail = Progress::default();
        let mut artifacts = PoolReplayArtifacts::default();
        loop {
            match self.messages.recv() {
                Ok(Message::Reached(progress)) => {
                    tail.events.extend(progress.events);
                    tail.samples.extend(progress.samples);
                    tail.kv = progress.kv.or(tail.kv);
                }
                Ok(Message::Done(Ok((progress, done_artifacts)))) => {
                    tail.events.extend(progress.events);
                    tail.samples.extend(progress.samples);
                    tail.kv = progress.kv.or(tail.kv);
                    artifacts = *done_artifacts;
                    break;
                }
                Ok(Message::Done(Err(error))) => {
                    bail!("pool {}: replay failed: {error}", self.label)
                }
                Err(_) => break,
            }
        }
        self.join()?;
        Ok((tail, artifacts))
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
        self.scale.stop();
        let _ = self.commands.send(Command::Finish);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_replay(
    pool_id: String,
    generation: u64,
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
    let first = commands.recv().ok();
    let mut source = LockstepSource {
        commands,
        messages: messages.clone(),
        shared: Arc::clone(&shared),
        observations: Arc::clone(&observations),
        pending: VecDeque::new(),
        until_ms: 0.0,
        finishing: false,
        started: Default::default(),
    };
    source.accept(first);
    if source.finishing {
        return Ok((Progress::default(), PoolReplayArtifacts::default()));
    }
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
    let progress = guard.take_progress();
    drop(guard);
    Ok((
        progress,
        PoolReplayArtifacts {
            per_request: report.per_request,
            runtime_evidence: report.runtime_evidence,
        },
    ))
}
