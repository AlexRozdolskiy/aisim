// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An external reactive workload drives Replay through the admission seam,
//! on aggregated and disaggregated topologies, with no Replay-authored requests.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU32;
use std::rc::Rc;
use std::sync::Arc;

use aisim_core::engine::{
    Backend, EncoderShape, EngineConfig, TimingModel, TimingModelConfig, VisionShape,
};
use aisim_core::replay::loadgen::{
    AgenticSnapshotOptions, ReplayRequestPayload, WorkloadDriver, load_agentic_mooncake,
};
use aisim_core::replay::{
    AgenticRuntimeIdentity, AggregatedRoundRobinPlacement, CURRENT_REPLAY_SPEC_VERSION,
    DirectRequest, EncoderSpec, NoEngineEvents, NoReplayMetadata, PerRequestRecord, Placement,
    PlacementDecision, PlacementEffects, PlacementPolicy, PoolRoundRobinPlacement,
    ReplayCaptureOptions, ReplayComposition, ReplayDeterminism, ReplayEngineConfig,
    ReplayEngineFactory, ReplayError, ReplayReport, ReplayRequestContext, ReplayResult,
    ReplayRuntimeInput, ReplayScalingDecision, ReplayScalingPolicy, ReplayScalingSnapshot,
    ReplaySpec, ReplayTelemetrySampleKind, ReplayTerminalStatus, ReplayTopology,
    ReplayWorkloadSource, Replayer, RoundRobinComposition, WorkerPoolSpec, WorkerTopology,
};
use uuid::Uuid;

const SESSIONS: u128 = 3;
const TURNS: u128 = 4;
const OUTPUT_TOKENS: usize = 3;

#[derive(Default)]
struct Log {
    tokens: HashMap<Uuid, usize>,
    terminals: HashMap<Uuid, (f64, ReplayTerminalStatus)>,
    quiescent: HashMap<Uuid, f64>,
    pops: Vec<f64>,
}

/// Closed loop: a session's next turn is ready the instant its previous turn ends.
struct ClosedLoop {
    ready: Vec<(u128, u128)>,
    outstanding: HashMap<Uuid, (u128, u128)>,
    log: Rc<RefCell<Log>>,
}

fn id(session: u128, turn: u128) -> Uuid {
    Uuid::from_u128(session * 1_000 + turn + 1)
}

impl ClosedLoop {
    fn new(log: Rc<RefCell<Log>>) -> Self {
        Self {
            ready: (0..SESSIONS).map(|session| (session, 0)).collect(),
            outstanding: HashMap::new(),
            log,
        }
    }
}

impl ReplayWorkloadSource for ClosedLoop {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        // Turns become ready only in reaction to feedback, which the loop delivers
        // in the same pass it then drains; only the initial turns need a wakeup.
        (!self.ready.is_empty() && self.log.borrow().pops.is_empty()).then_some(0.0)
    }

    fn pop_ready(&mut self, now_ms: f64, _in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        self.log.borrow_mut().pops.push(now_ms);
        Ok(std::mem::take(&mut self.ready)
            .into_iter()
            .map(|(session, turn)| {
                let uuid = id(session, turn);
                self.outstanding.insert(uuid, (session, turn));
                DirectRequest {
                    tokens: (0..8)
                        .map(|token| (session * 100 + turn * 10 + token) as u32)
                        .collect(),
                    max_output_tokens: OUTPUT_TOKENS,
                    uuid: Some(uuid),
                    replay_context: Some(ReplayRequestContext {
                        session_id: Some(format!("s{session}")),
                        turn_index: Some(turn as usize),
                        ..Default::default()
                    }),
                    ..Default::default()
                }
            })
            .collect())
    }

    fn on_output_token(
        &mut self,
        request_id: Uuid,
        _token_id: u32,
        _now_ms: f64,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.log.borrow().terminals.contains_key(&request_id),
            "token after terminal for {request_id}"
        );
        *self.log.borrow_mut().tokens.entry(request_id).or_default() += 1;
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        request_id: Uuid,
        now_ms: f64,
        status: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        let (session, turn) = self
            .outstanding
            .remove(&request_id)
            .ok_or_else(|| anyhow::anyhow!("unknown or duplicate terminal {request_id}"))?;
        self.log
            .borrow_mut()
            .terminals
            .insert(request_id, (now_ms, status));
        if turn + 1 < TURNS {
            self.ready.push((session, turn + 1));
        }
        Ok(())
    }

    fn on_quiescent(&mut self, request_id: Uuid, now_ms: f64) -> anyhow::Result<()> {
        self.log.borrow_mut().quiescent.insert(request_id, now_ms);
        Ok(())
    }

    fn is_drained(&self) -> bool {
        self.ready.is_empty() && self.outstanding.is_empty()
    }

    fn total_requests_hint(&self) -> usize {
        (SESSIONS * TURNS) as usize
    }
}

fn topologies() -> impl Iterator<Item = (Backend, bool)> {
    [Backend::Vllm, Backend::Sglang, Backend::Trtllm]
        .into_iter()
        .flat_map(|backend| [false, true].map(|disaggregated| (backend, disaggregated)))
}

fn spec_with(
    backend: Backend,
    disaggregated: bool,
    workers: usize,
    prefill_ms: f64,
    tune: impl FnOnce(&mut EngineConfig),
) -> ReplaySpec {
    let mut rank = EngineConfig::for_backend(backend);
    rank.block_size = 4;
    rank.num_gpu_blocks = 256;
    rank.max_num_seqs = 4;
    rank.max_num_batched_tokens = 64;
    rank.enable_prefix_caching = false;
    rank.timing_model = TimingModelConfig::Fixed {
        prefill_ms,
        decode_ms: 1.0,
    };
    if matches!(backend, Backend::Vllm | Backend::Trtllm) && prefill_ms == 0.0 {
        rank.async_scheduling = Some(false);
    }
    tune(&mut rank);
    // Prefill and decode roles inherit the shared rank when left unset.
    let engine = ReplayEngineConfig {
        rank,
        ..Default::default()
    };
    let pool = WorkerPoolSpec {
        initial_workers: workers,
        ..Default::default()
    };
    ReplaySpec {
        version: CURRENT_REPLAY_SPEC_VERSION,
        encoder: None,
        topology: if disaggregated {
            ReplayTopology::Disaggregated {
                prefill: pool.clone(),
                decode: pool,
                handoff_latency_ms: 1.0,
            }
        } else {
            ReplayTopology::aggregated(workers)
        },
        engine: serde_json::to_value(engine).unwrap(),
        adapters: Default::default(),
        max_sim_time_ms: None,
        max_in_flight: None,
        record_per_request: true,
        sla: Default::default(),
        requests: Vec::new(),
    }
}

fn spec(backend: Backend, disaggregated: bool) -> ReplaySpec {
    spec_with(backend, disaggregated, 1, 2.0, |_| {})
}

fn zero_prefill_spec(backend: Backend, disaggregated: bool) -> ReplaySpec {
    spec_with(backend, disaggregated, 1, 0.0, |_| {})
}

fn run_external(
    spec: ReplaySpec,
    source: impl ReplayWorkloadSource + 'static,
) -> ReplayResult<ReplayReport> {
    Replayer::new(spec, ReplayEngineFactory::new())
        .unwrap()
        .run_with_source(Box::new(source))
}

fn run_native(spec: ReplaySpec, requests: impl Into<VecDeque<DirectRequest>>) -> ReplayReport {
    Replayer::new(spec, ReplayEngineFactory::new())
        .unwrap()
        .with_runtime_input(ReplayRuntimeInput::Requests(requests.into()))
        .run()
        .unwrap()
}

fn record(report: &ReplayReport, ordinal: u128) -> &PerRequestRecord {
    report
        .per_request
        .iter()
        .find(|record| record.uuid == Uuid::from_u128(ordinal).to_string())
        .unwrap()
}

fn direct_request(
    ordinal: u128,
    max_output_tokens: usize,
    arrival_ms: Option<f64>,
) -> DirectRequest {
    DirectRequest {
        tokens: vec![ordinal as u32; 8],
        uuid: Some(Uuid::from_u128(ordinal)),
        max_output_tokens,
        arrival_timestamp_ms: arrival_ms,
        ..Default::default()
    }
}

#[test]
fn external_closed_loop_reacts_at_the_same_instant_on_every_topology() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let log = Rc::new(RefCell::new(Log::default()));
        let report = run_external(spec(backend, disaggregated), ClosedLoop::new(log.clone()))
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let log = log.borrow();
        let records: HashMap<String, _> = report
            .per_request
            .iter()
            .map(|record| (record.uuid.clone(), record))
            .collect();
        assert_eq!(records.len(), (SESSIONS * TURNS) as usize, "{label}");
        assert_eq!(log.terminals.len(), records.len(), "{label}");
        for session in 0..SESSIONS {
            for turn in 0..TURNS {
                let uuid = id(session, turn);
                let record = records[&uuid.to_string()];
                let (terminal_ms, status) = log.terminals[&uuid];
                assert_eq!(status, ReplayTerminalStatus::Completed, "{label} {uuid}");
                assert_eq!(terminal_ms, record.terminal_time_ms, "{label} {uuid}");
                assert_eq!(record.output_length, OUTPUT_TOKENS, "{label} {uuid}");
                assert_eq!(log.tokens[&uuid], record.output_length, "{label} {uuid}");
                assert!(
                    log.quiescent.contains_key(&uuid),
                    "{label} {uuid} quiescence"
                );
                if turn > 0 {
                    let previous = records[&id(session, turn - 1).to_string()];
                    assert_eq!(
                        record.arrival_time_ms, previous.terminal_time_ms,
                        "{label}: turn {turn} of session {session} must arrive at the \
                             instant its predecessor ended"
                    );
                } else {
                    assert_eq!(record.arrival_time_ms, 0.0, "{label} {uuid}");
                }
            }
        }
        assert!(
            log.pops.windows(2).all(|pair| pair[0] <= pair[1]),
            "{label}: drain instants must not regress"
        );
    }
}

#[test]
fn external_source_refuses_competing_inputs() {
    let log = Rc::new(RefCell::new(Log::default()));
    let mut with_cap = spec(Backend::Vllm, false);
    with_cap.max_in_flight = Some(2);
    let error = run_external(with_cap, ClosedLoop::new(log.clone())).unwrap_err();
    assert!(error.to_string().contains("max_in_flight"), "{error}");

    let mut with_limit = spec(Backend::Vllm, false);
    with_limit.max_sim_time_ms = Some(10.0);
    let error = run_external(with_limit, ClosedLoop::new(log)).unwrap_err();
    assert!(error.to_string().contains("max_sim_time_ms"), "{error}");
}

#[test]
fn replayer_stays_send() {
    fn assert_send<T: Send>() {}
    assert_send::<Replayer>();
}

#[rstest::rstest]
fn external_source_refuses_detokenization_latency(#[values(false, true)] disaggregated: bool) {
    let log = Rc::new(RefCell::new(Log::default()));
    let error = Replayer::new(
        spec(Backend::Vllm, disaggregated),
        ReplayEngineFactory::new(),
    )
    .unwrap()
    .with_detokenization(1, 10.0, 0.0)
    .unwrap()
    .run_with_source(Box::new(ClosedLoop::new(log)))
    .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("detokenization latency"), "{message}");
    assert!(message.contains("with_detokenization"), "{message}");
}

/// Submits request 1, then request 2 as soon as request 1's first token arrives.
#[derive(Default)]
struct TokenReactive {
    started: bool,
    token_seen: bool,
    successor_emitted: bool,
    terminals: usize,
}

impl ReplayWorkloadSource for TokenReactive {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        (!self.started).then_some(0.0)
    }

    fn pop_ready(&mut self, _now_ms: f64, _in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        let ordinal: u128 = if !self.started {
            self.started = true;
            1
        } else if self.token_seen && !self.successor_emitted {
            self.successor_emitted = true;
            2
        } else {
            return Ok(Vec::new());
        };
        Ok(vec![token_reactive_request(ordinal, None)])
    }

    fn on_output_token(
        &mut self,
        request_id: Uuid,
        _token_id: u32,
        _now_ms: f64,
    ) -> anyhow::Result<()> {
        if request_id == Uuid::from_u128(1) {
            self.token_seen = true;
        }
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        _request_id: Uuid,
        _now_ms: f64,
        _status: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        self.terminals += 1;
        Ok(())
    }

    fn is_drained(&self) -> bool {
        self.terminals == 2
    }
}

fn token_reactive_request(ordinal: u128, arrival_ms: Option<f64>) -> DirectRequest {
    direct_request(ordinal, if ordinal == 1 { 3 } else { 1 }, arrival_ms)
}

fn admission_ms(report: &ReplayReport, ordinal: u128) -> (f64, f64) {
    let record = record(report, ordinal);
    let admitted = record.prefill_admit_ms.or(record.first_admit_ms).unwrap();
    (record.arrival_time_ms, admitted)
}

#[test]
fn token_triggered_submission_is_admitted_like_a_native_arrival() {
    let mut failures = Vec::new();
    for (backend, disaggregated) in topologies() {
        let external = run_external(
            zero_prefill_spec(backend, disaggregated),
            TokenReactive::default(),
        )
        .unwrap();
        let (arrival, external_admitted) = admission_ms(&external, 2);
        let first_token = record(&external, 1).first_token_ms;
        assert_eq!(Some(arrival), first_token, "{backend:?} {disaggregated}");
        let native = run_native(
            zero_prefill_spec(backend, disaggregated),
            [
                token_reactive_request(1, Some(0.0)),
                token_reactive_request(2, Some(arrival)),
            ],
        );
        let (_, native_admitted) = admission_ms(&native, 2);
        println!(
            "{backend:?} disaggregated={disaggregated}: arrival {arrival}; external admitted {external_admitted}, native admitted {native_admitted}"
        );
        if external_admitted != native_admitted {
            failures.push((backend, disaggregated, external_admitted, native_admitted));
        }
    }
    assert!(
        failures.is_empty(),
        "token-triggered submissions were admitted later than native arrivals: {failures:?}"
    );
}

#[test]
fn external_source_refuses_belady_and_a_second_request_input() {
    let log = Rc::new(RefCell::new(Log::default()));
    let mut belady = spec(Backend::Vllm, false);
    belady.engine["kv_eviction_policy"] = serde_json::json!("belady");
    let error = run_external(belady, ClosedLoop::new(log.clone())).unwrap_err();
    assert!(error.to_string().contains("belady"), "{error}");

    let mut authored = spec(Backend::Vllm, false);
    authored.requests = serde_json::from_value(serde_json::json!([{
        "id": "authored",
        "arrival_time_ms": 0.0,
        "input_tokens": 8,
        "output_tokens": 1,
    }]))
    .unwrap();
    let error = run_external(authored, ClosedLoop::new(log.clone())).unwrap_err();
    assert!(
        error.to_string().contains("another request input"),
        "{error}"
    );

    let error = Replayer::new(spec(Backend::Vllm, false), ReplayEngineFactory::new())
        .unwrap()
        .with_runtime_input(ReplayRuntimeInput::Requests(VecDeque::from([
            token_reactive_request(9, Some(0.0)),
        ])))
        .run_with_source(Box::new(ClosedLoop::new(log)))
        .unwrap_err();
    assert!(
        error.to_string().contains("another request input"),
        "{error}"
    );
}

/// A source that breaks one clause of the contract in a scripted way.
#[derive(Clone, Copy, Debug)]
enum Fault {
    /// Submits at 0 ms, then keeps its wakeup at the instant it was stepped.
    NonAdvancing,
    /// Submits at 5 ms, then wakes at 1 ms.
    Rewind,
    /// Submits at 0 ms, then wakes at a NaN instant.
    NonFinite,
    /// Submits at 0 ms, then wakes at an infinite instant.
    Infinite,
    /// Wakes first at -1 ms, before the run's first instant.
    InitialPast,
    /// Never wakes and never drains.
    Stall,
    /// Submits one request, then after it ends neither wakes nor drains.
    StallAfterWork,
    /// Resubmits the uuid of a request that already completed.
    ReusedUuid,
}

struct Faulty {
    fault: Fault,
    steps: usize,
    last_step_ms: f64,
    submitted: usize,
    outstanding: usize,
}

impl Faulty {
    fn new(fault: Fault) -> Self {
        Self {
            fault,
            steps: 0,
            last_step_ms: f64::NAN,
            submitted: 0,
            outstanding: 0,
        }
    }
}

impl ReplayWorkloadSource for Faulty {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        let first = self.steps == 0;
        match self.fault {
            Fault::NonAdvancing => Some(if first { 0.0 } else { self.last_step_ms }),
            Fault::Rewind => Some(if first { 5.0 } else { 1.0 }),
            Fault::NonFinite => Some(if first { 0.0 } else { f64::NAN }),
            Fault::Infinite => Some(if first { 0.0 } else { f64::INFINITY }),
            Fault::InitialPast => Some(-1.0),
            Fault::Stall => None,
            Fault::StallAfterWork | Fault::ReusedUuid => first.then_some(0.0),
        }
    }

    fn pop_ready(&mut self, now_ms: f64, _in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        self.steps += 1;
        self.last_step_ms = now_ms;
        // The uuid-reusing source submits its one uuid again once it ends.
        let limit = if matches!(self.fault, Fault::ReusedUuid) {
            2
        } else {
            1
        };
        if matches!(self.fault, Fault::Stall) || self.submitted == limit || self.outstanding > 0 {
            return Ok(Vec::new());
        }
        self.submitted += 1;
        self.outstanding += 1;
        Ok(vec![direct_request(1, 1, None)])
    }

    fn on_output_token(&mut self, _: Uuid, _: u32, _: f64) -> anyhow::Result<()> {
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        _: Uuid,
        _: f64,
        _: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        self.outstanding -= 1;
        Ok(())
    }

    /// Every source but the stalling ones finishes cleanly once its requests
    /// complete, so a missing check yields a successful report.
    fn is_drained(&self) -> bool {
        match self.fault {
            Fault::Stall | Fault::StallAfterWork => false,
            Fault::ReusedUuid => self.submitted == 2 && self.outstanding == 0,
            _ => self.steps > 0 && self.outstanding == 0,
        }
    }
}

#[test]
fn external_source_contract_violations_fail_the_run() {
    for (fault, expected) in [
        (
            Fault::NonAdvancing,
            "returned 0 ms after a step at 0 ms; a wakeup must be None or finite and \
             strictly later",
        ),
        (Fault::Rewind, "returned 1 ms after a step at 5 ms"),
        (Fault::NonFinite, "returned NaN ms after a step at 0 ms"),
        (Fault::Infinite, "returned inf ms after a step at 0 ms"),
        (Fault::InitialPast, "returned -1 ms before the first step"),
        (
            Fault::Stall,
            "stalled at 0 ms: not drained, with nothing in flight and no wakeup",
        ),
        (Fault::StallAfterWork, "not drained, with nothing in flight"),
        (Fault::ReusedUuid, "reused request uuid"),
    ] {
        for disaggregated in [false, true] {
            let label = format!("{fault:?} disaggregated={disaggregated}");
            let error = run_external(spec(Backend::Vllm, disaggregated), Faulty::new(fault))
                .map(|report| format!("{label}: ran to a report: {:?}", report.request_counts))
                .unwrap_err();
            let message = format!("{error:#}");
            assert!(message.contains(expected), "{label}: {message}");
            assert!(
                matches!(error, ReplayError::WorkloadSource(_)),
                "{label}: a source fault must be classified as the source's: {error:?}"
            );
        }
    }
}

/// Telemetry must not sample between ready workers' pass starts.
#[test]
fn external_reaction_point_does_not_change_telemetry_samples() {
    let mut spec = zero_prefill_spec(Backend::Vllm, false);
    spec.topology = ReplayTopology::aggregated(2);
    let external = Replayer::new(spec.clone(), ReplayEngineFactory::new())
        .unwrap()
        .with_telemetry_capture(1.0)
        .unwrap()
        .run_with_source(Box::new(OpenLoop::new(
            VecDeque::from([
                direct_request(1, 1, Some(1.0)),
                direct_request(2, 1, Some(1.0)),
            ]),
            [],
        )))
        .unwrap();
    let native = Replayer::new(spec, ReplayEngineFactory::new())
        .unwrap()
        .with_telemetry_capture(1.0)
        .unwrap()
        .with_runtime_input(ReplayRuntimeInput::Requests(VecDeque::from([
            direct_request(1, 1, Some(1.0)),
            direct_request(2, 1, Some(1.0)),
        ])))
        .run()
        .unwrap();
    let samples = |report: &ReplayReport| {
        serde_json::to_value(&report.telemetry.as_ref().unwrap().samples).unwrap()
    };
    assert_eq!(samples(&external), samples(&native));
}

#[rstest::rstest]
#[case::shared(" shared ", Some(1))]
#[case::blank(" \t", None)]
fn disaggregated_running_sessions_use_authored_conversation_ids(
    #[case] second_conversation: &str,
    #[case] expected_prefill: Option<usize>,
) {
    let request = |ordinal, arrival_ms, conversation: &str| {
        let mut request = direct_request(ordinal, 12, Some(arrival_ms));
        request.replay_context = Some(ReplayRequestContext {
            agentic: Some(AgenticRuntimeIdentity {
                request_id: ordinal.to_string(),
                play_id: "play".into(),
                conversation_id: conversation.into(),
                lane_id: Some("lane".into()),
                root_id: None,
                parent_id: None,
                cache_id: None,
                lineage: None,
            }),
            ..Default::default()
        });
        request
    };
    let report = Replayer::new(
        spec_with(Backend::Vllm, true, 1, 4.0, |_| {}),
        ReplayEngineFactory::new(),
    )
    .unwrap()
    .with_telemetry_capture(1.0)
    .unwrap()
    .run_with_source(Box::new(OpenLoop::new(
        VecDeque::from([
            request(1, 0.0, "shared"),
            request(2, 5.0, second_conversation),
        ]),
        [],
    )))
    .unwrap();
    let capture = report.telemetry.unwrap();
    assert!(capture.samples.iter().any(|row| {
        let sample = &row.sample;
        if !(6.0..9.0).contains(&sample.sampled_at_ms) {
            return false;
        }
        let counts = sample.running_sessions.as_ref().unwrap();
        counts.fleet_running_sessions == expected_prefill
            && counts
                .workers
                .iter()
                .map(|worker| (worker.role, worker.worker_id, worker.running_sessions))
                .eq([("prefill", 0, expected_prefill), ("decode", 0, Some(1))])
    }));
}

#[rstest::rstest]
fn running_sessions_report_unknown_for_synthetic_legacy_agentic_ids(
    #[values(false, true)] disaggregated: bool,
    #[values(None, Some("agentic-session"))] session_id: Option<&str>,
    #[values(false, true)] snapshot: bool,
) {
    let file = tempfile::NamedTempFile::new().unwrap();
    let mut row = serde_json::json!({
        "request_id": "request",
        "input_length": 8,
        "output_length": 12,
        "hash_ids": [0, 1],
    });
    if let Some(session_id) = session_id {
        row["session_id"] = session_id.into();
    }
    std::fs::write(file.path(), row.to_string()).unwrap();
    let graph = load_agentic_mooncake(file.path(), 4).unwrap();
    let driver = if snapshot {
        let prepared = graph
            .into_prepared_snapshots(1, AgenticSnapshotOptions::seeded(0))
            .unwrap();
        let mut probe =
            WorkloadDriver::new_agentic_snapshots(prepared.clone(), 4, true, 1.0).unwrap();
        let ready = probe.pop_ready(0.0, 1);
        let context = ready[0].request.replay_context.as_ref().unwrap();
        let conversation_id = &context.agentic.as_ref().unwrap().conversation_id;
        assert_eq!(context.session_id(), Some(conversation_id.as_str()));
        WorkloadDriver::new_agentic_snapshots(prepared, 4, true, 1.0).unwrap()
    } else {
        WorkloadDriver::new_agentic_trace(graph, 4).unwrap()
    };
    let report = Replayer::new(
        spec(Backend::Vllm, disaggregated),
        ReplayEngineFactory::new(),
    )
    .unwrap()
    .with_runtime_input(ReplayRuntimeInput::Workload(driver))
    .with_telemetry_capture(1.0)
    .unwrap()
    .run()
    .unwrap();
    let capture = report.telemetry.unwrap();
    let busy = capture
        .samples
        .iter()
        .find(|row| row.sample.sampled_at_ms == 1.0)
        .unwrap();
    assert_eq!(
        busy.sample
            .running_sessions
            .as_ref()
            .unwrap()
            .fleet_running_sessions,
        session_id.map(|_| 1)
    );
}

#[test]
fn sglang_running_sessions_include_the_forward_awaiting_observation() {
    let spec = spec_with(Backend::Sglang, false, 1, 10.0, |rank| {
        rank.sglang.host_loop = true;
    });
    let request = DirectRequest {
        replay_context: Some(ReplayRequestContext {
            session_id: Some("session".into()),
            ..Default::default()
        }),
        ..direct_request(1, 1, Some(0.0))
    };
    let report = Replayer::new(spec, ReplayEngineFactory::new())
        .unwrap()
        .with_runtime_input(ReplayRuntimeInput::Requests(VecDeque::from([request])))
        .with_telemetry_capture(1.0)
        .unwrap()
        .run()
        .unwrap();
    let capture = report.telemetry.unwrap();
    // The first forward produces the only output token at 10 ms.
    for ms in 1..=10 {
        let row = capture
            .samples
            .iter()
            .find(|row| row.sample.sampled_at_ms == f64::from(ms))
            .unwrap();
        let counts = row.sample.running_sessions.as_ref().unwrap();
        let expected = Some(usize::from(ms < 10));
        assert_eq!(counts.fleet_running_sessions, expected, "sample at {ms} ms");
        assert_eq!(
            counts.workers[0].running_sessions, expected,
            "sample at {ms} ms"
        );
    }
}

struct Failing {
    in_pop: bool,
    popped: bool,
}

impl ReplayWorkloadSource for Failing {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        (!self.popped).then_some(0.0)
    }

    fn pop_ready(&mut self, _now_ms: f64, _in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        anyhow::ensure!(!self.in_pop, "intentional source error");
        if self.popped {
            return Ok(Vec::new());
        }
        self.popped = true;
        Ok(vec![direct_request(1, 1, None)])
    }

    fn on_output_token(&mut self, _: Uuid, _: u32, _: f64) -> anyhow::Result<()> {
        anyhow::bail!("intentional source error")
    }

    fn on_causal_terminal(
        &mut self,
        _: Uuid,
        _: f64,
        _: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn is_drained(&self) -> bool {
        false
    }
}

#[test]
fn source_errors_are_classified_as_workload_source_failures() {
    for in_pop in [true, false] {
        for disaggregated in [false, true] {
            let label = format!("in_pop={in_pop} disaggregated={disaggregated}");
            let error = run_external(
                spec(Backend::Vllm, disaggregated),
                Failing {
                    in_pop,
                    popped: false,
                },
            )
            .unwrap_err();
            assert!(
                matches!(&error, ReplayError::WorkloadSource(message)
                    if message.contains("intentional source error")),
                "{label}: {error:?}"
            );
        }
    }
}

/// Session-tagged request for the rejection-reaction scenario. Request 1 is
/// too large for the engine's KV capacity and is rejected at admission.
fn session_request(ordinal: u128, session: &str, arrival_ms: Option<f64>) -> DirectRequest {
    DirectRequest {
        tokens: vec![ordinal as u32; if ordinal == 1 { 4_096 } else { 8 }],
        replay_context: Some(ReplayRequestContext {
            session_id: Some(session.into()),
            turn_index: Some(0),
            ..Default::default()
        }),
        ..direct_request(ordinal, 2, arrival_ms)
    }
}

/// Announces request 1 (session `a`, rejected) and request 2 (session `b`)
/// for `at_ms`, then reacts to request 1's rejection at that instant with the
/// `reactions` in session `b`, all at once or one per pop.
struct RejectionReactive {
    at_ms: f64,
    reactions: Vec<u128>,
    one_per_pop: bool,
    started: bool,
    rejected: bool,
    terminals: usize,
    /// Terminals the run ends with: requests 1 and 2 plus every reaction.
    total: usize,
}

impl RejectionReactive {
    fn new(at_ms: f64, reactions: Vec<u128>, one_per_pop: bool) -> Self {
        let total = 2 + reactions.len();
        Self {
            at_ms,
            reactions,
            one_per_pop,
            started: false,
            rejected: false,
            terminals: 0,
            total,
        }
    }
}

impl ReplayWorkloadSource for RejectionReactive {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        (!self.started).then_some(self.at_ms)
    }

    fn pop_ready(&mut self, now_ms: f64, _in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        if !self.started {
            if now_ms < self.at_ms {
                return Ok(Vec::new());
            }
            self.started = true;
            return Ok(vec![
                session_request(1, "a", None),
                session_request(2, "b", None),
            ]);
        }
        if !self.rejected || self.reactions.is_empty() {
            return Ok(Vec::new());
        }
        let count = if self.one_per_pop {
            1
        } else {
            self.reactions.len()
        };
        Ok(self
            .reactions
            .drain(..count)
            .map(|ordinal| session_request(ordinal, "b", None))
            .collect())
    }

    fn on_output_token(&mut self, _: Uuid, _: u32, _: f64) -> anyhow::Result<()> {
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        request_id: Uuid,
        _now_ms: f64,
        status: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        if request_id == Uuid::from_u128(1) {
            anyhow::ensure!(
                status != ReplayTerminalStatus::Completed,
                "the oversized request must be rejected for this scenario"
            );
            self.rejected = true;
        }
        self.terminals += 1;
        Ok(())
    }

    fn is_drained(&self) -> bool {
        self.started && self.reactions.is_empty() && self.terminals == self.total
    }
}

fn two_worker_affinity_spec(backend: Backend, disaggregated: bool) -> ReplaySpec {
    let mut spec = spec(backend, disaggregated);
    spec.adapters.placement.config = serde_json::json!({ "session_affinity": true });
    match &mut spec.topology {
        ReplayTopology::Disaggregated { prefill, .. } => prefill.initial_workers = 2,
        topology => *topology = ReplayTopology::aggregated(2),
    }
    spec
}

/// A reaction to a rejection on one worker joins the pass another worker
/// starts at that same instant, as a native arrival would: on disaggregated
/// runs the rejection is delivered inside the prefill drive loop.
#[test]
fn rejection_reaction_joins_another_workers_same_instant_pass() {
    // (announcement instant, reactions, one reaction per pop)
    let scenarios: [(f64, &[u128], bool); 3] = [
        (0.0, &[3], false),
        // A fulfilled announcement must not make a later reaction look announced.
        (1.0, &[3], false),
        // Reactions returned one per pop each keep the hold.
        (1.0, &[3, 4], true),
    ];
    let mut failures = Vec::new();
    for (at_ms, reactions, one_per_pop) in scenarios {
        for (backend, disaggregated) in topologies() {
            let label = format!(
                "{backend:?} disaggregated={disaggregated} at={at_ms} reactions={reactions:?} \
                     one_per_pop={one_per_pop}"
            );
            let external = run_external(
                two_worker_affinity_spec(backend, disaggregated),
                RejectionReactive::new(at_ms, reactions.to_vec(), one_per_pop),
            )
            .unwrap_or_else(|error| panic!("{label}: {error}"));
            // Time-align each native successor with its external arrival so
            // the comparison isolates admission.
            let mut native_requests = vec![
                session_request(1, "a", Some(at_ms)),
                session_request(2, "b", Some(at_ms)),
            ];
            for &ordinal in reactions {
                let (arrival, _) = admission_ms(&external, ordinal);
                native_requests.push(session_request(ordinal, "b", Some(arrival)));
            }
            let native = run_native(
                two_worker_affinity_spec(backend, disaggregated),
                native_requests,
            );
            for &ordinal in reactions {
                let actual = admission_ms(&external, ordinal);
                let expected = admission_ms(&native, ordinal);
                println!("{label} request {ordinal}: external {actual:?}, native {expected:?}");
                if actual != expected {
                    failures.push((label.clone(), ordinal, actual, expected));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "rejection reactions were admitted later than native arrivals: {failures:#?}"
    );
}

/// Pre-pass dispatch exposes the rejection before the native telemetry boundary,
/// so its same-instant reaction must be included in that interval's arrivals.
#[test]
fn telemetry_counts_reactions_settled_before_its_native_drain_boundary() {
    for backend in [Backend::Vllm, Backend::Sglang, Backend::Trtllm] {
        let spec = two_worker_affinity_spec(backend, true);
        let external = Replayer::new(spec.clone(), ReplayEngineFactory::new())
            .unwrap()
            .with_telemetry_capture(1.0)
            .unwrap()
            .run_with_source(Box::new(RejectionReactive::new(1.0, vec![3], false)))
            .unwrap();
        let (arrival, _) = admission_ms(&external, 3);
        assert_eq!(arrival, 1.0, "{backend:?}: the reaction lands at 1 ms");
        let native = Replayer::new(spec, ReplayEngineFactory::new())
            .unwrap()
            .with_telemetry_capture(1.0)
            .unwrap()
            .with_runtime_input(ReplayRuntimeInput::Requests(VecDeque::from([
                session_request(1, "a", Some(1.0)),
                session_request(2, "b", Some(1.0)),
                session_request(3, "b", Some(arrival)),
            ])))
            .run()
            .unwrap();
        assert_eq!(
            admission_ms(&external, 3),
            admission_ms(&native, 3),
            "{backend:?}"
        );
        let arrivals_at_one = |report: &ReplayReport| {
            serde_json::to_value(&report.telemetry.as_ref().unwrap().samples)
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .find(|sample| sample["sampled_at_ms"] == 1.0)
                .unwrap()["traffic"]["arriving_requests"]
                .clone()
        };
        assert_eq!(arrivals_at_one(&external), 3, "{backend:?}");
        assert_eq!(arrivals_at_one(&native), 3, "{backend:?}");
    }
}

fn open_loop_spec(
    backend: Backend,
    disaggregated: bool,
    workers: usize,
    prefill_ms: f64,
    prefix_caching: bool,
) -> ReplaySpec {
    spec_with(backend, disaggregated, workers, prefill_ms, |rank| {
        rank.num_gpu_blocks = 64;
        rank.max_num_seqs = 3;
        rank.max_num_batched_tokens = 32;
        rank.enable_prefix_caching = prefix_caching;
    })
}

/// Bursts at identical instants, shared prefixes and varied lengths, so the
/// tight engine capacity queues work in placement.
fn open_loop_trace() -> VecDeque<DirectRequest> {
    let arrivals = [
        0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 5.0, 5.0, 5.0, 5.0, 8.0,
    ];
    arrivals
        .iter()
        .enumerate()
        .map(|(index, &arrival_ms)| {
            let prefix = (index % 3) as u32 * 1_000;
            let len = 8 + (index * 5) % 20;
            DirectRequest {
                tokens: (0..len as u32)
                    .map(|token| {
                        if token < 8 {
                            prefix + token
                        } else {
                            50_000 + index as u32 * 100 + token
                        }
                    })
                    .collect(),
                max_output_tokens: 1 + (index * 7) % 6,
                uuid: Some(Uuid::from_u128(index as u128 + 1)),
                arrival_timestamp_ms: Some(arrival_ms),
                ..Default::default()
            }
        })
        .collect()
}

/// Replays a fixed open-loop trace, never reacting to feedback, optionally
/// also waking at `idle` instants with nothing to submit.
struct OpenLoop {
    pending: VecDeque<DirectRequest>,
    idle: VecDeque<f64>,
    outstanding: usize,
}

impl OpenLoop {
    fn new(pending: VecDeque<DirectRequest>, idle: impl IntoIterator<Item = f64>) -> Self {
        Self {
            pending,
            idle: idle.into_iter().collect(),
            outstanding: 0,
        }
    }
}

impl ReplayWorkloadSource for OpenLoop {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        let arrival = self
            .pending
            .front()
            .and_then(|request| request.arrival_timestamp_ms);
        match (arrival, self.idle.front().copied()) {
            (Some(arrival), Some(idle)) => Some(arrival.min(idle)),
            (arrival, idle) => arrival.or(idle),
        }
    }

    fn pop_ready(&mut self, now_ms: f64, _in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        while self.idle.front().is_some_and(|idle| *idle <= now_ms) {
            self.idle.pop_front();
        }
        let mut ready = Vec::new();
        while self
            .pending
            .front()
            .is_some_and(|request| request.arrival_timestamp_ms <= Some(now_ms))
        {
            ready.push(self.pending.pop_front().unwrap());
        }
        self.outstanding += ready.len();
        Ok(ready)
    }

    fn on_output_token(&mut self, _: Uuid, _: u32, _: f64) -> anyhow::Result<()> {
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        _: Uuid,
        _: f64,
        _: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        self.outstanding -= 1;
        Ok(())
    }

    fn is_drained(&self) -> bool {
        self.pending.is_empty() && self.idle.is_empty() && self.outstanding == 0
    }
}

/// Round-robin placement with a scaling policy that wants a second prefill
/// worker whenever its tick sees prefill forward-pass snapshots.
#[derive(Default)]
struct FpmScaling;

impl ReplayComposition for FpmScaling {
    type Metadata = <RoundRobinComposition as ReplayComposition>::Metadata;
    type Observation = <RoundRobinComposition as ReplayComposition>::Observation;
    type AggregatedPlacement = <RoundRobinComposition as ReplayComposition>::AggregatedPlacement;
    type DisaggregatedPlacement =
        <RoundRobinComposition as ReplayComposition>::DisaggregatedPlacement;

    fn create_aggregated_placement(
        &mut self,
        dp_size: u32,
        topology: Vec<WorkerTopology>,
    ) -> anyhow::Result<Self::AggregatedPlacement> {
        RoundRobinComposition::default().create_aggregated_placement(dp_size, topology)
    }

    fn create_disaggregated_placements(
        &mut self,
        prefill_dp_size: u32,
        prefill_topology: Vec<WorkerTopology>,
        decode_dp_size: u32,
        decode_topology: Vec<WorkerTopology>,
    ) -> anyhow::Result<(Self::DisaggregatedPlacement, Self::DisaggregatedPlacement)> {
        RoundRobinComposition::default().create_disaggregated_placements(
            prefill_dp_size,
            prefill_topology,
            decode_dp_size,
            decode_topology,
        )
    }

    fn take_scaling_policy(&mut self) -> anyhow::Result<Option<Box<dyn ReplayScalingPolicy>>> {
        Ok(Some(Box::new(FpmScaling)))
    }
}

impl ReplayScalingPolicy for FpmScaling {
    fn initial_tick_ms(&mut self) -> anyhow::Result<f64> {
        Ok(1.0)
    }

    fn on_tick(
        &mut self,
        snapshot: ReplayScalingSnapshot,
    ) -> anyhow::Result<ReplayScalingDecision> {
        Ok(ReplayScalingDecision {
            target_prefill: Some(if snapshot.prefill_fpm.is_empty() {
                1
            } else {
                2
            }),
            target_decode: None,
            next_tick_ms: (snapshot.now_ms < 8.0).then_some(snapshot.now_ms + 0.5),
        })
    }
}

/// Scaling must see forward-pass snapshots at native drain boundaries.
#[test]
fn announced_work_under_scaling_matches_native() {
    let mut failures = Vec::new();
    for (backend, disaggregated) in topologies() {
        for startup_delay_ms in [0.0, 0.5, 2.0] {
            let label =
                format!("{backend:?} disaggregated={disaggregated} delay={startup_delay_ms}");
            let mut spec = spec_with(backend, disaggregated, 1, 0.0, |_| {});
            match &mut spec.topology {
                ReplayTopology::Disaggregated {
                    prefill, decode, ..
                } => {
                    prefill.startup_delay_ms = startup_delay_ms;
                    decode.startup_delay_ms = startup_delay_ms;
                }
                ReplayTopology::Aggregated { workers } => {
                    workers.startup_delay_ms = startup_delay_ms;
                }
            }
            let trace: VecDeque<_> = (1..=12)
                .map(|ordinal| {
                    direct_request(ordinal, 3, Some(if ordinal <= 2 { 1.0 } else { 1.5 }))
                })
                .collect();
            let external =
                Replayer::with_composition(spec.clone(), ReplayEngineFactory::new(), FpmScaling)
                    .unwrap()
                    .with_telemetry_capture(0.5)
                    .unwrap()
                    .run_with_source(Box::new(OpenLoop::new(trace.clone(), [])))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
            let native = Replayer::with_composition(spec, ReplayEngineFactory::new(), FpmScaling)
                .unwrap()
                .with_telemetry_capture(0.5)
                .unwrap()
                .with_runtime_input(ReplayRuntimeInput::Requests(trace))
                .run()
                .unwrap();
            for ordinal in 1..=12 {
                let actual = serde_json::to_value(record(&external, ordinal)).unwrap();
                let expected = serde_json::to_value(record(&native, ordinal)).unwrap();
                if actual != expected {
                    failures.push(format!("{label} request {ordinal}: {actual} != {expected}"));
                    break;
                }
            }
            let samples = |report: &ReplayReport| {
                serde_json::to_value(&report.telemetry.as_ref().unwrap().samples).unwrap()
            };
            if samples(&external) != samples(&native) {
                failures.push(format!("{label}: telemetry samples differ"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "announced work diverged from native under scaling: {failures:#?}"
    );
}

#[test]
fn open_loop_trace_through_the_seam_matches_native_records() {
    let records = |report: &ReplayReport| {
        let mut records: Vec<_> = report
            .per_request
            .iter()
            .map(|record| serde_json::to_value(record).unwrap())
            .collect();
        records.sort_by_key(|record| record["uuid"].as_str().unwrap().to_string());
        records
    };
    let mut mismatches = Vec::new();
    for (backend, disaggregated) in topologies() {
        for workers in [1, 2] {
            for prefill_ms in [0.0, 2.0] {
                for prefix_caching in [false, true] {
                    let spec =
                        open_loop_spec(backend, disaggregated, workers, prefill_ms, prefix_caching);
                    let native = run_native(spec.clone(), open_loop_trace());
                    let native_records = records(&native);
                    for idle in [&[][..], &[0.5, 1.25, 3.0, 4.0, 6.5, 7.0, 9.0, 60.0]] {
                        let label = format!(
                            "{backend:?} disaggregated={disaggregated} workers={workers} \
                             prefill_ms={prefill_ms} prefix_caching={prefix_caching} \
                             idle={idle:?}"
                        );
                        let external = run_external(
                            spec.clone(),
                            OpenLoop::new(open_loop_trace(), idle.iter().copied()),
                        )
                        .unwrap_or_else(|error| panic!("{label}: {error:?}"));
                        let external_records = records(&external);
                        assert_eq!(
                            (native_records.len(), external_records.len()),
                            (open_loop_trace().len(), open_loop_trace().len()),
                            "{label}: every trace request must produce a record on both sides"
                        );
                        if native_records != external_records {
                            mismatches.push(label);
                        }
                    }
                }
            }
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:#?}");
}

/// Canonical determinism rewrites request IDs to ordinals, but an external
/// source owns identity, so the combination is refused instead of bypassed.
#[test]
fn external_source_refuses_canonical_determinism() {
    let error = Replayer::new(spec(Backend::Vllm, false), ReplayEngineFactory::new())
        .unwrap()
        .with_capture_options(ReplayCaptureOptions {
            determinism: ReplayDeterminism::CanonicalV1,
            ..Default::default()
        })
        .run_with_source(Box::new(OpenLoop::new(
            VecDeque::from([
                direct_request(1, 1, Some(1.0)),
                direct_request(2, 1, Some(1.0)),
            ]),
            [],
        )))
        .unwrap_err();
    assert!(
        matches!(&error, ReplayError::InvalidSpec(message) if message.contains("CanonicalV1")),
        "{error:?}"
    );
}

/// Panics expose composition side effects before source validation.
struct HostileComposition;

impl ReplayComposition for HostileComposition {
    type Metadata = <RoundRobinComposition as ReplayComposition>::Metadata;
    type Observation = <RoundRobinComposition as ReplayComposition>::Observation;
    type AggregatedPlacement = <RoundRobinComposition as ReplayComposition>::AggregatedPlacement;
    type DisaggregatedPlacement =
        <RoundRobinComposition as ReplayComposition>::DisaggregatedPlacement;

    fn create_aggregated_placement(
        &mut self,
        _dp_size: u32,
        _topology: Vec<WorkerTopology>,
    ) -> anyhow::Result<Self::AggregatedPlacement> {
        unreachable!("an invalid external-source run must not construct a runtime")
    }

    fn create_disaggregated_placements(
        &mut self,
        _prefill_dp_size: u32,
        _prefill_topology: Vec<WorkerTopology>,
        _decode_dp_size: u32,
        _decode_topology: Vec<WorkerTopology>,
    ) -> anyhow::Result<(Self::DisaggregatedPlacement, Self::DisaggregatedPlacement)> {
        unreachable!("an invalid external-source run must not construct a runtime")
    }

    fn set_determinism(&mut self, _determinism: ReplayDeterminism) -> ReplayResult<()> {
        panic!("an invalid external-source run must not configure its composition")
    }
}

#[test]
fn invalid_external_source_does_not_invoke_composition_determinism() {
    let mut invalid = spec(Backend::Vllm, false);
    invalid.max_in_flight = Some(1);
    let error = Replayer::with_composition(invalid, ReplayEngineFactory::new(), HostileComposition)
        .unwrap()
        .run_with_source(Box::new(OpenLoop::new(
            VecDeque::from([
                direct_request(1, 1, Some(1.0)),
                direct_request(2, 1, Some(1.0)),
            ]),
            [],
        )))
        .unwrap_err();
    assert!(
        matches!(&error, ReplayError::InvalidSpec(message) if message.contains("max_in_flight")),
        "{error:?}"
    );
}

/// Empty wakeups bracket one request and keep the source live after completion.
struct TimerDriven {
    wakeups: VecDeque<f64>,
    /// `(instant, requests submitted)` for every step.
    steps: Rc<RefCell<Vec<(f64, usize)>>>,
    submitted: bool,
    outstanding: usize,
}

impl TimerDriven {
    fn new(steps: Rc<RefCell<Vec<(f64, usize)>>>) -> Self {
        Self {
            wakeups: VecDeque::from([1.0, 2.0, 3.0, 40.0]),
            steps,
            submitted: false,
            outstanding: 0,
        }
    }
}

impl ReplayWorkloadSource for TimerDriven {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        self.wakeups.front().copied()
    }

    fn pop_ready(&mut self, now_ms: f64, _in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        while self.wakeups.front().is_some_and(|wakeup| *wakeup <= now_ms) {
            self.wakeups.pop_front();
        }
        let ready = if now_ms == 3.0 && !self.submitted {
            self.submitted = true;
            self.outstanding += 1;
            vec![direct_request(1, 3, None)]
        } else {
            Vec::new()
        };
        self.steps.borrow_mut().push((now_ms, ready.len()));
        Ok(ready)
    }

    fn on_output_token(&mut self, _: Uuid, _: u32, _: f64) -> anyhow::Result<()> {
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        _: Uuid,
        _: f64,
        _: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        self.outstanding -= 1;
        Ok(())
    }

    fn is_drained(&self) -> bool {
        self.submitted && self.outstanding == 0 && self.wakeups.is_empty()
    }
}

#[test]
fn empty_wakeups_are_legal_and_leave_engine_timing_unchanged() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let steps = Rc::new(RefCell::new(Vec::new()));
        let external = run_external(
            spec(backend, disaggregated),
            TimerDriven::new(steps.clone()),
        )
        .unwrap_or_else(|error| panic!("{label}: {error:?}"));
        let native = run_native(
            spec(backend, disaggregated),
            [direct_request(1, 3, Some(3.0))],
        );
        assert_eq!(
            serde_json::to_value(record(&external, 1)).unwrap(),
            serde_json::to_value(record(&native, 1)).unwrap(),
            "{label}"
        );
        let steps = steps.borrow();
        let empty_wakeups: Vec<f64> = steps
            .iter()
            .filter(|(at_ms, submitted)| *submitted == 0 && [1.0, 2.0, 40.0].contains(at_ms))
            .map(|(at_ms, _)| *at_ms)
            .collect();
        assert_eq!(empty_wakeups, [1.0, 2.0, 40.0], "{label}: {steps:?}");
        assert_eq!(steps.iter().filter(|(_, n)| *n > 0).count(), 1, "{label}");
    }
}

/// A due periodic interval must not be relabeled Final when the source drains.
#[test]
fn final_empty_wakeup_emits_the_due_periodic_telemetry_sample() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let steps = Rc::new(RefCell::new(Vec::new()));
        let report = Replayer::new(spec(backend, disaggregated), ReplayEngineFactory::new())
            .unwrap()
            .with_telemetry_capture(10.0)
            .unwrap()
            .run_with_source(Box::new(TimerDriven::new(steps)))
            .unwrap_or_else(|error| panic!("{label}: {error:?}"));
        let telemetry = report.telemetry.as_ref().unwrap();
        let at_final_wakeup: Vec<_> = telemetry
            .samples
            .iter()
            .filter(|row| row.sample.sampled_at_ms == 40.0)
            .collect();
        assert_eq!(at_final_wakeup.len(), 1, "{label}");
        assert_eq!(
            at_final_wakeup[0].sample.kind,
            ReplayTelemetrySampleKind::Periodic,
            "{label}"
        );
    }
}

/// Resubmits a fresh, oversized request every time the last one is rejected,
/// all at the same instant, so the clock can never advance.
#[derive(Default)]
struct EndlessRetry {
    next: u128,
    started: bool,
    retry_pending: bool,
}

impl ReplayWorkloadSource for EndlessRetry {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        (!self.started).then_some(0.0)
    }

    fn pop_ready(&mut self, _now_ms: f64, _in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        if self.started && !self.retry_pending {
            return Ok(Vec::new());
        }
        self.started = true;
        self.retry_pending = false;
        self.next += 1;
        Ok(vec![DirectRequest {
            tokens: vec![1; 4_096],
            ..direct_request(self.next, 1, None)
        }])
    }

    fn on_output_token(&mut self, _: Uuid, _: u32, _: f64) -> anyhow::Result<()> {
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        _: Uuid,
        _: f64,
        status: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            status != ReplayTerminalStatus::Completed,
            "the oversized request must be rejected for this scenario"
        );
        self.retry_pending = true;
        Ok(())
    }

    fn is_drained(&self) -> bool {
        false
    }
}

#[test]
fn a_same_instant_reaction_loop_exhausts_the_step_budget() {
    for disaggregated in [false, true] {
        let error = Replayer::new(
            spec(Backend::Vllm, disaggregated),
            ReplayEngineFactory::new(),
        )
        .unwrap()
        .with_max_source_steps_per_instant(NonZeroU32::new(64).unwrap())
        .run_with_source(Box::new(EndlessRetry::default()))
        .unwrap_err();
        assert!(
            matches!(&error, ReplayError::ResourceLimited(message)
                if message.contains("step budget")
                    && message.contains("64 steps at instant 0 ms")),
            "disaggregated={disaggregated}: {error:?}"
        );
    }
}

struct RankedRequest {
    request: Option<DirectRequest>,
}

impl ReplayWorkloadSource for RankedRequest {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        self.request.is_some().then_some(0.0)
    }

    fn pop_ready(&mut self, _now_ms: f64, _in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        Ok(self.request.take().into_iter().collect())
    }

    fn on_output_token(&mut self, _: Uuid, _: u32, _: f64) -> anyhow::Result<()> {
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        _: Uuid,
        _: f64,
        _: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn is_drained(&self) -> bool {
        self.request.is_none()
    }
}

/// Ranks a source names are checked like spec ranks, before placement; like a
/// spec request, a prefill rank on an aggregated topology is ignored.
#[test]
fn source_request_ranks_are_validated_at_admission() {
    let ranked = |preferred: Option<u32>, prefill: Option<u32>| DirectRequest {
        preferred_dp_rank: preferred,
        preferred_prefill_dp_rank: prefill,
        ..direct_request(1, 1, None)
    };
    for (label, disaggregated, request, expected) in [
        (
            "aggregated rank out of range",
            false,
            ranked(Some(5), None),
            "rank 5 is out of range",
        ),
        (
            "prefill rank out of range",
            true,
            ranked(None, Some(5)),
            "rank 5 is out of range",
        ),
        (
            "decode rank out of range",
            true,
            ranked(Some(5), None),
            "rank 5 is out of range",
        ),
    ] {
        let error = run_external(
            spec(Backend::Vllm, disaggregated),
            RankedRequest {
                request: Some(request),
            },
        )
        .unwrap_err();
        assert!(
            matches!(&error, ReplayError::WorkloadSource(message) if message.contains(expected)),
            "{label}: {error:?}"
        );
    }
    let report = run_external(
        spec(Backend::Vllm, false),
        RankedRequest {
            request: Some(ranked(None, Some(7))),
        },
    )
    .expect("an aggregated run ignores a prefill rank, as for spec requests");
    assert_eq!(report.request_counts.completed_requests, 1);
}

/// One step: its instant, whether it had seen request 1's terminal, and the
/// ordinals it submitted.
type ProbeStep = (f64, bool, Vec<u128>);

/// Submits request 1 at 0 ms and request 2 at a wakeup at `wakeup_ms`, the
/// instant request 1 ends, and request 3 in reaction to request 1's terminal.
/// Logs, for every step, its instant and whether it had seen that terminal.
struct PhaseProbe {
    wakeup_ms: f64,
    next: VecDeque<(f64, u128)>,
    terminal_seen: bool,
    reacted: bool,
    terminals: usize,
    steps: Rc<RefCell<Vec<ProbeStep>>>,
}

impl ReplayWorkloadSource for PhaseProbe {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        self.next.front().map(|(at_ms, _)| *at_ms)
    }

    fn pop_ready(&mut self, now_ms: f64, _in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        let mut ordinals = Vec::new();
        while self.next.front().is_some_and(|(at_ms, _)| *at_ms <= now_ms) {
            ordinals.push(self.next.pop_front().unwrap().1);
        }
        if self.terminal_seen && !self.reacted {
            self.reacted = true;
            ordinals.push(3);
        }
        self.steps
            .borrow_mut()
            .push((now_ms, self.terminal_seen, ordinals.clone()));
        Ok(ordinals
            .into_iter()
            .map(|ordinal| direct_request(ordinal, 2, None))
            .collect())
    }

    fn on_output_token(&mut self, _: Uuid, _: u32, _: f64) -> anyhow::Result<()> {
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        request_id: Uuid,
        now_ms: f64,
        _: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        if request_id == Uuid::from_u128(1) {
            anyhow::ensure!(now_ms == self.wakeup_ms, "request 1 ended at {now_ms} ms");
            self.terminal_seen = true;
        }
        self.terminals += 1;
        Ok(())
    }

    fn is_drained(&self) -> bool {
        self.terminals == 3
    }
}

/// Coincident wakeups must submit before seeing the engine terminal; only the
/// following step can react to it.
#[test]
fn the_wakeup_step_precedes_settlement_and_reactions_follow_it() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let alone = run_native(
            spec(backend, disaggregated),
            [direct_request(1, 2, Some(0.0))],
        );
        let wakeup_ms = record(&alone, 1).terminal_time_ms;
        let steps = Rc::new(RefCell::new(Vec::new()));
        let external = run_external(
            spec(backend, disaggregated),
            PhaseProbe {
                wakeup_ms,
                next: VecDeque::from([(0.0, 1), (wakeup_ms, 2)]),
                terminal_seen: false,
                reacted: false,
                terminals: 0,
                steps: steps.clone(),
            },
        )
        .unwrap_or_else(|error| panic!("{label}: {error:?}"));
        let at_wakeup: Vec<_> = steps
            .borrow()
            .iter()
            .filter(|(at_ms, ..)| *at_ms == wakeup_ms)
            .cloned()
            .collect();
        assert_eq!(
            at_wakeup,
            [(wakeup_ms, false, vec![2]), (wakeup_ms, true, vec![3])],
            "{label}: the wakeup step precedes settlement and the reaction follows it"
        );
        let native = run_native(
            spec(backend, disaggregated),
            [
                direct_request(1, 2, Some(0.0)),
                direct_request(2, 2, Some(wakeup_ms)),
                direct_request(3, 2, Some(wakeup_ms)),
            ],
        );
        for ordinal in 1..=3 {
            assert_eq!(
                serde_json::to_value(record(&external, ordinal)).unwrap(),
                serde_json::to_value(record(&native, ordinal)).unwrap(),
                "{label} request {ordinal}"
            );
        }
    }
}

/// Two workers with session affinity: requests 1 and 2 pin session `a` to
/// worker 0 and `b` to worker 1. At 10 ms the source submits `burst`; the
/// first feedback (token or terminal) for trigger 11, on worker 0, brings a
/// reaction for worker 1, and that for trigger 21, on worker 1, a reaction
/// for worker 0. Both triggers' feedback comes from their pass starts.
struct PassStartOrder {
    burst: Vec<(u128, &'static str, usize)>,
    /// Terminals the run ends with: two pinning requests, the burst and two
    /// reactions.
    total: usize,
    steps: usize,
    terminals: usize,
    triggered: Vec<u128>,
    reactions: Vec<u128>,
    /// Every trigger, step submission and terminal, in order.
    log: Rc<RefCell<Vec<String>>>,
}

const TRIGGER_A: u128 = 11;
const TRIGGER_B: u128 = 21;
const REACTION_FOR_A: u128 = 13;
const REACTION_FOR_B: u128 = 23;

impl PassStartOrder {
    fn new(burst: Vec<(u128, &'static str, usize)>, log: Rc<RefCell<Vec<String>>>) -> Self {
        Self {
            total: burst.len() + 4,
            burst,
            steps: 0,
            terminals: 0,
            triggered: Vec::new(),
            reactions: Vec::new(),
            log,
        }
    }

    fn feedback(&mut self, ordinal: u128, now_ms: f64) {
        let reaction = match ordinal {
            TRIGGER_A => REACTION_FOR_B,
            TRIGGER_B => REACTION_FOR_A,
            _ => return,
        };
        if !self.triggered.contains(&ordinal) {
            self.triggered.push(ordinal);
            self.log
                .borrow_mut()
                .push(format!("trigger {ordinal} at {now_ms}"));
            self.reactions.push(reaction);
        }
    }
}

impl ReplayWorkloadSource for PassStartOrder {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        match self.steps {
            0 => Some(0.0),
            1 if self.terminals == 2 => Some(10.0),
            _ => None,
        }
    }

    fn pop_ready(&mut self, now_ms: f64, _in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        let requests: Vec<(u128, &str, usize)> = if self.steps == 0 {
            self.steps += 1;
            vec![(1, "a", 8), (2, "b", 8)]
        } else if self.steps == 1 && now_ms == 10.0 {
            self.steps += 1;
            std::mem::take(&mut self.burst)
        } else {
            self.reactions
                .drain(..)
                .map(|ordinal| {
                    let session = if ordinal == REACTION_FOR_A { "a" } else { "b" };
                    (ordinal, session, 8)
                })
                .collect()
        };
        if !requests.is_empty() {
            self.log.borrow_mut().push(format!(
                "submit {:?} at {now_ms}",
                requests
                    .iter()
                    .map(|(ordinal, ..)| *ordinal)
                    .collect::<Vec<_>>()
            ));
        }
        Ok(requests
            .into_iter()
            .map(|(ordinal, session, tokens)| DirectRequest {
                tokens: vec![ordinal as u32; tokens],
                replay_context: Some(ReplayRequestContext {
                    session_id: Some(session.into()),
                    turn_index: Some(0),
                    ..Default::default()
                }),
                ..direct_request(ordinal, 3, None)
            })
            .collect())
    }

    fn on_output_token(&mut self, request_id: Uuid, _: u32, now_ms: f64) -> anyhow::Result<()> {
        self.feedback(request_id.as_u128(), now_ms);
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        request_id: Uuid,
        now_ms: f64,
        _: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        self.terminals += 1;
        self.feedback(request_id.as_u128(), now_ms);
        self.log
            .borrow_mut()
            .push(format!("terminal {} at {now_ms}", request_id.as_u128()));
        Ok(())
    }

    fn is_drained(&self) -> bool {
        self.terminals == self.total
    }
}

/// Zero-duration prefill exposes feedback at pass start. A reaction can join
/// worker 1's unstarted pass but cannot change worker 0's committed decode pass.
/// Disaggregated prefill feedback is covered by the rejection-reaction test.
#[test]
fn passes_start_in_ascending_worker_order_and_reactions_join_only_later_ones() {
    let mut failures = Vec::new();
    for backend in [Backend::Vllm, Backend::Sglang, Backend::Trtllm] {
        let label = format!("{backend:?}");
        let mut spec = zero_prefill_spec(backend, false);
        spec.adapters.placement.config = serde_json::json!({ "session_affinity": true });
        spec.topology = ReplayTopology::aggregated(2);
        let burst = vec![(TRIGGER_A, "a", 8), (TRIGGER_B, "b", 8)];
        let log = Rc::new(RefCell::new(Vec::new()));
        let report = run_external(spec, PassStartOrder::new(burst, log.clone()))
            .unwrap_or_else(|error| panic!("{label}: {error:?}"));
        let log = log.borrow();
        let position = |entry: String| log.iter().position(|logged| *logged == entry);
        let ordered = [
            position(format!("trigger {TRIGGER_A} at 10")),
            position(format!("submit [{REACTION_FOR_B}] at 10")),
            position(format!("trigger {TRIGGER_B} at 10")),
            position(format!("submit [{REACTION_FOR_A}] at 10")),
        ];
        let admitted_b = admission_ms(&report, REACTION_FOR_B);
        let admitted_a = admission_ms(&report, REACTION_FOR_A);
        println!("{label}: for b {admitted_b:?}, for a {admitted_a:?}; {log:?}");
        if ordered.iter().any(Option::is_none) || !ordered.is_sorted() {
            failures.push(format!(
                "{label}: worker 0 must start first and the source react before worker 1 \
                 starts: {log:?}"
            ));
        }
        if admitted_b != (10.0, 10.0) {
            failures.push(format!(
                "{label}: must join worker 1's pass: {admitted_b:?}"
            ));
        }
        if admitted_a.0 != 10.0 || admitted_a.1 <= 10.0 {
            failures.push(format!(
                "{label}: must miss worker 0's started pass: {admitted_a:?}"
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn trtllm_adp_placement_requires_aggregated_trtllm_workers() {
    for (backend, disaggregated) in topologies() {
        let mut spec = spec(backend, disaggregated);
        spec.adapters.placement.config = serde_json::json!({"load_balance_method": "trtllm_adp"});
        let result = Replayer::new(spec, ReplayEngineFactory::new());
        if backend == Backend::Trtllm && !disaggregated {
            assert!(result.is_ok(), "{backend:?} {disaggregated}");
        } else {
            let error = result.err().unwrap().to_string();
            assert!(
                error.contains(
                    "trtllm_adp is supported only for aggregated workers with backend=trtllm"
                ),
                "{backend:?} {disaggregated}: {error}"
            );
        }
    }
}

// Fixed 2 ms prefill and 1 ms decode. No MTP or prefix reuse.
#[rstest::rstest]
#[case::serial(Some(false), [(0.0, 2.0), (0.0, 2.0), (2.0, 5.0), (5.0, 8.0)])]
#[case::overlap(None, [(0.0, 2.0), (0.0, 2.0), (3.0, 6.0), (6.0, 9.0)])]
fn trtllm_overlap_default_changes_admission_under_kv_pressure(
    #[case] async_scheduling: Option<bool>,
    #[case] expected: [(f64, f64); 4],
) {
    let spec = spec_with(Backend::Trtllm, false, 1, 2.0, |rank| {
        rank.async_scheduling = async_scheduling;
        rank.num_gpu_blocks = 9;
    });
    // Completion footprints are 4, 3, 2 and 3 blocks, in request order.
    // Request 3 fits while the initial pair runs, but overlap commits a
    // 1 ms decode pass before it arrives. Request 4 needs the blocks of
    // request 2, which finishes in the first decode pass. Those blocks
    // are available after the mixed pass in both schedules: at 5 ms in
    // serial replay or 6 ms after the additional committed pass.
    let mut long = direct_request(1, 12, Some(0.0));
    long.tokens.truncate(4);
    let mut mid_pass = direct_request(3, 2, Some(0.5));
    mid_pass.tokens.truncate(4);
    let report = run_native(
        spec,
        [
            long,
            direct_request(2, 2, Some(0.0)),
            mid_pass,
            direct_request(4, 4, Some(0.75)),
        ],
    );
    assert_eq!(report.request_counts.completed_requests, 4);
    let admission_and_first_token = [1, 2, 3, 4].map(|id| {
        let record = record(&report, id);
        (
            record.first_admit_ms.unwrap(),
            record.first_token_ms.unwrap(),
        )
    });
    println!("(admission ms, first token ms): {admission_and_first_token:?}");
    assert_eq!(admission_and_first_token, expected);
}

#[rstest::rstest]
#[case::adp("trtllm_adp", 1)]
#[case::round_robin("round_robin", 0)]
fn trtllm_adp_reuses_the_rank_of_a_completed_request(
    #[case] load_balance_method: &str,
    #[case] replacement_rank: u32,
) {
    let mut spec = spec(Backend::Trtllm, false);
    spec.engine["dp_size"] = serde_json::json!(2);
    spec.adapters.placement.config =
        serde_json::json!({"load_balance_method": load_balance_method});
    let report = run_native(
        spec,
        [
            direct_request(1, 8, Some(0.0)),
            direct_request(2, 1, Some(0.0)),
            direct_request(3, 1, Some(3.0)),
        ],
    );
    assert_eq!(report.request_counts.completed_requests, 3);
    let [long, short, replacement] = [1, 2, 3].map(|id| record(&report, id));
    assert!(short.terminal_time_ms < replacement.arrival_time_ms);
    assert!(replacement.arrival_time_ms < long.terminal_time_ms);
    let ranks = [long, short, replacement].map(|request| request.routing_history[0].dp_rank);
    assert_eq!(ranks, [Some(0), Some(1), Some(replacement_rank)]);
}

/// What a cancelling source saw; requests are named by their ordinal.
#[derive(Default, Debug)]
struct CancelLog {
    /// `(request, instant)` of every output token.
    tokens: Vec<(u128, f64)>,
    /// `(request, instant, status)` of every client-visible terminal.
    terminals: Vec<(u128, f64, ReplayTerminalStatus)>,
    /// `(request, instant)` of every quiescence.
    quiescent: Vec<(u128, f64)>,
    /// `(instant, cluster_in_flight)` of every step.
    steps: Vec<(f64, usize)>,
}

/// Submits and cancels requests at scripted instants, and cancels in reaction
/// to a request's n-th output token. Drained once every request is quiescent.
#[derive(Default)]
struct Canceller {
    submissions: VecDeque<(f64, DirectRequest)>,
    cancellations: VecDeque<(f64, Vec<u128>)>,
    /// `(request, n, cancelled)`: cancel `cancelled` on `request`'s n-th token.
    on_token: Vec<(u128, usize, Vec<u128>)>,
    due: Vec<Uuid>,
    live: usize,
    log: Rc<RefCell<CancelLog>>,
}

impl Canceller {
    fn submit(mut self, at_ms: f64, request: DirectRequest) -> Self {
        self.submissions.push_back((at_ms, request));
        self
    }

    fn cancel(mut self, at_ms: f64, requests: impl IntoIterator<Item = u128>) -> Self {
        self.cancellations
            .push_back((at_ms, requests.into_iter().collect()));
        self
    }

    fn cancel_on_token(
        mut self,
        request: u128,
        nth: usize,
        cancelled: impl IntoIterator<Item = u128>,
    ) -> Self {
        self.on_token
            .push((request, nth, cancelled.into_iter().collect()));
        self
    }

    fn log(&self) -> Rc<RefCell<CancelLog>> {
        self.log.clone()
    }
}

impl ReplayWorkloadSource for Canceller {
    fn next_wakeup_ms(&mut self) -> Option<f64> {
        let submission = self.submissions.front().map(|(at_ms, _)| *at_ms);
        let cancellation = self.cancellations.front().map(|(at_ms, _)| *at_ms);
        match (submission, cancellation) {
            (Some(left), Some(right)) => Some(left.min(right)),
            (left, right) => left.or(right),
        }
    }

    fn pop_ready(&mut self, now_ms: f64, in_flight: usize) -> anyhow::Result<Vec<DirectRequest>> {
        self.log.borrow_mut().steps.push((now_ms, in_flight));
        let mut ready = Vec::new();
        while self
            .submissions
            .front()
            .is_some_and(|(at_ms, _)| *at_ms <= now_ms)
        {
            ready.push(self.submissions.pop_front().unwrap().1);
        }
        self.live += ready.len();
        while self
            .cancellations
            .front()
            .is_some_and(|(at_ms, _)| *at_ms <= now_ms)
        {
            let (_, requests) = self.cancellations.pop_front().unwrap();
            self.due.extend(requests.into_iter().map(Uuid::from_u128));
        }
        Ok(ready)
    }

    fn pop_cancellations(&mut self, _now_ms: f64) -> anyhow::Result<Vec<Uuid>> {
        Ok(std::mem::take(&mut self.due))
    }

    fn on_output_token(&mut self, request: Uuid, _token: u32, now_ms: f64) -> anyhow::Result<()> {
        let request = request.as_u128();
        let mut log = self.log.borrow_mut();
        anyhow::ensure!(
            !log.terminals.iter().any(|(ended, ..)| *ended == request),
            "request {request} reported a token at {now_ms} after its terminal"
        );
        log.tokens.push((request, now_ms));
        let seen = log.tokens.iter().filter(|(id, _)| *id == request).count();
        for (trigger, nth, cancelled) in &self.on_token {
            if *trigger == request && *nth == seen {
                self.due
                    .extend(cancelled.iter().copied().map(Uuid::from_u128));
            }
        }
        Ok(())
    }

    fn on_causal_terminal(
        &mut self,
        request: Uuid,
        now_ms: f64,
        status: ReplayTerminalStatus,
    ) -> anyhow::Result<()> {
        let request = request.as_u128();
        let mut log = self.log.borrow_mut();
        anyhow::ensure!(
            !log.terminals.iter().any(|(ended, ..)| *ended == request),
            "request {request} reported a second terminal at {now_ms}"
        );
        log.terminals.push((request, now_ms, status));
        Ok(())
    }

    fn on_quiescent(&mut self, request: Uuid, now_ms: f64) -> anyhow::Result<()> {
        let request = request.as_u128();
        let mut log = self.log.borrow_mut();
        anyhow::ensure!(
            log.terminals.iter().any(|(ended, ..)| *ended == request),
            "request {request} became quiescent at {now_ms} before its terminal"
        );
        anyhow::ensure!(
            !log.quiescent.iter().any(|(settled, _)| *settled == request),
            "request {request} became quiescent twice"
        );
        log.quiescent.push((request, now_ms));
        self.live -= 1;
        Ok(())
    }

    fn is_drained(&self) -> bool {
        self.submissions.is_empty()
            && self.cancellations.is_empty()
            && self.due.is_empty()
            && self.live == 0
    }
}

/// One request with six outputs, a 2 ms prefill pass and 1 ms decode passes.
/// Aggregated: the prefill pass ends at 2 with the first token, and each
/// decode pass adds one, at 3 to 7. Disaggregated: the prefill pass ends at
/// 2, the handoff takes 1 ms, and the decode passes end at 4 to 9 with one
/// token each.
#[test]
fn a_cancellation_ends_a_request_wherever_its_work_is() {
    // (cancelled at, tokens the client received, quiescent at)
    let aggregated = [
        (0.5, 0, 2.0), // inside the prefill pass: quiescent when it completes
        (2.0, 1, 2.0), // at the first token's instant: the token comes first
        (2.5, 1, 3.0), // inside a decode pass
        (6.5, 5, 7.0), // inside the pass that would have completed it
    ];
    let disaggregated = [
        (0.5, 0, 2.0), // inside the prefill pass
        (2.5, 0, 2.5), // during the handoff
        (3.0, 0, 3.0), // on the decode worker, before its first pass
        (3.5, 0, 4.0), // inside the first decode pass
        (4.5, 1, 5.0), // inside the second decode pass
        (8.5, 5, 9.0), // inside the pass that would have completed it
    ];
    for (backend, is_disaggregated) in topologies() {
        let (cases, first_token_ms): (&[_], _) = if is_disaggregated {
            (&disaggregated, 4.0)
        } else {
            (&aggregated, 2.0)
        };
        for &(at_ms, tokens, quiescent_ms) in cases {
            let label = format!("{backend:?} disaggregated={is_disaggregated} at {at_ms}");
            let source = Canceller::default()
                .submit(0.0, direct_request(1, 6, None))
                .cancel(at_ms, [1]);
            let log = source.log();
            let report = run_external(spec(backend, is_disaggregated), source)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            let log = log.borrow();
            let received: Vec<_> = (0..tokens)
                .map(|n| (1, first_token_ms + n as f64))
                .collect();
            assert_eq!(log.tokens, received, "{label}");
            assert_eq!(
                log.terminals,
                [(1, at_ms, ReplayTerminalStatus::Canceled)],
                "{label}"
            );
            assert_eq!(log.quiescent, [(1, quiescent_ms)], "{label}");
            let record = record(&report, 1);
            assert_eq!(
                record.terminal_status,
                ReplayTerminalStatus::Canceled,
                "{label}"
            );
            assert_eq!(record.terminal_time_ms, at_ms, "{label}");
            assert_eq!(record.output_length, tokens, "{label}");
            assert_eq!(report.request_counts.completed_requests, 0, "{label}");
        }
    }
}

fn one_seat(backend: Backend, disaggregated: bool) -> ReplaySpec {
    spec_with(backend, disaggregated, 1, 2.0, |rank| rank.max_num_seqs = 1)
}

fn ended_ms(log: &CancelLog, request: u128) -> f64 {
    let (_, at_ms, _) = log
        .terminals
        .iter()
        .find(|(id, ..)| *id == request)
        .unwrap();
    *at_ms
}

/// With one engine seat request 2 waits for request 1. Cancelling request 1
/// between passes, on its second token, hands the seat over at that instant:
/// request 2 ends 4 ms earlier, the four decode passes request 1 no longer runs.
#[test]
fn a_cancelled_request_gives_its_seat_to_a_waiting_one() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let pair = || {
            Canceller::default()
                .submit(0.0, direct_request(1, 6, None))
                .submit(0.0, direct_request(2, 3, None))
        };
        let uncancelled = pair();
        let uncancelled_log = uncancelled.log();
        run_external(one_seat(backend, disaggregated), uncancelled).unwrap();
        let cancelling = pair().cancel_on_token(1, 2, [1]);
        let log = cancelling.log();
        let report = run_external(one_seat(backend, disaggregated), cancelling)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let (uncancelled, log) = (uncancelled_log.borrow(), log.borrow());
        // Request 1 runs first, so the second token of the run is its second.
        let (_, second_token_ms) = uncancelled.tokens[1];
        assert_eq!(
            log.terminals[0],
            (1, second_token_ms, ReplayTerminalStatus::Canceled),
            "{label}"
        );
        assert_eq!(log.quiescent[0], (1, second_token_ms), "{label}");
        assert_eq!(record(&report, 1).output_length, 2, "{label}");
        assert_eq!(
            ended_ms(&log, 2),
            ended_ms(&uncancelled, 2) - 4.0,
            "{label}"
        );
        assert_eq!(record(&report, 2).output_length, 3, "{label}");
        // The cancellation is feedback: the source is stepped again at that
        // instant and sees one request in flight where it saw two.
        let in_flight: Vec<_> = log
            .steps
            .iter()
            .filter(|(at_ms, _)| *at_ms == second_token_ms)
            .map(|(_, in_flight)| *in_flight)
            .collect();
        assert_eq!(in_flight, [2, 1], "{label}");
    }
}

/// With one engine seat request 2 queues behind request 1, which is inside
/// its prefill pass until 2. Cancelling request 2 at 0.5 leaves request 1's
/// record exactly as when it runs alone.
#[test]
fn a_cancellation_reaches_a_request_queued_behind_another() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let alone = run_external(
            one_seat(backend, disaggregated),
            Canceller::default().submit(0.0, direct_request(1, 6, None)),
        )
        .unwrap();
        let source = Canceller::default()
            .submit(0.0, direct_request(1, 6, None))
            .submit(0.0, direct_request(2, 3, None))
            .cancel(0.5, [2]);
        let log = source.log();
        let report = run_external(one_seat(backend, disaggregated), source)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(
            serde_json::to_value(record(&report, 1)).unwrap(),
            serde_json::to_value(record(&alone, 1)).unwrap(),
            "{label}"
        );
        let log = log.borrow();
        assert_eq!(
            log.terminals[0],
            (2, 0.5, ReplayTerminalStatus::Canceled),
            "{label}"
        );
        assert!(log.tokens.iter().all(|(id, _)| *id == 1), "{label}");
        let (_, quiescent_ms) = log.quiescent.iter().find(|(id, _)| *id == 2).unwrap();
        if disaggregated {
            // A busy prefill worker releases a queued prefill when its pass ends.
            assert!(
                (0.5..=2.0).contains(quiescent_ms),
                "{label}: {quiescent_ms}"
            );
        } else {
            assert_eq!(*quiescent_ms, 0.5, "{label}");
        }
        assert_eq!(record(&report, 2).first_admit_ms, None, "{label}");
        assert_eq!(record(&report, 2).output_length, 0, "{label}");
    }
}

/// Round-robin placement that lists the requests it has placed and not yet
/// been told to release. With `holds` it queues the first request it is asked
/// to place and never releases it.
struct Watched<P> {
    inner: P,
    placed: usize,
    held: Option<Uuid>,
    routed: Rc<RefCell<Vec<Uuid>>>,
    /// The instants at which the runtime advanced this router's clock.
    advanced: Rc<RefCell<Vec<f64>>>,
}

impl<P> Watched<P> {
    fn new(
        inner: P,
        holds: bool,
        routed: Rc<RefCell<Vec<Uuid>>>,
        advanced: Rc<RefCell<Vec<f64>>>,
    ) -> Self {
        Self {
            inner,
            placed: usize::from(!holds),
            held: None,
            routed,
            advanced,
        }
    }

    fn release(&self, request_id: Uuid) {
        self.routed
            .borrow_mut()
            .retain(|routed| *routed != request_id);
    }
}

impl<P> PlacementPolicy<ReplayRequestPayload> for Watched<P>
where
    P: PlacementPolicy<ReplayRequestPayload, Metadata = (), Observation = ()>,
{
    type Metadata = ();
    type Observation = ();

    fn place(
        &mut self,
        request: &ReplayRequestPayload,
        metadata: (),
        session_id: Option<String>,
        now_ms: f64,
    ) -> anyhow::Result<PlacementEffects> {
        let effects = self.inner.place(request, metadata, session_id, now_ms)?;
        let PlacementDecision::Immediate(placement) = &effects.decision else {
            anyhow::bail!("round-robin placement queued a request");
        };
        self.routed.borrow_mut().push(placement.request_id);
        self.placed += 1;
        if self.placed > 1 {
            return Ok(effects);
        }
        self.held = Some(placement.request_id);
        Ok(PlacementEffects {
            decision: PlacementDecision::Queued,
            released: effects.released,
        })
    }

    fn observe(&mut self, observation: (), now_ms: f64) -> anyhow::Result<Vec<Placement>> {
        self.inner.observe(observation, now_ms)
    }

    fn cancel_pending(&mut self, request_id: Uuid) -> bool {
        let held = self.held.take_if(|held| *held == request_id).is_some();
        if held {
            self.release(request_id);
        }
        held
    }

    fn request_terminal(
        &mut self,
        request_id: Uuid,
        now_ms: f64,
    ) -> anyhow::Result<Vec<Placement>> {
        self.release(request_id);
        self.inner.request_terminal(request_id, now_ms)
    }

    fn prefill_completed(
        &mut self,
        request_id: Uuid,
        now_ms: f64,
    ) -> anyhow::Result<Vec<Placement>> {
        self.inner.prefill_completed(request_id, now_ms)
    }

    fn pending_count(&self) -> usize {
        usize::from(self.held.is_some())
    }

    fn advance_clock(&mut self, now_ms: f64) -> anyhow::Result<Vec<Placement>> {
        self.advanced.borrow_mut().push(now_ms);
        self.inner.advance_clock(now_ms)
    }

    fn worker_ready(
        &mut self,
        worker: WorkerTopology,
        now_ms: f64,
    ) -> anyhow::Result<Vec<Placement>> {
        self.inner.worker_ready(worker, now_ms)
    }

    fn worker_draining(
        &mut self,
        worker: WorkerTopology,
        now_ms: f64,
    ) -> anyhow::Result<Vec<Placement>> {
        self.inner.worker_draining(worker, now_ms)
    }

    fn worker_removed(
        &mut self,
        worker: WorkerTopology,
        now_ms: f64,
    ) -> anyhow::Result<Vec<Placement>> {
        self.inner.worker_removed(worker, now_ms)
    }

    fn topology_settled(&mut self, now_ms: f64) -> anyhow::Result<Vec<Placement>> {
        self.inner.topology_settled(now_ms)
    }
}

/// Watches the router of the aggregated or the decode pool. With `holds` the
/// aggregated or the prefill pool's router holds the first request.
#[derive(Default)]
struct WatchedComposition {
    holds: bool,
    routed: Rc<RefCell<Vec<Uuid>>>,
    advanced: Rc<RefCell<Vec<f64>>>,
}

impl ReplayComposition for WatchedComposition {
    type Metadata = NoReplayMetadata;
    type Observation = NoEngineEvents;
    type AggregatedPlacement = Watched<AggregatedRoundRobinPlacement<()>>;
    type DisaggregatedPlacement = Watched<PoolRoundRobinPlacement<()>>;

    fn create_aggregated_placement(
        &mut self,
        dp_size: u32,
        topology: Vec<WorkerTopology>,
    ) -> anyhow::Result<Self::AggregatedPlacement> {
        Ok(Watched::new(
            AggregatedRoundRobinPlacement::new(dp_size, topology),
            self.holds,
            self.routed.clone(),
            self.advanced.clone(),
        ))
    }

    fn create_disaggregated_placements(
        &mut self,
        _prefill_dp_size: u32,
        prefill_topology: Vec<WorkerTopology>,
        _decode_dp_size: u32,
        decode_topology: Vec<WorkerTopology>,
    ) -> anyhow::Result<(Self::DisaggregatedPlacement, Self::DisaggregatedPlacement)> {
        Ok((
            Watched::new(
                PoolRoundRobinPlacement::new(prefill_topology),
                self.holds,
                Rc::default(),
                Rc::default(),
            ),
            Watched::new(
                PoolRoundRobinPlacement::new(decode_topology),
                false,
                self.routed.clone(),
                self.advanced.clone(),
            ),
        ))
    }
}

/// On a disaggregated topology quiescence also waits for the cancelled
/// handoff's cleanup on the decode worker. The handoff takes 0.5 ms. Request
/// 2 decodes in 1 ms passes from 2.5. Request 1's prefill pass runs from 2 to
/// 4 and its transfer ends at 4.5, where a decode pass of request 2 starts.
/// Cancelled at 4.25, during the transfer, request 1 is quiescent when the
/// transfer ends, at 4.5. Cancelled at 4.75, it has a place reserved on the
/// decode worker, which is inside that pass until 5.5 and releases it then.
#[test]
fn a_disagg_cancellation_waits_for_a_busy_decode_worker_to_release_its_reservation() {
    for (backend, _) in topologies().filter(|(_, disaggregated)| *disaggregated) {
        for (cancelled_ms, quiescent_ms) in [(4.25, 4.5), (4.75, 5.5)] {
            let label = format!("{backend:?} cancelled at {cancelled_ms}");
            let mut spec = spec(backend, true);
            let ReplayTopology::Disaggregated {
                handoff_latency_ms, ..
            } = &mut spec.topology
            else {
                unreachable!("a disaggregated topology");
            };
            *handoff_latency_ms = 0.5;
            let source = Canceller::default()
                .submit(0.0, direct_request(2, 8, None))
                .submit(0.5, direct_request(1, 3, None))
                .cancel(cancelled_ms, [1]);
            let log = source.log();
            run_external(spec, source).unwrap_or_else(|error| panic!("{label}: {error}"));
            let log = log.borrow();
            assert_eq!(
                log.terminals[0],
                (1, cancelled_ms, ReplayTerminalStatus::Canceled),
                "{label}"
            );
            assert_eq!(log.quiescent[0], (1, quiescent_ms), "{label}");
            assert!(log.tokens.iter().all(|(id, _)| *id == 2), "{label}");
        }
    }
}

/// A cancelled request leaves its router wherever the cancellation finds it:
/// the router of the aggregated pool, or of the decode pool, lists no request
/// once the run has ended. The instants are those of
/// `a_cancellation_ends_a_request_wherever_its_work_is`.
#[test]
fn a_cancelled_request_is_released_at_its_router() {
    for (backend, disaggregated) in topologies() {
        let instants: &[f64] = if disaggregated {
            &[0.5, 2.5, 3.0, 3.5, 4.5, 8.5]
        } else {
            &[0.5, 2.5, 6.5]
        };
        for &at_ms in instants {
            let composition = WatchedComposition::default();
            let routed = composition.routed.clone();
            let source = Canceller::default()
                .submit(0.0, direct_request(1, 6, None))
                .cancel(at_ms, [1]);
            let log = source.log();
            Replayer::with_composition(
                spec(backend, disaggregated),
                ReplayEngineFactory::new(),
                composition,
            )
            .unwrap()
            .run_with_source(Box::new(source))
            .unwrap();
            let label = format!("{backend:?} disaggregated={disaggregated} at {at_ms}");
            assert_eq!(
                log.borrow().terminals,
                [(1, at_ms, ReplayTerminalStatus::Canceled)],
                "{label}"
            );
            assert!(routed.borrow().is_empty(), "{label}: {:?}", routed.borrow());
        }
    }
}

/// Request 1 waits at the router, which never releases it. Cancelling it at 1
/// ends it there, before any engine admits it, and request 2 completes.
#[test]
fn a_cancellation_reaches_a_request_waiting_at_the_router() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let source = Canceller::default()
            .submit(0.0, direct_request(1, 6, None))
            .submit(0.0, direct_request(2, 3, None))
            .cancel(1.0, [1]);
        let log = source.log();
        let report = Replayer::with_composition(
            spec(backend, disaggregated),
            ReplayEngineFactory::new(),
            WatchedComposition {
                holds: true,
                ..Default::default()
            },
        )
        .unwrap()
        .run_with_source(Box::new(source))
        .unwrap_or_else(|error| panic!("{label}: {error}"));
        let log = log.borrow();
        assert_eq!(
            log.terminals[0],
            (1, 1.0, ReplayTerminalStatus::Canceled),
            "{label}"
        );
        assert_eq!(log.quiescent[0], (1, 1.0), "{label}");
        assert_eq!(record(&report, 1).first_admit_ms, None, "{label}");
        assert_eq!(
            record(&report, 2).terminal_status,
            ReplayTerminalStatus::Completed,
            "{label}"
        );
        assert_eq!(record(&report, 2).output_length, 3, "{label}");
    }
}

/// Tokenization holds the request until 3. Cancelling it at 1, or at 3 as
/// tokenization would release it, ends it before it reaches an engine.
#[test]
fn a_cancellation_reaches_a_request_in_tokenization() {
    for (backend, disaggregated) in topologies() {
        for at_ms in [1.0, 3.0] {
            let label = format!("{backend:?} disaggregated={disaggregated} at {at_ms}");
            let source = Canceller::default()
                .submit(0.0, direct_request(1, 6, None))
                .cancel(at_ms, [1]);
            let log = source.log();
            let report = Replayer::new(spec(backend, disaggregated), ReplayEngineFactory::new())
                .unwrap()
                .with_tokenization(1, 3.0, 0.0)
                .unwrap()
                .run_with_source(Box::new(source))
                .unwrap_or_else(|error| panic!("{label}: {error}"));
            let log = log.borrow();
            assert!(log.tokens.is_empty(), "{label}");
            assert_eq!(
                log.terminals,
                [(1, at_ms, ReplayTerminalStatus::Canceled)],
                "{label}"
            );
            assert_eq!(log.quiescent, [(1, at_ms)], "{label}");
            assert_eq!(record(&report, 1).tokenized_ms, None, "{label}");
            assert_eq!(record(&report, 1).first_admit_ms, None, "{label}");
        }
    }
}

/// A request submitted and cancelled in one step arrives and ends at that
/// instant, and that step is the only one to see it in flight.
#[test]
fn a_request_can_be_submitted_and_cancelled_in_one_step() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let source = Canceller::default()
            .submit(1.0, direct_request(1, 6, None))
            .cancel(1.0, [1]);
        let log = source.log();
        let report = run_external(spec(backend, disaggregated), source)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        let log = log.borrow();
        assert!(log.tokens.is_empty(), "{label}");
        assert_eq!(
            log.terminals,
            [(1, 1.0, ReplayTerminalStatus::Canceled)],
            "{label}"
        );
        assert_eq!(log.quiescent, [(1, 1.0)], "{label}");
        assert_eq!(log.steps, [(1.0, 0), (1.0, 0)], "{label}");
        assert_eq!(record(&report, 1).arrival_time_ms, 1.0, "{label}");
        assert_eq!(record(&report, 1).first_admit_ms, None, "{label}");
    }
}

#[test]
fn cancelling_a_request_the_source_never_submitted_fails_the_run() {
    for (backend, disaggregated) in topologies() {
        let source = Canceller::default()
            .submit(0.0, direct_request(1, 6, None))
            .cancel(0.5, [7]);
        let error = run_external(spec(backend, disaggregated), source).unwrap_err();
        assert!(
            matches!(&error, ReplayError::WorkloadSource(message)
                if message.contains(&Uuid::from_u128(7).to_string())
                    && message.contains("never submitted")),
            "{backend:?} disaggregated={disaggregated}: {error:?}"
        );
    }
}

/// A cancellation changes nothing for a request already at its terminal. One
/// cancelled twice in a step and again before the pass that holds it ends,
/// the prefill pass or on a disaggregated topology the first decode pass,
/// ends once. One that completed, at 7 aggregated or 9 disaggregated, keeps
/// its record whether the cancellation comes at that instant or after it.
#[test]
fn cancelling_a_request_already_at_its_terminal_changes_nothing() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let in_a_pass: &[f64] = if disaggregated { &[0.5, 3.5] } else { &[0.5] };
        for &at_ms in in_a_pass {
            let source = Canceller::default()
                .submit(0.0, direct_request(1, 6, None))
                .cancel(at_ms, [1, 1])
                .cancel(at_ms + 0.25, [1]);
            let log = source.log();
            run_external(spec(backend, disaggregated), source)
                .unwrap_or_else(|error| panic!("{label} at {at_ms}: {error}"));
            assert_eq!(
                log.borrow().terminals,
                [(1, at_ms, ReplayTerminalStatus::Canceled)],
                "{label} at {at_ms}"
            );
        }

        let uncancelled = run_external(
            spec(backend, disaggregated),
            Canceller::default().submit(0.0, direct_request(1, 6, None)),
        )
        .unwrap();
        let completed_ms = record(&uncancelled, 1).terminal_time_ms;
        assert_eq!(
            completed_ms,
            if disaggregated { 9.0 } else { 7.0 },
            "{label}"
        );
        for at_ms in [completed_ms, completed_ms + 1.0] {
            let source = Canceller::default()
                .submit(0.0, direct_request(1, 6, None))
                .cancel(at_ms, [1]);
            let log = source.log();
            let report = run_external(spec(backend, disaggregated), source)
                .unwrap_or_else(|error| panic!("{label} at {at_ms}: {error}"));
            assert_eq!(
                log.borrow().terminals,
                [(1, completed_ms, ReplayTerminalStatus::Completed)],
                "{label} at {at_ms}"
            );
            assert_eq!(
                serde_json::to_value(record(&report, 1)).unwrap(),
                serde_json::to_value(record(&uncancelled, 1)).unwrap(),
                "{label} at {at_ms}"
            );
        }
    }
}

/// Cancelling a finished request is an empty step: wakeups that only do that,
/// inside and between the passes of another request, leave that request's
/// record as it is without them.
#[test]
fn cancelling_a_finished_request_leaves_engine_timing_unchanged() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let pair = || {
            Canceller::default()
                .submit(0.0, direct_request(1, 1, None))
                .submit(10.0, direct_request(2, 6, None))
        };
        let undisturbed = run_external(spec(backend, disaggregated), pair()).unwrap();
        let disturbed = (0..40).fold(pair(), |source, step| {
            source.cancel(10.25 + 0.25 * f64::from(step), [1])
        });
        let log = disturbed.log();
        let report = run_external(spec(backend, disaggregated), disturbed)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(
            serde_json::to_value(record(&report, 2)).unwrap(),
            serde_json::to_value(record(&undisturbed, 2)).unwrap(),
            "{label}"
        );
        assert_eq!(log.borrow().terminals.len(), 2, "{label}");
    }
}

/// A wakeup that only cancels a finished request is an empty step, like one
/// that does nothing: at an instant with no engine event it does not reach
/// the router. Request 1 has ended by 10, so the wakeups at 20, 30 and 40
/// find nothing in flight, and the router's clock is advanced at the same
/// instants whether or not they cancel it.
#[test]
fn cancelling_a_finished_request_at_an_idle_instant_does_not_reach_the_router() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let advanced_with = |cancelled: &[u128]| {
            let composition = WatchedComposition::default();
            let advanced = composition.advanced.clone();
            let source = [20.0, 30.0, 40.0].into_iter().fold(
                Canceller::default().submit(0.0, direct_request(1, 1, None)),
                |source, at_ms| source.cancel(at_ms, cancelled.iter().copied()),
            );
            let log = source.log();
            Replayer::with_composition(
                spec(backend, disaggregated),
                ReplayEngineFactory::new(),
                composition,
            )
            .unwrap()
            .run_with_source(Box::new(source))
            .unwrap_or_else(|error| panic!("{label}: {error}"));
            let steps: Vec<f64> = log.borrow().steps.iter().map(|(at_ms, _)| *at_ms).collect();
            assert!(
                [20.0, 30.0, 40.0].iter().all(|at_ms| steps.contains(at_ms)),
                "{label}: {steps:?}"
            );
            assert_eq!(log.borrow().terminals.len(), 1, "{label}");
            advanced.take()
        };
        let idle = advanced_with(&[]);
        assert!(
            !idle.is_empty() && idle.iter().all(|at_ms| *at_ms < 20.0),
            "{label}: {idle:?}"
        );
        assert_eq!(advanced_with(&[1]), idle, "{label}");
    }
}

/// A weight update in an RL rollout: six requests run on two workers, all are
/// cancelled at 2.5, and three more are submitted at 20. Every first-wave
/// request ends at 2.5 and is quiescent by 3, when the pass that held it
/// completes. The second wave runs on the same engines exactly as it does on
/// fresh ones, and the run ends with one report.
#[test]
fn everything_in_flight_can_be_cancelled_and_the_engines_used_again() {
    for (backend, disaggregated) in topologies() {
        let label = format!("{backend:?} disaggregated={disaggregated}");
        let two_workers = || spec_with(backend, disaggregated, 2, 2.0, |_| {});
        let second_wave = |source: Canceller| {
            (11..=13).fold(source, |source, ordinal| {
                source.submit(20.0, direct_request(ordinal, 3, None))
            })
        };
        let fresh = run_external(two_workers(), second_wave(Canceller::default())).unwrap();
        let first_wave = (1..=6).fold(Canceller::default(), |source, ordinal| {
            source.submit(0.0, direct_request(ordinal, 6, None))
        });
        let source = second_wave(first_wave.cancel(2.5, 1..=6));
        let log = source.log();
        let report =
            run_external(two_workers(), source).unwrap_or_else(|error| panic!("{label}: {error}"));
        let log = log.borrow();
        for ordinal in 1..=6 {
            assert_eq!(ended_ms(&log, ordinal), 2.5, "{label} {ordinal}");
            assert_eq!(
                record(&report, ordinal).terminal_status,
                ReplayTerminalStatus::Canceled,
                "{label} {ordinal}"
            );
            let (_, quiescent_ms) = log.quiescent.iter().find(|(id, _)| *id == ordinal).unwrap();
            assert!((2.5..=3.0).contains(quiescent_ms), "{label} {ordinal}");
        }
        assert!(
            log.tokens.iter().all(|(id, at_ms)| *id > 6 || *at_ms < 2.5),
            "{label}: {:?}",
            log.tokens
        );
        for ordinal in 11..=13 {
            assert_eq!(
                serde_json::to_value(record(&report, ordinal)).unwrap(),
                serde_json::to_value(record(&fresh, ordinal)).unwrap(),
                "{label} {ordinal}"
            );
        }
        assert_eq!(report.per_request.len(), 9, "{label}");
        assert_eq!(report.request_counts.completed_requests, 3, "{label}");
    }
}

/// Request 2's prefill pass, from 2.5 to 4.5, keeps the prefill worker busy,
/// so request 1's handoff cannot release its source and is still open while
/// request 1 decodes. Cancelling request 1 at 4.2 then cleans up through the
/// handoff, which waits for the decode pass that ends at 5. That pass's token
/// is not client-visible.
#[rstest::rstest]
fn a_pass_committed_before_a_cancellation_reports_no_output(
    #[values(Backend::Vllm, Backend::Trtllm)] backend: Backend,
) {
    let source = Canceller::default()
        .submit(0.0, direct_request(1, 6, None))
        .submit(2.5, direct_request(2, 2, None))
        .cancel(4.2, [1]);
    let log = source.log();
    let report = run_external(spec(backend, true), source).unwrap();
    let log = log.borrow();
    let received: Vec<_> = log.tokens.iter().filter(|(id, _)| *id == 1).collect();
    assert_eq!(received, [&(1, 4.0)]);
    assert_eq!(log.terminals[0], (1, 4.2, ReplayTerminalStatus::Canceled));
    assert_eq!(log.quiescent[0], (1, 5.0));
    assert_eq!(record(&report, 1).output_length, 1);
    assert_eq!(
        record(&report, 2).terminal_status,
        ReplayTerminalStatus::Completed
    );
}

/// Fixed pass times for the language ranks and for an encoder forward.
struct EncoderTiming;

impl TimingModel for EncoderTiming {
    fn predict_vision_ms(&self, shapes: &[VisionShape]) -> anyhow::Result<Option<f64>> {
        Ok(Some(
            shapes
                .iter()
                .map(|shape| f64::from(shape.count) * 10.0)
                .sum(),
        ))
    }

    fn predict_prefill_ms(&self, _: usize, _: usize, _: usize) -> anyhow::Result<f64> {
        Ok(2.0)
    }

    fn predict_decode_ms(&self, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<f64> {
        Ok(1.0)
    }
}

/// An encoder pool cannot release a request it is encoding, so a run with one
/// supports no cancellation. It fails at the first one: at 0.5 ms, while the
/// request is in flight, and equally at 500 ms, long after the request has
/// finished.
#[test]
fn a_run_with_an_encoder_pool_refuses_cancellations() {
    for (disaggregated, cancel_ms) in [(false, 0.5), (true, 0.5), (false, 500.0), (true, 500.0)] {
        let mut spec = spec_with(Backend::Sglang, disaggregated, 1, 2.0, |rank| {
            rank.timing_model = TimingModelConfig::External {
                provider: "aic".to_string(),
                config: serde_json::json!({"model": "test"}),
            };
        });
        spec.encoder = Some(EncoderSpec {
            instances: 1,
            max_batch: 8,
            gpus_per_instance: 1,
            images_per_request: 1,
            shape: EncoderShape {
                sequences: 1,
                patch_tokens: 4,
                transformer_tokens: 4,
                output_tokens: 1,
            },
            preprocess_ms_per_image: 1.0,
            transfer_bytes_per_image: 1_000_000,
            transfer_bandwidth_gb_s: 1.0,
            timing_model: None,
        });
        let timing = Arc::new(EncoderTiming);
        let factory =
            ReplayEngineFactory::with_timing_model(timing.clone()).with_encoder_timing(timing);
        let source = Canceller::default()
            .submit(0.0, direct_request(1, 6, None))
            .cancel(cancel_ms, [1]);
        let error = Replayer::new(spec, factory)
            .unwrap()
            .run_with_source(Box::new(source))
            .unwrap_err();
        assert!(
            matches!(&error, ReplayError::WorkloadSource(message)
                if message.contains("encoder pool")),
            "disaggregated={disaggregated}, cancel_ms={cancel_ms}: {error:?}"
        );
    }
}

/// Under SGLang's overlap `host_loop`, cancelling a running request defers KV
/// cleanup until the next iteration observes the forward already launched on
/// the GPU. Quiescence must wait for that observation (t = 30), not fire when
/// the earlier observing pass ends (t = 20) or when another worker completes a
/// pass in between (t = 25).
#[test]
fn a_host_loop_cancellation_waits_for_observation_before_quiescence() {
    for workers in [1, 2] {
        let spec = spec_with(Backend::Sglang, false, workers, 20.0, |rank| {
            rank.timing_model = TimingModelConfig::Fixed {
                prefill_ms: 20.0,
                decode_ms: 10.0,
            };
            rank.sglang.host_loop = true;
        });
        let mut source = Canceller::default().submit(0.0, direct_request(1, 6, None));
        if workers == 2 {
            // Worker 1 completes its prefill at t = 25, right between worker 0's
            // observing pass end (t = 20) and its deferred cleanup end (t = 30).
            source = source.submit(5.0, direct_request(2, 1, None));
        }
        let source = source.cancel(10.0, [1]);
        let log = source.log();
        let report = run_external(spec, source).unwrap();
        let log = log.borrow();

        assert!(
            !log.tokens.iter().any(|(id, _)| *id == 1),
            "workers={workers}: cancelled request must report no tokens: {:?}",
            log.tokens
        );
        assert!(
            log.terminals
                .contains(&(1, 10.0, ReplayTerminalStatus::Canceled)),
            "workers={workers}: {:?}",
            log.terminals
        );
        let (_, quiescent_ms) = log
            .quiescent
            .iter()
            .find(|(id, _)| *id == 1)
            .expect("request 1 became quiescent");
        assert_eq!(
            *quiescent_ms, 30.0,
            "workers={workers}: quiescence must wait for host-loop observation at 30 ms, got {quiescent_ms}"
        );
        assert_eq!(
            record(&report, 1).terminal_status,
            ReplayTerminalStatus::Canceled
        );
        if workers == 2 {
            assert_eq!(
                record(&report, 2).terminal_status,
                ReplayTerminalStatus::Completed
            );
        }
    }
}

/// Under SGLang's `host_loop`, a cancelled request is quiescent only once
/// no pass in flight and no unobserved forward still accounts for it. One
/// request with a 32-token prompt and four outputs runs on worker 0; a
/// forward takes 20 ms as a prefill and 10 ms as a decode.
///
/// Chunked, 8 tokens per forward: the chunks run on the GPU from 0, 20, 40
/// and 60 ms and are observed at 20, 40, 60 and 80 ms.
/// - Cancelled at 10 or 25 ms, the forward in flight runs an intermediate
///   chunk. SGLang frees the request's KV at once and still drains that
///   forward, so quiescence waits for its observation, at 40 and 60 ms.
/// - Cancelled at 45 ms, the forward in flight is the final chunk, which
///   holds the request's KV until its observation at 80 ms.
///
/// Unchunked: the prefill is observed at 20 ms and the three decodes at 30,
/// 40 and 50 ms. Cancelled at 45 ms, the pass in flight only observes the
/// last decode and launched nothing for the request; quiescence still waits
/// for that pass, at 50 ms.
///
/// With a second worker, a request on worker 1 completes at 25 ms, between
/// worker 0's passes. That completion must not settle request 1.
#[test]
fn a_host_loop_cancellation_is_quiescent_once_its_last_forward_is_observed() {
    for (chunked, cancel_ms, quiescent_ms) in [
        (true, 10.0, 40.0),
        (true, 25.0, 60.0),
        (true, 45.0, 80.0),
        (false, 45.0, 50.0),
    ] {
        for workers in [1, 2] {
            let case = format!("chunked={chunked} cancel_ms={cancel_ms} workers={workers}");
            let spec = spec_with(Backend::Sglang, false, workers, 20.0, |rank| {
                rank.timing_model = TimingModelConfig::Fixed {
                    prefill_ms: 20.0,
                    decode_ms: 10.0,
                };
                rank.sglang.host_loop = true;
                if chunked {
                    rank.sglang.max_prefill_tokens = 8;
                    rank.sglang.chunked_prefill_size = 8;
                }
            });
            let mut source = Canceller::default().submit(
                0.0,
                DirectRequest {
                    tokens: (0..32).collect(),
                    ..direct_request(1, 4, None)
                },
            );
            if workers == 2 {
                source = source.submit(5.0, direct_request(2, 1, None));
            }
            let source = source.cancel(cancel_ms, [1]);
            let log = source.log();
            let report = run_external(spec, source).unwrap();
            let log = log.borrow();

            assert!(
                log.terminals
                    .contains(&(1, cancel_ms, ReplayTerminalStatus::Canceled)),
                "{case}: {:?}",
                log.terminals
            );
            let settled: Vec<f64> = log
                .quiescent
                .iter()
                .filter(|(id, _)| *id == 1)
                .map(|(_, at_ms)| *at_ms)
                .collect();
            assert_eq!(settled, [quiescent_ms], "{case}");
            if workers == 2 {
                assert!(
                    log.terminals
                        .contains(&(2, 25.0, ReplayTerminalStatus::Completed)),
                    "{case}: {:?}",
                    log.terminals
                );
            }
            assert_eq!(
                record(&report, 1).terminal_status,
                ReplayTerminalStatus::Canceled,
                "{case}"
            );
        }
    }
}

/// With `prefill_decode_interval = 1`, every prefill pass under SGLang's
/// `host_loop` is followed by one pass that launches no prefill. Chunk 0 of
/// a 32-token prompt runs on the GPU from 0 to 20 ms and is observed at
/// 20 ms by a pass that launches nothing; chunk 1 runs from 20 to 40 ms and
/// is observed at 40 ms by the next such pass.
///
/// Cancelled at 10 or 30 ms, the request has no forward in flight and no
/// output in the pass in flight, which only observes its latest chunk.
/// Quiescence still waits for that pass, at 20 and 40 ms.
#[test]
fn a_host_loop_cancellation_waits_for_a_pass_that_only_observes_its_chunk() {
    for (cancel_ms, quiescent_ms) in [(10.0, 20.0), (30.0, 40.0)] {
        let spec = spec_with(Backend::Sglang, false, 1, 20.0, |rank| {
            rank.timing_model = TimingModelConfig::Fixed {
                prefill_ms: 20.0,
                decode_ms: 10.0,
            };
            rank.sglang.host_loop = true;
            rank.sglang.max_prefill_tokens = 8;
            rank.sglang.chunked_prefill_size = 8;
            rank.prefill_decode_interval = 1;
        });
        let source = Canceller::default()
            .submit(
                0.0,
                DirectRequest {
                    tokens: (0..32).collect(),
                    ..direct_request(1, 4, None)
                },
            )
            .cancel(cancel_ms, [1]);
        let log = source.log();
        run_external(spec, source).unwrap();
        let log = log.borrow();

        assert_eq!(
            log.terminals,
            [(1, cancel_ms, ReplayTerminalStatus::Canceled)],
            "cancel_ms={cancel_ms}"
        );
        assert_eq!(log.quiescent, [(1, quiescent_ms)], "cancel_ms={cancel_ms}");
    }
}

/// A request that ran no forward is quiescent at its cancellation, also
/// under SGLang's `host_loop`. Request 2 exceeds the model's length and is
/// rejected by the pass that receives it, which runs from 30 to 40 ms while
/// request 1 decodes. That pass carries the rejection, but no forward ever
/// ran request 2, so its cancellation at 35 ms settles at once.
#[test]
fn a_host_loop_cancellation_of_a_rejected_request_is_quiescent_at_once() {
    let spec = spec_with(Backend::Sglang, false, 1, 20.0, |rank| {
        rank.timing_model = TimingModelConfig::Fixed {
            prefill_ms: 20.0,
            decode_ms: 10.0,
        };
        rank.sglang.host_loop = true;
        rank.max_model_len = Some(20);
    });
    let source = Canceller::default()
        .submit(0.0, direct_request(1, 6, None))
        .submit(
            25.0,
            DirectRequest {
                tokens: (0..32).collect(),
                ..direct_request(2, 2, None)
            },
        )
        .cancel(35.0, [2]);
    let log = source.log();
    let report = run_external(spec, source).unwrap();
    let log = log.borrow();

    assert!(
        log.terminals
            .contains(&(2, 35.0, ReplayTerminalStatus::Canceled)),
        "{:?}",
        log.terminals
    );
    let settled: Vec<f64> = log
        .quiescent
        .iter()
        .filter(|(id, _)| *id == 2)
        .map(|(_, at_ms)| *at_ms)
        .collect();
    assert_eq!(settled, [35.0]);
    assert_eq!(
        record(&report, 1).terminal_status,
        ReplayTerminalStatus::Completed
    );
}

/// Under SGLang's `host_loop`, a cancelled running request can owe its rank
/// a forward that never ran it. Request 1 decodes on worker 0 when request 3
/// arrives there; the pass from 30 to 40 ms launches request 3's prefill, on
/// the GPU from 40 to 60 ms, and no decode. Cancelled at 35 ms, request 1
/// keeps its KV until that forward is observed, at 60 ms. Worker 1 completes
/// request 4 at 46 ms, during the observing pass, and must not settle
/// request 1.
#[test]
fn a_host_loop_cancellation_waits_for_a_forward_that_keeps_its_kv() {
    let spec = spec_with(Backend::Sglang, false, 2, 20.0, |rank| {
        rank.timing_model = TimingModelConfig::Fixed {
            prefill_ms: 20.0,
            decode_ms: 10.0,
        };
        rank.sglang.host_loop = true;
    });
    // Round-robin placement: requests 1 and 3 on worker 0, 2 and 4 on worker 1.
    let source = Canceller::default()
        .submit(0.0, direct_request(1, 6, None))
        .submit(5.0, direct_request(2, 1, None))
        .submit(25.0, direct_request(3, 1, None))
        .submit(26.0, direct_request(4, 1, None))
        .cancel(35.0, [1]);
    let log = source.log();
    run_external(spec, source).unwrap();
    let log = log.borrow();

    assert_eq!(
        log.terminals,
        [
            (2, 25.0, ReplayTerminalStatus::Completed),
            (1, 35.0, ReplayTerminalStatus::Canceled),
            (4, 46.0, ReplayTerminalStatus::Completed),
            (3, 60.0, ReplayTerminalStatus::Completed),
        ]
    );
    let settled: Vec<f64> = log
        .quiescent
        .iter()
        .filter(|(id, _)| *id == 1)
        .map(|(_, at_ms)| *at_ms)
        .collect();
    assert_eq!(settled, [60.0]);
}

/// With speculative decoding under `host_loop`, a request that finishes in
/// one forward is still a row of the next. Request 1 has one output: its
/// 20 ms prefill forward ends at 20, and the 10 ms decode forward that still
/// carries it runs from 20 to 30. Cancelled at 10, it is quiescent at 30, when
/// the pass that observes that forward completes. Without speculative
/// decoding SGLang drops the finished row, and it is quiescent at 20. Request
/// 2, submitted at 21, shows when the engine is free: its 20 ms prefill gives
/// its only token at 50 and at 41.
#[test]
fn a_host_loop_cancellation_waits_for_a_forward_that_still_carries_a_finished_row() {
    for (nextn, quiescent_ms, next_token_ms) in [(Some(1), 30.0, 50.0), (None, 20.0, 41.0)] {
        let spec = spec_with(Backend::Sglang, false, 1, 20.0, |rank| {
            rank.timing_model = TimingModelConfig::Fixed {
                prefill_ms: 20.0,
                decode_ms: 10.0,
            };
            rank.sglang.host_loop = true;
            rank.aic_nextn = nextn;
        });
        let source = Canceller::default()
            .submit(0.0, direct_request(1, 1, None))
            .submit(21.0, direct_request(2, 1, None))
            .cancel(10.0, [1]);
        let log = source.log();
        run_external(spec, source).unwrap();
        let log = log.borrow();
        assert_eq!(
            log.terminals[0],
            (1, 10.0, ReplayTerminalStatus::Canceled),
            "{nextn:?}"
        );
        assert_eq!(log.quiescent[0], (1, quiescent_ms), "{nextn:?}");
        assert_eq!(log.tokens, [(2, next_token_ms)], "{nextn:?}");
    }
}

/// A pass that completes at once schedules no completion. With a 0 ms decode
/// under SGLang's `host_loop`, the first decode forward is launched by the
/// pass that ends at 20 ms and takes no time, so the pass that observes it
/// starts and completes at 20 ms. A request cancelled at 10 ms is settled by
/// that pass, at 20 ms, and the source is not left waiting.
#[test]
fn a_host_loop_cancellation_settles_after_a_pass_that_completes_at_once() {
    let spec = spec_with(Backend::Sglang, false, 1, 20.0, |rank| {
        rank.timing_model = TimingModelConfig::Fixed {
            prefill_ms: 20.0,
            decode_ms: 0.0,
        };
        rank.sglang.host_loop = true;
    });
    let source = Canceller::default()
        .submit(0.0, direct_request(1, 6, None))
        .cancel(10.0, [1]);
    let log = source.log();
    run_external(spec, source).unwrap();
    let log = log.borrow();

    assert_eq!(log.terminals, [(1, 10.0, ReplayTerminalStatus::Canceled)]);
    assert_eq!(log.quiescent, [(1, 20.0)]);
}

/// On a disaggregated topology a request can decode while its handoff is
/// still open: the prefill worker releases the source between its passes.
/// With a 2 ms prefill pass, a 1 ms handoff and 1 ms decode passes, request 1
/// starts decoding at 3 ms, and its first decode pass ends at 4 ms. Request 2
/// keeps the prefill worker in a pass from 2.5 to 4.5 ms, so request 1's
/// source is not released before then.
///
/// Cancelled at 3.5 ms, inside its first decode pass, request 1 reports no
/// output: that pass's token is not client-visible, and the report records
/// no output and no completion for the request, also when that pass would
/// have completed it. Only request 2, with eight input tokens and one
/// output, is counted. On vLLM the request is quiescent at 4.5 ms, when the
/// prefill pass ends and `CancelSource` reaches its worker. On SGLang it is
/// quiescent at 4 ms, when the decode pass that had committed it ends.
#[test]
fn a_cancellation_with_an_open_handoff_reports_no_decode_output_or_completion() {
    for backend in [Backend::Vllm, Backend::Sglang] {
        for outputs in [6, 1] {
            let case = format!("{backend:?}, outputs={outputs}");
            let source = Canceller::default()
                .submit(0.0, direct_request(1, outputs, None))
                .submit(2.5, direct_request(2, 1, None))
                .cancel(3.5, [1]);
            let log = source.log();
            let report = run_external(spec(backend, true), source).unwrap();
            let log = log.borrow();

            assert!(
                !log.tokens.iter().any(|(id, _)| *id == 1),
                "{case}: {:?}",
                log.tokens
            );
            let terminals: Vec<_> = log.terminals.iter().filter(|(id, ..)| *id == 1).collect();
            assert_eq!(
                terminals,
                [&(1, 3.5, ReplayTerminalStatus::Canceled)],
                "{case}"
            );
            let settled: Vec<f64> = log
                .quiescent
                .iter()
                .filter(|(id, _)| *id == 1)
                .map(|(_, at_ms)| *at_ms)
                .collect();
            let quiescent_ms = if backend == Backend::Vllm { 4.5 } else { 4.0 };
            assert_eq!(settled, [quiescent_ms], "{case}");
            let cancelled = record(&report, 1);
            assert_eq!(
                cancelled.terminal_status,
                ReplayTerminalStatus::Canceled,
                "{case}"
            );
            assert_eq!(cancelled.output_length, 0, "{case}");
            assert_eq!(
                record(&report, 2).terminal_status,
                ReplayTerminalStatus::Completed,
                "{case}"
            );
            assert_eq!(report.request_counts.completed_requests, 1, "{case}");
            assert_eq!(report.request_counts.total_input_tokens, 8, "{case}");
            assert_eq!(report.request_counts.total_output_tokens, 1, "{case}");
        }
    }
}

/// A disaggregated SGLang topology with one prefill and one decode worker.
/// The prefill rank runs the host loop and takes eight prompt tokens per
/// forward; a forward takes 20 ms as a prefill and 10 ms as a decode, and a
/// handoff takes 1 ms. `tune` adjusts the prefill rank.
fn disagg_prefill_host_loop_spec(tune: impl FnOnce(&mut EngineConfig)) -> ReplaySpec {
    let mut prefill_rank = EngineConfig::for_backend(Backend::Sglang);
    prefill_rank.block_size = 4;
    prefill_rank.num_gpu_blocks = 256;
    prefill_rank.max_num_seqs = 2;
    prefill_rank.max_num_batched_tokens = 8;
    prefill_rank.enable_prefix_caching = false;
    prefill_rank.timing_model = TimingModelConfig::Fixed {
        prefill_ms: 20.0,
        decode_ms: 10.0,
    };
    prefill_rank.sglang.host_loop = true;
    prefill_rank.sglang.max_prefill_tokens = 8;
    prefill_rank.sglang.chunked_prefill_size = 8;
    tune(&mut prefill_rank);

    let mut decode_rank = EngineConfig::for_backend(Backend::Sglang);
    decode_rank.block_size = 4;
    decode_rank.num_gpu_blocks = 1024;
    decode_rank.max_num_seqs = 4;
    decode_rank.max_num_batched_tokens = 64;
    decode_rank.enable_prefix_caching = false;
    decode_rank.timing_model = TimingModelConfig::Fixed {
        prefill_ms: 20.0,
        decode_ms: 10.0,
    };

    let engine = ReplayEngineConfig {
        rank: decode_rank.clone(),
        prefill: Some(aisim_core::replay::ReplayRoleConfig {
            rank: prefill_rank,
            ..Default::default()
        }),
        decode: Some(aisim_core::replay::ReplayRoleConfig {
            rank: decode_rank,
            ..Default::default()
        }),
        ..Default::default()
    };
    let pool = WorkerPoolSpec {
        initial_workers: 1,
        ..Default::default()
    };
    ReplaySpec {
        version: CURRENT_REPLAY_SPEC_VERSION,
        encoder: None,
        topology: ReplayTopology::Disaggregated {
            prefill: pool.clone(),
            decode: pool,
            handoff_latency_ms: 1.0,
        },
        engine: serde_json::to_value(engine).unwrap(),
        adapters: Default::default(),
        max_sim_time_ms: None,
        max_in_flight: None,
        record_per_request: true,
        sla: Default::default(),
        requests: Vec::new(),
    }
}

/// On a disaggregated topology with `prefill.host_loop = true`, a request
/// cancelled between its prefill chunks leaves its prefill worker when the
/// pass in flight ends, while the forward that runs its latest chunk is not
/// observed yet. Quiescence waits for that observation.
///
/// The 32-token prompt runs in four 8-token chunks, on the GPU from 0, 20,
/// 40 and 60 ms and observed at 20, 40, 60 and 80 ms. Cancelled at 25 ms,
/// `CancelSource` waits for the pass that ends at 40 ms. Chunk 2, on the GPU
/// from 40 to 60 ms, is then in flight and is observed at 60 ms.
#[test]
fn a_host_loop_disagg_mid_chunk_cancellation_waits_for_observation_before_quiescence() {
    let source = Canceller::default()
        .submit(
            0.0,
            DirectRequest {
                tokens: (0..32).collect(),
                ..direct_request(1, 2, None)
            },
        )
        .cancel(25.0, [1]);
    let log = source.log();
    let report = run_external(disagg_prefill_host_loop_spec(|_| {}), source).unwrap();
    let log = log.borrow();

    assert_eq!(
        record(&report, 1).terminal_status,
        ReplayTerminalStatus::Canceled
    );
    let settled: Vec<f64> = log
        .quiescent
        .iter()
        .filter(|(id, _)| *id == 1)
        .map(|(_, at_ms)| *at_ms)
        .collect();
    assert_eq!(settled, [60.0]);
}

/// Under disaggregated SGLang with `prefill.host_loop = true`, cancelling a
/// request whose prefill forward was already launched into `host.in_flight`
/// defers its KV cleanup until the next iteration observes that forward.
/// Quiescence must wait for that observation (t = 40), not fire when
/// `CancelSource` executes at t = 20.
#[test]
fn a_host_loop_disagg_prefill_cancellation_waits_for_observation_before_quiescence() {
    let spec = disagg_prefill_host_loop_spec(|_| {});

    // Both 8-token requests arrive at t=0 with max_num_batched_tokens=8:
    // iteration 0 launches request 1 (gpu 0..20) and returns at 0;
    // iteration 1 launches request 2 (gpu 20..40) into host.in_flight while
    // observing request 1 at end_ms=20. Cancelling request 2 at 10 defers
    // CancelSource until t=20; at 20 CancelSource defers KV cleanup inside
    // host.in_flight, so quiescence must wait until observation at t=40.
    let source = Canceller::default()
        .submit(0.0, direct_request(1, 2, None))
        .submit(0.0, direct_request(2, 2, None))
        .cancel(10.0, [2]);
    let log = source.log();
    let report = run_external(spec, source).unwrap();
    let log = log.borrow();

    assert_eq!(
        record(&report, 1).terminal_status,
        ReplayTerminalStatus::Completed
    );
    assert_eq!(
        record(&report, 2).terminal_status,
        ReplayTerminalStatus::Canceled
    );
    let (_, quiescent_ms) = log
        .quiescent
        .iter()
        .find(|(id, _)| *id == 2)
        .expect("request 2 became quiescent");
    assert_eq!(
        *quiescent_ms, 40.0,
        "disagg prefill host-loop cancellation must wait until observation at 40 ms, got {quiescent_ms}"
    );
}
