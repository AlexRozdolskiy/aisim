// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A scheduler written against the public interface runs a replay.

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::sync::{Arc, Mutex};

use aisim_core::engine::generalized::{EngineIdentity, GeneralizedMockerEngine, SchedulerCommand};
use aisim_core::engine::{
    AdmissionEvent, Backend, Command, DecodeAcceptance, DecodeWork, EngineConfig, EngineFactory,
    EnginePassResult, ForwardPassMetrics, FrontendConfig, FrontendStage, IterationMs,
    MockerMetrics, OutputSignal, PassLaunchConfig, PrefillTotals, PrefillWork, RankWork, Request,
    Scheduler, SchedulerCommandEffects, SchedulerCommandResult, SchedulerRequest,
    TimingEvidenceSummary, TimingModel, TimingModelConfig,
};
use aisim_core::replay::{
    DirectRequest, ProviderSpec, ReplayAdapters, ReplayEngineConfig, ReplayEngineFactory,
    ReplayRequest, ReplaySpec, ReplayTerminalStatus, ReplayTopology, ReplayWorkloadSource,
    Replayer, WorkerPoolSpec,
};
use uuid::Uuid;

struct QueuedRequest {
    uuid: Uuid,
    input_tokens: usize,
    remaining: usize,
    emitted: usize,
}

/// One request at a time, one token per pass, no KV cache. A pass takes the
/// shared iteration price when shared timing is enabled, else what `timing`
/// says of one decode request.
struct Fifo {
    dp_rank: u32,
    queue: VecDeque<QueuedRequest>,
    scheduled_at_ms: Option<f64>,
    shared_timing: bool,
    timing: Arc<dyn TimingModel>,
    /// Takes no step before this time, as if a transfer ended then.
    held_until_ms: Option<f64>,
    /// The batch size its prefill totals claim; one request is the truth.
    claimed_prefill_batch: usize,
}

fn fifo(
    dp_rank: u32,
    timing: Arc<dyn TimingModel>,
    shared_timing: bool,
) -> anyhow::Result<Box<dyn Scheduler>> {
    Ok(Box::new(Fifo {
        dp_rank,
        queue: VecDeque::new(),
        scheduled_at_ms: None,
        shared_timing,
        timing,
        held_until_ms: None,
        claimed_prefill_batch: 1,
    }))
}

impl Scheduler for Fifo {
    fn add_request(
        &mut self,
        request: SchedulerRequest,
        _allow_immediate_admission: bool,
        _now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects> {
        let uuid = request.uuid.unwrap_or_else(Uuid::new_v4);
        self.queue.push_back(QueuedRequest {
            uuid,
            input_tokens: request.tokens.len(),
            remaining: request.effective_max_output_tokens(),
            emitted: 0,
        });
        Ok(SchedulerCommandEffects::new(
            SchedulerCommandResult::Submitted(uuid),
        ))
    }

    fn finish_request(
        &mut self,
        request_id: Uuid,
        _allow_immediate_admission: bool,
        _now_ms: Option<f64>,
    ) -> anyhow::Result<SchedulerCommandEffects> {
        let before = self.queue.len();
        self.queue.retain(|request| request.uuid != request_id);
        Ok(if self.queue.len() == before {
            SchedulerCommandEffects::new(SchedulerCommandResult::Noop)
        } else {
            SchedulerCommandEffects::new(SchedulerCommandResult::Applied).retire(request_id)
        })
    }

    fn has_requests(&self) -> bool {
        !self.queue.is_empty() && self.held_until_ms.is_none()
    }

    fn next_internal_deadline_ms(&self) -> Option<f64> {
        self.held_until_ms.filter(|_| !self.queue.is_empty())
    }

    fn process_internal_work(&mut self, now_ms: f64) {
        self.held_until_ms = self.held_until_ms.filter(|held| now_ms < *held);
    }

    fn schedule(&mut self, now_ms: f64, _throttle_prefills: bool) -> anyhow::Result<RankWork> {
        self.scheduled_at_ms = Some(now_ms);
        let mut work = RankWork::idle(self.dp_rank);
        if self.shared_timing {
            let request = self.queue.front().expect("pass has a request");
            if request.emitted == 0 {
                work.prefill = Some(PrefillWork::new(
                    PrefillTotals {
                        batch_size: self.claimed_prefill_batch,
                        new_tokens: request.input_tokens,
                        prefix_tokens: 0,
                    },
                    vec![(request.input_tokens, 0, request.input_tokens)],
                ));
            } else {
                let context_length = request.input_tokens + request.emitted;
                work.decode = Some(DecodeWork::new(
                    1,
                    context_length,
                    context_length,
                    64,
                    vec![context_length],
                    vec![1],
                    1,
                ));
            }
        }
        Ok(work)
    }

    fn update_from_output(&mut self, _now_ms: f64) {}

    fn make_stats(&self) -> MockerMetrics {
        MockerMetrics {
            running_requests: self.queue.len().min(1) as u64,
            waiting_requests: self.queue.len().saturating_sub(1) as u64,
            sglang_cache_hit_tokens: 4,
            sglang_cache_total_tokens: 8,
            ..MockerMetrics::default()
        }
    }

    fn resolve_pass(
        &mut self,
        iteration: Option<&IterationMs>,
    ) -> anyhow::Result<EnginePassResult> {
        let duration_ms = if self.shared_timing {
            iteration
                .expect("model work is priced by the injected provider")
                .total_ms
        } else {
            anyhow::ensure!(iteration.is_none(), "idle work is priced by the scheduler");
            self.timing.predict_decode_ms(1, 1, 1, 1)?
        };
        let now_ms = self.scheduled_at_ms.take().expect("pass was scheduled");
        let request = self.queue.front().expect("pass has a request");
        let uuid = request.uuid;
        let newly_admitted = request.emitted == 0;
        let metrics = ForwardPassMetrics {
            num_prefill_requests: u32::from(newly_admitted),
            sum_prefill_tokens: if newly_admitted {
                request.input_tokens as u64
            } else {
                0
            },
            num_decode_requests: u32::from(!newly_admitted),
            sum_decode_kv_tokens: if newly_admitted {
                0
            } else {
                (request.input_tokens + request.emitted) as u64
            },
            num_queued_prefill: (self.queue.len() - 1) as u32,
            sum_queued_prefill_tokens: self
                .queue
                .iter()
                .skip(1)
                .map(|request| request.input_tokens as u64)
                .sum(),
            duration_ms,
            ..ForwardPassMetrics::default()
        };
        let request = self.queue.front_mut().expect("pass has a request");
        request.emitted += 1;
        request.remaining -= 1;
        let completed = request.remaining == 0;
        if completed {
            self.queue.pop_front();
        }
        let mut pass = EnginePassResult::new(
            now_ms + duration_ms,
            vec![OutputSignal {
                uuid,
                token_id: Some(0),
                completed,
                rejected: false,
                handoff_delay_ms: None,
                cached_tokens: None,
            }],
        );
        pass.committed_requests.push(uuid);
        pass.set_forward_pass_metrics(metrics);
        if !newly_admitted {
            pass.decode_acceptance = DecodeAcceptance {
                accepted_tokens: 1,
                forwards: 1,
            };
        }
        if newly_admitted {
            pass.admissions.push(AdmissionEvent {
                uuid,
                reused_input_tokens: 0,
                cache_tier_attribution: None,
            });
        }
        Ok(pass)
    }

    fn is_drained(&self) -> bool {
        self.queue.is_empty()
    }

    fn decode_load(&self) -> Option<(usize, usize)> {
        let tokens = self.queue.iter().map(|r| r.input_tokens + r.emitted).sum();
        Some((tokens, self.queue.len()))
    }
}

fn request(id: &str, output_tokens: usize) -> ReplayRequest {
    ReplayRequest {
        cache_salt: None,
        id: id.to_string(),
        arrival_time_ms: 0.0,
        input_tokens: 4,
        input_token_ids: None,
        output_tokens,
        output_token_ids: None,
        dp_rank: None,
        prefill_dp_rank: None,
        kv_hints: None,
        session_id: None,
        turn_index: None,
        metadata: serde_json::Value::Null,
    }
}

fn engine_config() -> EngineConfig {
    EngineConfig {
        timing_model: TimingModelConfig::Fixed {
            prefill_ms: 1.0,
            decode_ms: 2.0,
        },
        ..EngineConfig::default()
    }
}

fn replay_spec(requests: Vec<ReplayRequest>) -> ReplaySpec {
    let config = ReplayEngineConfig {
        dp_size: 1,
        tensor_parallel_size: 1,
        rank: engine_config(),
        ..ReplayEngineConfig::default()
    };
    ReplaySpec {
        version: 1,
        encoder: None,
        topology: ReplayTopology::Aggregated {
            workers: WorkerPoolSpec {
                initial_workers: 1,
                startup_delay_ms: 0.0,
            },
        },
        engine: serde_json::to_value(config).unwrap(),
        adapters: ReplayAdapters {
            placement: ProviderSpec::round_robin(),
            scaling: ProviderSpec::no_scaling(),
        },
        max_sim_time_ms: None,
        max_in_flight: None,
        record_per_request: true,
        sla: Default::default(),
        requests,
    }
}

#[rstest::rstest]
#[case::default(1.0)]
#[case::zero_is_unscaled(0.0)]
fn a_scheduler_outside_the_crate_runs_a_replay_with_telemetry(#[case] speedup_ratio: f64) {
    let mut spec = replay_spec(vec![request("a", 3), request("b", 5), request("c", 2)]);
    for request in &mut spec.requests {
        request.session_id = Some(request.id.clone());
    }
    spec.engine["rank"]["speedup_ratio"] = speedup_ratio.into();
    // The scheduler prices each pass with the timing provider it is built
    // with: the configuration's fixed model, 2 ms per decode pass.
    let factory = ReplayEngineFactory::new()
        .with_scheduler(|identity, timing| fifo(identity.dp_rank, timing, false));

    let report = Replayer::new(spec, factory)
        .unwrap()
        .with_telemetry_capture(1.0)
        .unwrap()
        .run()
        .unwrap();

    assert_eq!(report.request_counts.completed_requests, 3);
    assert_eq!(report.request_counts.total_output_tokens, 10);
    let capture = report.telemetry.as_ref().unwrap();
    assert!(!capture.samples.is_empty());
    for row in &capture.samples {
        let counts = row.sample.running_sessions.as_ref().unwrap();
        assert_eq!(counts.fleet_running_sessions, None);
        assert_eq!(counts.workers[0].running_sessions, None);
    }
    let finished: Vec<(Option<&str>, f64)> = report
        .per_request
        .iter()
        .map(|record| (record.request_id.as_deref(), record.terminal_time_ms))
        .collect();
    assert_eq!(
        finished,
        [(Some("a"), 6.0), (Some("b"), 16.0), (Some("c"), 20.0)]
    );
}

#[derive(Default)]
struct RecordingTiming {
    iterations: Mutex<Vec<Vec<RankWork>>>,
}

impl TimingModel for RecordingTiming {
    fn predict_prefill_ms(&self, _: usize, _: usize, _: usize) -> anyhow::Result<f64> {
        anyhow::bail!("shared iteration timing must price prefill")
    }

    fn predict_decode_ms(&self, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<f64> {
        anyhow::bail!("shared iteration timing must price decode")
    }

    fn predict_iteration_ms(&self, ranks: &[RankWork]) -> anyhow::Result<Option<IterationMs>> {
        self.iterations.lock().unwrap().push(ranks.to_vec());
        let duration_ms = if ranks[0].prefill.is_some() { 7.0 } else { 2.0 };
        Ok(Some(IterationMs::new(duration_ms)))
    }
}

#[test]
fn an_external_scheduler_uses_shared_iteration_timing_for_model_work() {
    let spec = replay_spec(vec![request("priced", 3)]);
    let timing = Arc::new(RecordingTiming::default());
    let factory = ReplayEngineFactory::with_timing_model(timing.clone())
        .with_scheduler(|identity, timing| fifo(identity.dp_rank, timing, true));
    let report = Replayer::new(spec, factory).unwrap().run().unwrap();

    // Independent timing oracle: one 7 ms prefill and two 2 ms decodes.
    assert_eq!(report.request_counts.completed_requests, 1);
    assert_eq!(report.request_counts.total_output_tokens, 3);
    assert_eq!(report.per_request[0].terminal_time_ms, 11.0);
    assert_eq!(report.per_request[0].request_id.as_deref(), Some("priced"));

    // The provider saw the work the scheduler reported: one prefill of the
    // prompt, then one decode per later token.
    let iterations = timing.iterations.lock().unwrap();
    let work: Vec<(Option<usize>, Option<usize>)> = iterations
        .iter()
        .map(|ranks| {
            (
                ranks[0].prefill.as_ref().map(|work| work.totals.new_tokens),
                ranks[0].decode.as_ref().map(|work| work.active_kv_tokens),
            )
        })
        .collect();
    assert_eq!(work, [(Some(4), None), (None, Some(5)), (None, Some(6))]);
}

#[rstest::rstest]
#[case::slower("speedup_ratio", 0.5, "speedup_ratio must be 0 or 1")]
#[case::faster("speedup_ratio", 2.0, "speedup_ratio must be 0 or 1")]
#[case::faster_decode("decode_speedup_ratio", 2.0, "decode_speedup_ratio must be 1")]
fn a_supplied_scheduler_rejects_speedup_before_building(
    #[case] field: &str,
    #[case] ratio: f64,
    #[case] expected: &str,
) {
    let mut config = engine_config();
    match field {
        "speedup_ratio" => config.speedup_ratio = ratio,
        _ => config.decode_speedup_ratio = ratio,
    }
    // A custom scheduler cannot receive the ratio, so the factory rejects
    // it before it calls the builder.
    let factory = EngineFactory::new(config).unwrap().with_scheduler(|_, _| {
        panic!("unsupported speedup must be rejected before building the scheduler")
    });
    let identity = EngineIdentity::new(0).rank(0, NonZeroU32::MIN);
    let error = factory.build_rank(identity).err().unwrap();
    assert!(error.to_string().contains(expected), "{error:#}");
}

#[test]
fn a_pass_completes_with_the_statistics_the_scheduler_reports() {
    let mut engine = EngineFactory::new(engine_config())
        .unwrap()
        .with_scheduler(|identity, timing| fifo(identity.dp_rank, timing, false))
        .build(EngineIdentity::new(0), NonZeroU32::MIN)
        .unwrap();
    let submit = Command::Submit(Request {
        cache_salt: None,
        request_id: Uuid::from_u128(1),
        tokens: vec![1; 4],
        max_output_tokens: 2,
        output_token_ids: None,
        session_id: None,
        images: Vec::new(),
        kv_hint: None,
    });
    engine
        .apply_command_effects(SchedulerCommand::new(0, submit), 0.0)
        .unwrap();

    let started = engine.execute_pass(0.0).unwrap().unwrap();
    let completed = engine
        .complete_pass(started.pass_id, started.end_ms)
        .unwrap();

    let metrics = &completed.effects.by_rank[0].effects.metrics;
    assert_eq!(
        (
            metrics.sglang_cache_hit_tokens,
            metrics.sglang_cache_total_tokens
        ),
        (4, 8)
    );
    // What the scheduler set with `set_forward_pass_metrics`.
    let fpm = &completed.effects.by_rank[0].effects.forward_pass_metrics;
    assert_eq!(
        (
            fpm.num_prefill_requests,
            fpm.sum_prefill_tokens,
            fpm.duration_ms
        ),
        (1, 4, 2.0)
    );
    // The prefill pass accepted no decode token; the decode pass reports one.
    assert_eq!(
        completed.effects.by_rank[0].effects.decode_acceptance,
        DecodeAcceptance::default()
    );
    let started = engine.execute_pass(started.end_ms).unwrap().unwrap();
    let completed = engine
        .complete_pass(started.pass_id, started.end_ms)
        .unwrap();
    assert_eq!(
        completed.effects.by_rank[0].effects.decode_acceptance,
        DecodeAcceptance {
            accepted_tokens: 1,
            forwards: 1
        }
    );
}

#[rstest::rstest]
fn a_replay_advances_to_the_deadline_a_scheduler_reports(#[values(false, true)] host_loop: bool) {
    let mut spec = replay_spec(vec![request("a", 3)]);
    if host_loop {
        spec.engine["rank"]["backend"] = "sglang".into();
        spec.engine["rank"]["sglang"]["host_loop"] = true.into();
    }
    let factory = ReplayEngineFactory::new().with_scheduler(|identity, timing| {
        Ok(Box::new(Fifo {
            dp_rank: identity.dp_rank,
            queue: VecDeque::new(),
            scheduled_at_ms: None,
            shared_timing: false,
            timing,
            held_until_ms: Some(30.0),
            claimed_prefill_batch: 1,
        }))
    });

    let report = Replayer::new(spec, factory)
        .unwrap()
        .with_telemetry_capture(1.0)
        .unwrap()
        .run()
        .unwrap();

    // Three 2 ms passes that start at the deadline, not at arrival.
    assert_eq!(report.request_counts.completed_requests, 1);
    assert_eq!(report.per_request[0].terminal_time_ms, 36.0);
    let mut prefill = (0, 0.0);
    let mut decode = (0, 0.0);
    for row in report.telemetry.unwrap().samples {
        if let Some(batches) = row.sample.decode_forward_batches {
            prefill.0 += batches.prefill_only.pass_count;
            prefill.1 += batches.prefill_only.duration_ms;
            decode.0 += batches.decode_only.pass_count;
            decode.1 += batches.decode_only.duration_ms;
        }
    }
    assert_eq!(prefill, (1, 2.0));
    assert_eq!(decode, (2, 4.0));
}

#[test]
fn a_cancel_removes_the_request_from_the_supplied_scheduler() {
    let mut engine = EngineFactory::new(engine_config())
        .unwrap()
        .with_scheduler(|identity, timing| fifo(identity.dp_rank, timing, false))
        .build(EngineIdentity::new(0), NonZeroU32::MIN)
        .unwrap();
    let request_id = Uuid::from_u128(1);
    let submit = Command::Submit(Request {
        cache_salt: None,
        request_id,
        tokens: vec![1; 4],
        max_output_tokens: 2,
        output_token_ids: None,
        session_id: None,
        images: Vec::new(),
        kv_hint: None,
    });
    let cancel = Command::CancelRequest {
        request_id,
        discard_pending_output: false,
    };
    for (command, drained) in [(submit, false), (cancel, true)] {
        engine
            .apply_command_effects(SchedulerCommand::new(0, command), 0.0)
            .unwrap();
        assert_eq!(engine.is_drained(), drained);
    }
}

#[rstest::rstest]
fn a_supplied_scheduler_holds_a_canceled_request_until_its_pass_ends(
    #[values(1, 2)] output_tokens: usize,
) {
    struct CancelInFlight {
        submitted: bool,
        canceled: bool,
        output_tokens: usize,
        feedback: Arc<Mutex<Vec<(f64, &'static str)>>>,
    }

    impl ReplayWorkloadSource for CancelInFlight {
        fn next_wakeup_ms(&mut self) -> Option<f64> {
            if !self.submitted {
                Some(0.0)
            } else {
                (!self.canceled).then_some(1.0)
            }
        }

        fn pop_ready(&mut self, _: f64, _: usize) -> anyhow::Result<Vec<DirectRequest>> {
            if std::mem::replace(&mut self.submitted, true) {
                return Ok(Vec::new());
            }
            Ok(vec![DirectRequest {
                uuid: Some(Uuid::from_u128(1)),
                tokens: vec![1; 4],
                max_output_tokens: self.output_tokens,
                ..Default::default()
            }])
        }

        fn pop_cancellations(&mut self, now_ms: f64) -> anyhow::Result<Vec<Uuid>> {
            Ok(
                if now_ms == 1.0 && !std::mem::replace(&mut self.canceled, true) {
                    vec![Uuid::from_u128(1)]
                } else {
                    Vec::new()
                },
            )
        }

        fn on_output_token(&mut self, _: Uuid, _: u32, _: f64) -> anyhow::Result<()> {
            panic!("canceled pass output must be suppressed");
        }

        fn on_causal_terminal(
            &mut self,
            uuid: Uuid,
            now_ms: f64,
            status: ReplayTerminalStatus,
        ) -> anyhow::Result<()> {
            assert_eq!(uuid, Uuid::from_u128(1));
            assert_eq!(status, ReplayTerminalStatus::Canceled);
            self.feedback.lock().unwrap().push((now_ms, "terminal"));
            Ok(())
        }

        fn on_quiescent(&mut self, uuid: Uuid, now_ms: f64) -> anyhow::Result<()> {
            assert_eq!(uuid, Uuid::from_u128(1));
            self.feedback.lock().unwrap().push((now_ms, "quiescent"));
            Ok(())
        }

        fn is_drained(&self) -> bool {
            self.feedback.lock().unwrap().len() == 2
        }
    }

    let feedback = Arc::new(Mutex::new(Vec::new()));
    let source = CancelInFlight {
        submitted: false,
        canceled: false,
        output_tokens,
        feedback: feedback.clone(),
    };
    let factory = ReplayEngineFactory::new()
        .with_scheduler(|identity, timing| fifo(identity.dp_rank, timing, false));
    let report = Replayer::new(replay_spec(Vec::new()), factory)
        .unwrap()
        .run_with_source(Box::new(source))
        .unwrap();

    // Fifo commits a 2 ms pass at 0 ms, including when it eagerly removes a
    // request that would finish in that pass. Cancellation at 1 ms suppresses
    // its output, but its committed membership holds quiescence until 2 ms.
    assert_eq!(
        *feedback.lock().unwrap(),
        [(1.0, "terminal"), (2.0, "quiescent")]
    );
    assert_eq!(report.request_counts.completed_requests, 0);
    assert_eq!(report.request_counts.total_output_tokens, 0);
}

#[test]
fn a_rank_reports_the_decode_load_of_its_scheduler() {
    let rank = EngineFactory::new(engine_config())
        .unwrap()
        .with_scheduler(|identity, timing| fifo(identity.dp_rank, timing, false))
        .build_rank(EngineIdentity::new(0).rank(0, NonZeroU32::MIN))
        .unwrap();
    assert_eq!(rank.decode_load(), Some((0, 0)));
}

#[test]
fn a_supplied_scheduler_rejects_what_it_does_not_own() {
    let build = |config: EngineConfig| {
        EngineFactory::new(config)
            .unwrap()
            .with_scheduler(|identity, timing| fifo(identity.dp_rank, timing, false))
            .build(EngineIdentity::new(0), NonZeroU32::MIN)
    };
    let launch = PassLaunchConfig {
        decode_ms: 1.0,
        piecewise_ms: 1.0,
        eager_ms: 1.0,
        max_cudagraph_capture_size: 512,
        eager_queue_fraction: 0.0,
    };
    assert!(
        build(EngineConfig {
            launch: Some(launch),
            ..engine_config()
        })
        .is_err()
    );
    let host_offload = serde_json::json!({ "num_host_blocks": 8 });
    let error = build(EngineConfig {
        native_host_offload: Some(serde_json::from_value(host_offload).unwrap()),
        kv_cache_bytes_per_token: Some(1024),
        ..engine_config()
    })
    .err()
    .unwrap();
    assert!(
        format!("{error:#}").contains("unset host_offload"),
        "{error:#}"
    );
    // SGLang frontend stages run inside the SGLang scheduler.
    let mut with_frontend = EngineConfig {
        backend: Backend::Sglang,
        frontend: Some(FrontendConfig {
            stages: vec![FrontendStage {
                workers: 1,
                service_ms: 4.0,
                concurrency_scale: Vec::new(),
            }],
        }),
        ..engine_config()
    };
    with_frontend.sglang.host_loop = true;
    let error = build(with_frontend).err().unwrap();
    assert!(format!("{error:#}").contains("unset frontend"), "{error:#}");

    let mut engine = build(engine_config()).unwrap();
    let handoff = Command::ReleaseSource {
        handoff_id: Uuid::from_u128(9).into(),
    };
    assert!(
        engine
            .apply_command_effects(SchedulerCommand::new(0, handoff), 0.0)
            .is_err()
    );

    // Belady ranks victims in the built-in KV manager.
    let materialized = ReplayRequest {
        input_token_ids: Some(vec![1; 4]),
        ..request("a", 1)
    };
    let mut spec = replay_spec(vec![materialized]);
    spec.engine["kv_eviction_policy"] = "belady".into();
    let factory = ReplayEngineFactory::new()
        .with_scheduler(|identity, timing| fifo(identity.dp_rank, timing, false));
    let error = Replayer::new(spec, factory)
        .and_then(|replayer| replayer.run())
        .err()
        .unwrap();
    assert!(format!("{error:#}").contains("Belady policy"), "{error:#}");
}

#[test]
fn a_disaggregated_request_fails_on_a_scheduler_without_handoff_commands() {
    let pool = WorkerPoolSpec {
        initial_workers: 1,
        startup_delay_ms: 0.0,
    };
    let mut spec = replay_spec(vec![request("a", 2)]);
    spec.topology = ReplayTopology::Disaggregated {
        prefill: pool.clone(),
        decode: pool,
        handoff_latency_ms: 0.0,
    };
    spec.adapters.placement.config = serde_json::json!({ "load_balance_method": "total_tokens" });
    let factory = ReplayEngineFactory::new()
        .with_scheduler(|identity, timing| fifo(identity.dp_rank, timing, false));

    // The replay does not stop: the request whose prefill submission the
    // scheduler rejects ends as failed.
    let report = Replayer::new(spec, factory).unwrap().run().unwrap();
    assert_eq!(report.request_counts.completed_requests, 0);
    let record = &report.per_request[0];
    assert_eq!(format!("{:?}", record.terminal_status), "Failed");
    assert_eq!(record.admission_count, 0);
}

/// Synthetic phase timing that exposes recorded wait through power evidence.
struct WaitTracking {
    phase_ms: f64,
    wait_ms: Mutex<f64>,
}

impl WaitTracking {
    fn new(phase_ms: f64) -> Self {
        Self {
            phase_ms,
            wait_ms: Mutex::new(0.0),
        }
    }
}

impl TimingModel for WaitTracking {
    fn predict_prefill_ms(&self, _: usize, _: usize, _: usize) -> anyhow::Result<f64> {
        Ok(self.phase_ms)
    }

    fn predict_decode_ms(&self, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<f64> {
        Ok(self.phase_ms)
    }

    fn power_evidence_summary(&self) -> Option<(TimingEvidenceSummary, f64, f64)> {
        Some((
            TimingEvidenceSummary::default(),
            0.0,
            *self.wait_ms.lock().unwrap(),
        ))
    }

    fn tracks_attention_dp_wait(&self) -> bool {
        true
    }

    fn record_phase_priced_wait(&self, wait_ms: f64) -> anyhow::Result<()> {
        *self.wait_ms.lock().unwrap() += wait_ms;
        Ok(())
    }
}

#[test]
fn a_self_priced_pass_with_a_non_finite_end_is_an_error() {
    let timing = Arc::new(WaitTracking::new(f64::INFINITY));
    let mut engine = EngineFactory::with_timing_model(engine_config(), timing)
        .unwrap()
        .with_scheduler(|identity, timing| fifo(identity.dp_rank, timing, false))
        .build(EngineIdentity::new(0), NonZeroU32::new(2).unwrap())
        .unwrap();
    let submit = Command::Submit(Request {
        cache_salt: None,
        request_id: Uuid::from_u128(1),
        tokens: vec![1; 4],
        max_output_tokens: 1,
        output_token_ids: None,
        session_id: None,
        images: Vec::new(),
        kv_hint: None,
    });
    engine
        .apply_command_effects(SchedulerCommand::new(0, submit), 0.0)
        .unwrap();

    assert!(engine.execute_pass(0.0).is_err());
}

#[test]
fn work_whose_totals_disagree_with_its_requests_is_an_error() {
    let mut engine = EngineFactory::new(engine_config())
        .unwrap()
        .with_scheduler(|identity, timing| {
            Ok(Box::new(Fifo {
                dp_rank: identity.dp_rank,
                queue: VecDeque::new(),
                scheduled_at_ms: None,
                shared_timing: true,
                timing,
                held_until_ms: None,
                claimed_prefill_batch: 2,
            }))
        })
        .build(EngineIdentity::new(0), NonZeroU32::MIN)
        .unwrap();
    let submit = Command::Submit(Request {
        cache_salt: None,
        request_id: Uuid::from_u128(1),
        tokens: vec![1; 4],
        max_output_tokens: 1,
        output_token_ids: None,
        session_id: None,
        images: Vec::new(),
        kv_hint: None,
    });
    engine
        .apply_command_effects(SchedulerCommand::new(0, submit), 0.0)
        .unwrap();

    let error = engine.execute_pass(0.0).err().unwrap();
    assert!(format!("{error:#}").contains("disagree"), "{error:#}");
}

#[rstest::rstest]
#[case::custom_only([false, false], [4.0, 10.0], 6.0)]
#[case::custom_then_builtin([false, true], [4.0, 10.0], 6.0)]
fn self_priced_attention_dp_wait_reaches_power_evidence(
    #[case] builtin: [bool; 2],
    #[case] phase_ms: [f64; 2],
    #[case] expected_wait_ms: f64,
) -> anyhow::Result<()> {
    let timing = phase_ms.map(|ms| Arc::new(WaitTracking::new(ms)));
    let mut engine = GeneralizedMockerEngine::new_with_rank_factory(
        EngineIdentity::new(0),
        NonZeroU32::new(2).unwrap(),
        |identity| {
            let rank = identity.dp_rank as usize;
            let factory = EngineFactory::with_timing_model(engine_config(), timing[rank].clone())?;
            let factory = if builtin[rank] {
                factory
            } else {
                factory.with_scheduler(|identity, timing| fifo(identity.dp_rank, timing, false))
            };
            factory.build_rank(identity)
        },
    )?;

    // Start away from zero and run twice: forward duration is relative to
    // each pass's own start, not its absolute end or the group's boundary.
    let mut now_ms = 7.5;
    for pass_index in 0..2 {
        for dp_rank in 0..2 {
            engine.apply_command_effects(
                SchedulerCommand::new(
                    dp_rank,
                    Command::Submit(Request {
                        cache_salt: None,
                        request_id: Uuid::from_u128(1 + 2 * pass_index + u128::from(dp_rank)),
                        tokens: vec![1; 4],
                        max_output_tokens: 1,
                        output_token_ids: None,
                        session_id: None,
                        images: Vec::new(),
                        kv_hint: None,
                    }),
                ),
                now_ms,
            )?;
        }
        let started = engine.execute_pass(now_ms)?.expect("both ranks are ready");
        assert_eq!(started.by_rank.len(), 2);
        for (rank, duration_ms) in phase_ms.iter().enumerate() {
            assert_eq!(started.by_rank[rank].rank_end_ms, now_ms + duration_ms);
        }
        now_ms = started.end_ms;
        let completed = engine.complete_pass(started.pass_id, now_ms)?;
        for (rank, effects) in completed.effects.by_rank.iter().enumerate() {
            // Telemetry rejects a snapshot that names another rank.
            assert_eq!(effects.effects.metrics.dp_rank, rank as u32);
            if !builtin[rank] {
                assert_eq!(
                    effects.effects.forward_pass_metrics.duration_ms,
                    phase_ms[rank]
                );
            }
        }
        assert_eq!(
            completed
                .effects
                .by_rank
                .iter()
                .flat_map(|rank| &rank.effects.outputs)
                .filter(|output| output.completed)
                .count(),
            2,
        );
        assert!(engine.is_drained());

        // Power diagnostics consume the phase-priced wait in this summary.
        // With 4 and 10 active rank-ms, wait is 2 * 10 - (4 + 10) = 6 ms.
        let recorded_wait_ms: f64 = timing
            .iter()
            .map(|provider| {
                let (_, iteration_wait_ms, phase_wait_ms) =
                    provider.power_evidence_summary().unwrap();
                assert_eq!(iteration_wait_ms, 0.0, "no whole-iteration price");
                phase_wait_ms
            })
            .sum();
        assert_eq!(recorded_wait_ms, (pass_index + 1) as f64 * expected_wait_ms);
    }
    Ok(())
}
