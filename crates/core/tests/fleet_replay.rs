// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for `aisim_core::fleet`: JSONL/Mooncake trace playback,
//! AISim telemetry capture (`aisimulate.replay.telemetry.v1`), dynamic plan
//! changes with graceful draining, and custom router/policy adapters.

use std::collections::BTreeMap;
use std::io::Write;

use aisim_core::fleet::{
    BuiltinFleetRouter, FleetArrivalContext, FleetPolicyMatch, FleetRoutingPolicy, FleetSimConfig,
    collect_regions, run_simulation, run_simulation_with_adapters,
};
use serde_json::{Value, json};
use tempfile::NamedTempFile;

/// Minimal custom [`FleetRoutingPolicy`] proving pluggable arrival-time policy
/// adapters work without coupling `aisim-core` to any external policy AST.
#[derive(Default)]
struct TierRoutingPolicy {
    tier_map: BTreeMap<String, (String, Vec<String>)>,
    raw: Option<Value>,
}

impl FleetRoutingPolicy for TierRoutingPolicy {
    fn update_policy(&mut self, policy: &Value) -> anyhow::Result<()> {
        self.tier_map.clear();
        if let Some(obj) = policy.as_object() {
            for (tier, spec) in obj {
                let primary = spec["target"].as_str().unwrap_or("default").to_owned();
                let spill = spec["spillover"]
                    .as_array()
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect()
                    })
                    .unwrap_or_default();
                self.tier_map.insert(tier.clone(), (primary, spill));
            }
        }
        self.raw = Some(policy.clone());
        Ok(())
    }

    fn has_policy(&self) -> bool {
        !self.tier_map.is_empty()
    }

    fn active_policy_json(&self) -> Option<Value> {
        self.raw.clone()
    }

    fn evaluate(&self, ctx: &FleetArrivalContext<'_>) -> Option<FleetPolicyMatch> {
        let tier = ctx.sla_tier?;
        let (target, spill) = self.tier_map.get(tier)?;
        Some(FleetPolicyMatch {
            matched_rule_id: Some(format!("tier:{tier}")),
            target_pool_id: target.clone(),
            spillover_pool_ids: spill.clone(),
        })
    }
}

#[test]
fn jsonl_trace_playback_with_aisim_telemetry_capture() {
    let mut trace_file = NamedTempFile::with_suffix(".jsonl").unwrap();
    // Mix canonical JSON and Mooncake-style rows with shared prefix hashes.
    writeln!(
        trace_file,
        "{}",
        json!({
            "timestamp_ms": 1000.0,
            "request_id": "req-a",
            "model": "llama",
            "region": "us-east",
            "sla_tier": "realtime",
            "input_tokens": 256,
            "output_tokens": 24,
            "hash_ids": [101, 102, 103]
        })
    )
    .unwrap();
    writeln!(
        trace_file,
        "{}",
        json!({
            "timestamp_ms": 1500.0,
            "request_id": "req-b",
            "model": "llama",
            "region": "us-east",
            "sla_tier": "realtime",
            "input_tokens": 256,
            "output_tokens": 24,
            "hash_ids": [101, 102, 103]
        })
    )
    .unwrap();

    let cfg: FleetSimConfig = serde_json::from_value(json!({
        "duration_ms": 5000.0,
        "regions": ["us-east"],
        "pools": [
            {
                "id": "pool-fast",
                "region": "us-east",
                "model": "llama",
                "engine": {
                    "hardware": "gb300_sxm",
                    "replicas": 1,
                    "kv_cache": { "block_size": 64, "prefix_caching": true }
                }
            }
        ],
        "trace": {
            "path": trace_file.path().to_str().unwrap(),
            "format": "jsonl",
            "normalize_timestamps": true
        },
        "sla_tiers": [
            { "tier": "realtime", "max_ttft_ms": 2000.0, "max_tpot_ms": 100.0 }
        ],
        "capture": {
            "enabled": true,
            "sample_interval_ms": 500.0,
            "include_per_request_details": true,
            "include_request_lifecycle": true,
            "include_aisim_pool_captures": true
        }
    }))
    .unwrap();

    let out = run_simulation(cfg).unwrap();
    assert_eq!(out.records.len(), 2);
    assert!(
        out.records
            .iter()
            .all(|r| r.ok && r.status_code == Some(200))
    );
    assert!(out.records.iter().all(|r| r.meets_sla == Some(true)));

    // Second request sharing [101, 102, 103] sees prefix KV reuse via AISim.
    let second = out
        .records
        .iter()
        .find(|r| r.request_id.as_deref() == Some("req-b"))
        .unwrap();
    assert!(
        second.reused_input_tokens.unwrap_or(0) > 0,
        "expected KV prefix reuse on req-b, got {:?}",
        second.reused_input_tokens
    );

    // Verify AISim telemetry envelope & null-for-unobserved serialization.
    let tel = out.telemetry.as_ref().expect("telemetry enabled");
    assert_eq!(tel.schema, "aisimulate.fleet.telemetry.v1");
    assert_eq!(tel.clock, "absolute_virtual_ms");
    assert!(!tel.lifecycle.is_empty(), "lifecycle stream captured");
    let pool_cap = tel
        .pool_telemetry
        .get("pool-fast")
        .expect("pool-fast telemetry present");
    assert_eq!(pool_cap.schema, "aisimulate.replay.telemetry.v1");
    assert!(!pool_cap.samples.is_empty());
    assert_eq!(pool_cap.requests.len(), 2);

    // Serialize and verify AISim null-when-unobserved invariant on quiet samples.
    let serialized = serde_json::to_value(pool_cap).unwrap();
    let samples = serialized["samples"].as_array().unwrap();
    for s in samples {
        assert!(s.get("completion_feedback").is_none());
        if s["traffic"]["completed_requests"].as_u64() == Some(0) {
            assert!(s["traffic"]["avg_isl"].is_null());
            assert!(s["traffic"]["avg_osl"].is_null());
        }
    }
}

#[test]
fn pluggable_policy_and_graceful_plan_change() {
    let cfg: FleetSimConfig = serde_json::from_value(json!({
        "duration_ms": 5000.0,
        "regions": ["us-east"],
        "pools": [
            {
                "id": "pool-legacy",
                "region": "us-east",
                "model": "llama",
                "engine": { "hardware": "h200_sxm", "replicas": 1 }
            }
        ],
        "routing_policy": {
            "realtime": { "target": "pool-legacy", "spillover": [] },
            "batch": { "target": "pool-legacy", "spillover": [] }
        },
        "requests": [
            {
                "request_id": "r1",
                "arrival_ms": 0.0,
                "model": "llama",
                "client_region": "us-east",
                "sla_tier": "realtime",
                "input_tokens": 128,
                "output_tokens": 16
            },
            {
                "request_id": "r2",
                "arrival_ms": 200.0,
                "model": "llama",
                "client_region": "us-east",
                "sla_tier": "batch",
                "input_tokens": 128,
                "output_tokens": 16
            },
            {
                "request_id": "r3",
                "arrival_ms": 2500.0,
                "model": "llama",
                "client_region": "us-east",
                "sla_tier": "realtime",
                "input_tokens": 128,
                "output_tokens": 16
            },
            {
                "request_id": "r4",
                "arrival_ms": 2800.0,
                "model": "llama",
                "client_region": "us-east",
                "sla_tier": "batch",
                "input_tokens": 128,
                "output_tokens": 16
            }
        ],
        "events": [
            {
                "at_ms": 1500.0,
                "type": "plan_change",
                "actor": "test-agent",
                "plan_id": "plan-split-v1",
                "summary": "Split realtime onto GB300 and batch onto H200",
                "reason": "Isolate realtime TTFT from batch traffic",
                "reasoning": "Observed realtime contention; split pools.",
                "graceful": true,
                "pools": [
                    {
                        "id": "pool-rt",
                        "region": "us-east",
                        "model": "llama",
                        "engine": { "hardware": "gb300_sxm", "replicas": 1 }
                    },
                    {
                        "id": "pool-batch",
                        "region": "us-east",
                        "model": "llama",
                        "engine": { "hardware": "h200_sxm", "replicas": 1 }
                    }
                ],
                "routing_policy": {
                    "realtime": { "target": "pool-rt", "spillover": ["pool-batch"] },
                    "batch": { "target": "pool-batch", "spillover": [] }
                }
            }
        ],
        "capture": {
            "enabled": true,
            "sample_interval_ms": 500.0
        }
    }))
    .unwrap();

    let regions = collect_regions(&cfg);
    let router = BuiltinFleetRouter::new("least_in_flight", &regions);
    let policy = TierRoutingPolicy::default();
    let out = run_simulation_with_adapters(cfg, router, policy).unwrap();

    assert_eq!(out.records.len(), 4);
    assert!(
        out.records
            .iter()
            .all(|r| r.ok && r.status_code == Some(200))
    );

    let by_id: BTreeMap<_, _> = out
        .records
        .iter()
        .map(|r| (r.request_id.as_deref().unwrap(), r))
        .collect();
    assert_eq!(by_id["r1"].pool_id.as_deref(), Some("pool-legacy"));
    assert_eq!(by_id["r2"].pool_id.as_deref(), Some("pool-legacy"));
    assert_eq!(by_id["r3"].pool_id.as_deref(), Some("pool-rt"));
    assert_eq!(by_id["r4"].pool_id.as_deref(), Some("pool-batch"));

    let tel = out.telemetry.as_ref().unwrap();
    let plan_ev = tel
        .timeline_events
        .iter()
        .find(|e| e.event_type == "plan_change")
        .expect("plan_change event captured");
    assert_eq!(plan_ev.category, "agent");
    assert_eq!(plan_ev.actor.as_deref(), Some("test-agent"));
    assert_eq!(plan_ev.plan_id.as_deref(), Some("plan-split-v1"));
    assert_eq!(
        plan_ev.reasoning.as_deref(),
        Some("Observed realtime contention; split pools.")
    );
    assert_eq!(plan_ev.details["retired_pools"], json!(["pool-legacy"]));
}

fn timed_pool(id: &str, region: &str) -> Value {
    json!({
        "id": id,
        "region": region,
        "model": "llama",
        "engine": { "timing_model": { "type": "fixed", "prefill_ms": 2.0, "decode_ms": 2.0 } }
    })
}

fn request(id: &str, region: &str, arrival_ms: f64, output_tokens: usize) -> Value {
    json!({
        "request_id": id,
        "client_region": region,
        "arrival_ms": arrival_ms,
        "input_tokens": 32,
        "output_tokens": output_tokens,
        "model": "llama",
        "sla_tier": "realtime"
    })
}

#[test]
fn pool_controls_run_at_their_authored_timestamps() {
    let run = |sync_interval_ms| {
        let cfg = serde_json::from_value(json!({
            "duration_ms": 20.0,
            "sync_interval_ms": sync_interval_ms,
            "pools": [timed_pool("pool", "local")],
            "requests": [request("before-outage", "local", 0.0, 1)],
            "capture": { "enabled": true },
            "events": [
                { "at_ms": 1.0, "type": "pool_scale", "pool_id": "pool", "replicas": 2 },
                { "at_ms": 4.0, "type": "pool_scale", "pool_id": "pool", "replicas": 1 },
                { "at_ms": 8.0, "type": "pool_outage", "pool_id": "pool" }
            ]
        }))
        .unwrap();
        let out = run_simulation(cfg).unwrap();
        assert_eq!(out.records.len(), 1);
        let rec = &out.records[0];
        assert_eq!(rec.status_code, Some(200));
        let transitions = out.telemetry.unwrap().worker_transitions;
        assert!(transitions.iter().any(|row| row.operation.at_ms == 1.0));
        assert!(transitions.iter().any(|row| row.operation.at_ms == 4.0));
        rec.completed_at_ms.unwrap()
    };
    assert_eq!(run(0.2), run(10.0));
}

#[test]
fn later_local_request_overtakes_wan_request_pending_at_pool() {
    let cfg = serde_json::from_value(json!({
        "duration_ms": 50.0,
        "sync_interval_ms": 0.2,
        "default_rtt_ms": 60.0,
        "pools": [timed_pool("pool", "local")],
        "requests": [
            request("wan", "remote", 0.0, 1),
            request("local", "local", 1.0, 1)
        ],
        "capture": { "enabled": true }
    }))
    .unwrap();
    let out = run_simulation(cfg).unwrap();
    let tel = out.telemetry.unwrap();
    let captured = &tel.pool_telemetry["pool"].requests;
    assert_eq!(captured[0].request.request_id.as_deref(), Some("local"));
    assert_eq!(captured[0].request.arrival_time_ms, 1.5);
    assert!(captured[0].request.first_token_ms.unwrap() < 10.0);
    assert!(captured[1].request.arrival_time_ms > 30.0);
}

#[test]
fn spillover_and_same_id_replacement_keep_the_old_generation_draining() {
    let mut primary = timed_pool("primary", "local");
    primary["max_concurrency"] = json!(1);
    let cfg: FleetSimConfig = serde_json::from_value(json!({
        "duration_ms": 30.0,
        "pools": [primary, timed_pool("spill", "local")],
        "requests": [
            request("primary", "local", 0.0, 15),
            request("old", "local", 1.0, 15),
            request("replacement", "local", 5.0, 15)
        ],
        "routing_policy": { "realtime": { "target": "primary", "spillover": ["spill"] } },
        "events": [
            { "at_ms": 4.0, "type": "pool_add", "graceful": true, "pool": timed_pool("spill", "local") },
            { "at_ms": 8.0, "type": "pool_outage", "pool_id": "spill" }
        ],
        "capture": { "enabled": true, "include_request_lifecycle": true }
    }))
    .unwrap();
    let router = BuiltinFleetRouter::new("least_in_flight", &collect_regions(&cfg));
    let out = run_simulation_with_adapters(cfg, router, TierRoutingPolicy::default()).unwrap();
    assert_eq!(out.records.len(), 3);
    assert_eq!(out.records[0].pool_id.as_deref(), Some("primary"));
    assert_eq!(out.records[1].pool_id.as_deref(), Some("spill"));
    assert_eq!(out.records[1].spilled_over, Some(true));
    assert_eq!(out.records[1].status_code, Some(200));
    assert_eq!(out.records[2].pool_id.as_deref(), Some("spill"));
    assert_eq!(out.records[2].status_code, Some(503));
    assert_eq!(
        out.pool_generations
            .iter()
            .filter(|row| row.pool_id == "spill")
            .map(|row| row.generation)
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
    let serialized = serde_json::to_string(&out).unwrap();
    assert!(!serialized.contains("virtual_pool"));
}

#[test]
fn drain_cutoff_accounts_for_running_and_returning_requests() {
    let cfg = serde_json::from_value(json!({
        "duration_ms": 12.0,
        "drain_limit_ms": 0.0,
        "pools": [timed_pool("pool", "local")],
        "links": [
            { "from_region": "remote", "to_region": "local", "rtt_ms": 0.0 },
            { "from_region": "local", "to_region": "remote", "rtt_ms": 100.0 }
        ],
        "requests": [
            request("returning", "remote", 0.0, 1),
            request("running", "local", 5.0, 20)
        ],
        "capture": {
            "enabled": true,
            "sample_interval_ms": 10.0,
            "include_request_lifecycle": true
        }
    }))
    .unwrap();
    let out = run_simulation(cfg).unwrap();
    assert_eq!(out.records.len(), 2);
    for rec in &out.records {
        assert!(!rec.ok);
        assert_eq!(rec.completed_at_ms, None);
        assert_eq!(rec.status_code, None);
        assert_eq!(rec.error.as_deref(), Some("fleet drain cutoff reached"));
    }
    let tel = out.telemetry.unwrap();
    let capture = &tel.pool_telemetry["pool"];
    assert_eq!(capture.completion_status, "time_limited");
    assert_eq!(capture.phase_boundaries[0].end_ms, 12.0);
    assert!(
        capture
            .samples
            .iter()
            .all(|sample| sample.sample.sampled_at_ms <= 12.0)
    );
    assert_eq!(capture.requests.len(), 1);
    assert_eq!(
        capture.requests[0].request.request_id.as_deref(),
        Some("returning")
    );
    assert_eq!(
        tel.lifecycle
            .iter()
            .filter(|event| event.event == "incomplete" && event.at_ms == 12.0)
            .count(),
        2
    );
}

#[test]
fn zero_relay_interval_is_rejected_for_initial_and_added_pools() {
    let mut pool = timed_pool("pool", "local");
    pool["relay_report_window_ms"] = json!(0);
    for scenario in [
        json!({ "duration_ms": 20.0, "pools": [pool] }),
        json!({ "duration_ms": 20.0, "pools": [], "events": [
            { "at_ms": 2.0, "type": "pool_add", "pool": pool }
        ] }),
    ] {
        let error = run_simulation(serde_json::from_value(scenario).unwrap()).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("relay_report_window_ms must be positive")
        );
    }
}

#[test]
fn local_router_is_selected_per_pool_and_preserved_on_restart() {
    use std::sync::{Arc, Mutex};

    use aisim_core::fleet::{
        FleetPoolRunner, FleetReplayer, LocalRouter, NoOpRoutingPolicy, PoolReplayRequest,
    };
    use aisim_core::replay::{ReplayEngineFactory, ReplayReport, Replayer};

    #[derive(Default)]
    struct RecordingRunner(Mutex<Vec<(String, u64, LocalRouter)>>);

    impl FleetPoolRunner for RecordingRunner {
        fn run_pool(&self, req: PoolReplayRequest) -> anyhow::Result<ReplayReport> {
            self.0
                .lock()
                .unwrap()
                .push((req.pool_id, req.generation, req.local_router));
            Ok(Replayer::new(req.spec, ReplayEngineFactory::default())?
                .with_capture_options(req.capture_opts)
                .with_telemetry_observer(req.telemetry_interval_ms, req.telemetry_observer)?
                .run_with_source(req.source)?)
        }
    }

    let mut kv = timed_pool("kv", "local");
    kv["local_router"] = json!("kv_router");
    let cfg: FleetSimConfig = serde_json::from_value(json!({
        "duration_ms": 20.0,
        "pools": [timed_pool("rr", "local"), kv],
        "events": [{ "at_ms": 4.0, "type": "pool_restart", "pool_id": "kv" }]
    }))
    .unwrap();
    let error = run_simulation(cfg.clone()).unwrap_err();
    assert!(format!("{error:#}").contains("kv_router requires a FleetPoolRunner adapter"));
    let runner = Arc::new(RecordingRunner::default());
    let router = BuiltinFleetRouter::new("least_in_flight", &collect_regions(&cfg));
    FleetReplayer::new_with_pool_runner(cfg, router, NoOpRoutingPolicy, Some(runner.clone()))
        .unwrap()
        .run()
        .unwrap();
    assert_eq!(
        *runner.0.lock().unwrap(),
        vec![
            ("kv".into(), 1, LocalRouter::KvRouter),
            ("kv".into(), 2, LocalRouter::KvRouter),
        ]
    );
}

#[test]
fn disaggregated_pool_uses_native_bandwidth_validation_and_fixed_delay_fallback() {
    let run = |bandwidth, bytes| {
        let mut pool = timed_pool("pool", "local");
        pool["engine"]["mode"] = json!("disaggregated");
        pool["engine"]["handoff_latency_ms"] = json!(10.0);
        pool["engine"]["kv_transfer_bandwidth"] = json!(bandwidth);
        pool["engine"]["kv_transfer_bytes_per_token"] = json!(bytes);
        run_simulation(
            serde_json::from_value(json!({
                "duration_ms": 40.0,
                "pools": [pool],
                "requests": [request("pd", "local", 0.0, 1)]
            }))
            .unwrap(),
        )
    };
    let unset = run(None, None).unwrap().records[0].ttft_ms.unwrap();
    let zero = run(Some(0.0), None).unwrap().records[0].ttft_ms.unwrap();
    let limited = run(Some(50.0), Some(1_000_000)).unwrap().records[0]
        .ttft_ms
        .unwrap();
    assert_eq!(unset, zero);
    // Replay prices 32 MB of KV at 50 GB/s as 0.64 ms instead of the 10 ms fallback.
    assert!(
        (unset - limited - 9.36).abs() < 1e-8,
        "{unset} vs {limited}"
    );
    let invalid = run(Some(50.0), None).unwrap_err();
    assert!(
        format!("{invalid:#}")
            .contains("kv_transfer_bandwidth requires kv_transfer_bytes_per_token")
    );
}

fn wan_pool(id: &str, model: &str) -> Value {
    let mut pool = timed_pool(id, "dc-a");
    pool["model"] = json!(model);
    pool["decode_region"] = json!("dc-b");
    pool["engine"]["mode"] = json!("disaggregated");
    pool["engine"]["kv_transfer_bytes_per_token"] = json!(1_000_000);
    pool
}

#[test]
fn cross_dc_pools_share_the_wan_and_respond_from_decode() {
    let mut second_request = request("second", "dc-a", 0.0, 1);
    second_request["model"] = json!("other");
    let cfg = serde_json::from_value(json!({
        "duration_ms": 120.0,
        "pools": [wan_pool("pd-1", "llama"), wan_pool("pd-2", "other")],
        "requests": [request("first", "dc-a", 0.0, 1), second_request],
        "links": [
            { "from_region": "dc-a", "to_region": "dc-b", "rtt_ms": 20.0, "bandwidth_gbps": 8.0 },
            { "from_region": "dc-b", "to_region": "dc-a", "rtt_ms": 4.0, "bandwidth_gbps": 800.0 }
        ],
        "capture": { "enabled": true }
    }))
    .unwrap();
    let out = run_simulation(cfg).unwrap();
    assert_eq!(out.records.len(), 2);
    let telemetry = out.telemetry.unwrap();
    let first = &telemetry.pool_telemetry["pd-1"].requests[0].request;
    let second = &telemetry.pool_telemetry["pd-2"].requests[0].request;
    let duration = |row: &aisim_core::replay::PerRequestRecord| {
        row.destination_activated_ms.unwrap() - row.source_held_ms.unwrap()
    };
    // Two 32 MB sends queue on the same 8 Gb/s link. The second waits
    // for the first to serialize. One-way propagation is 10 ms.
    assert!((duration(first) - 42.0).abs() < 1e-8);
    assert!((duration(second) - 74.0).abs() < 1e-8);
    for row in &out.records {
        assert!(row.ok);
        assert_eq!(row.egress_bytes, 32_000_260);
        assert!((row.ttft_ms.unwrap() - row.first_token_at_ms.unwrap() - 2.0).abs() < 1e-8);
    }
}

#[test]
fn dropped_cross_dc_kv_transfer_fails_the_handoff() {
    let cfg = serde_json::from_value(json!({
        "duration_ms": 40.0,
        "pools": [wan_pool("pd", "llama")],
        "requests": [request("dropped", "dc-a", 0.0, 1)],
        "links": [
            { "from_region": "dc-a", "to_region": "dc-b", "rtt_ms": 20.0, "loss_rate": 1.0 },
            { "from_region": "dc-b", "to_region": "dc-a", "rtt_ms": 4.0 }
        ],
        "capture": { "enabled": true }
    }))
    .unwrap();
    let out = run_simulation(cfg).unwrap();
    assert_eq!(out.records[0].status_code, Some(503));
    assert_eq!(out.records[0].first_token_at_ms, None);
    let capture = out.telemetry.unwrap();
    let record = &capture.pool_telemetry["pd"].requests[0].request;
    assert_eq!(
        record.terminal_status,
        aisim_core::replay::ReplayTerminalStatus::Failed
    );
    assert_eq!(record.destination_activated_ms, None);
    assert_eq!(
        record.terminal_time_ms,
        record.source_held_ms.unwrap() + 10.0
    );
}
