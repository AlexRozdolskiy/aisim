// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pluggable global-router and arrival-time routing-policy adapter boundaries
//! for [`crate::fleet`].
//!
//! Mirrors [`crate::replay::ReplayComposition`]: `aisim-core` owns the
//! deterministic multi-pool virtual-clock runtime, inter-region network,
//! real-trace playback, and AISim telemetry capture, while external control
//! planes (such as Dynamo's Global Router and `RoutingPolicy`) plug in through
//! [`FleetRouter`] and [`FleetRoutingPolicy`].

use std::any::Any;
use std::collections::{BTreeMap, HashMap};

use anyhow::{Result, bail};
use serde_json::Value;

use crate::fleet::output::RegionStats;

/// Static metadata describing a pool registered with a [`FleetRouter`].
#[derive(Debug, Clone)]
pub struct FleetPoolDescriptor {
    pub pool_id: String,
    pub region: String,
    pub model: String,
}

/// Periodic Relay load + KV-occupancy report delivered to a [`FleetRouter`].
#[derive(Debug, Clone, Copy)]
pub struct FleetPoolLoad {
    pub runtime_id: u64,
    pub incarnation: u64,
    pub in_flight: u64,
    pub generating: u64,
    pub max_concurrency: u64,
    pub window_ms: u64,
    pub kv_active_blocks: u64,
    pub kv_total_blocks: u64,
}

/// One currently selectable physical pool passed to [`FleetRouter::select_pool`].
#[derive(Debug, Clone, Copy)]
pub struct FleetPoolCandidate<'a> {
    pub pool_id: &'a str,
    pub region: &'a str,
    pub model: &'a str,
    pub in_flight: u64,
    pub max_concurrency: u64,
}

/// Request attributes visible to a [`FleetRouter`] at routing time.
#[derive(Debug, Clone, Copy)]
pub struct FleetRoutingRequest<'a> {
    pub client_region: &'a str,
    pub model: &'a str,
    pub session_id: Option<&'a str>,
    pub credential_id: Option<&'a str>,
    pub tenant_id: &'a str,
    pub input_tokens: usize,
}

/// Routing outcome returned by [`FleetRouter::select_pool`].
pub struct FleetRoutingDecision {
    pub pool_id: String,
    /// Additional control-plane overhead before the request leaves the router
    /// (e.g. affinity store lookup latency).
    pub affinity_overhead_ms: f64,
    /// Opaque RAII guard dropped when the request completes at the client,
    /// allowing external routers (such as Dynamo's `VirtualRouterGroup`) to
    /// release in-flight occupancy counters automatically.
    pub in_flight_guard: Option<Box<dyn Any + Send>>,
}

/// Pluggable global-router control plane driven on the fleet's virtual clock.
///
/// `aisim-core` ships [`BuiltinFleetRouter`] (`round_robin` and
/// `least_in_flight`). External systems such as `dynamo-global-fleet-sim`
/// implement this trait to drive their production global router control plane
/// directly inside [`crate::fleet::FleetReplayer`].
pub trait FleetRouter {
    /// Register a physical pool so the router can map its string `pool_id` to
    /// any internal identity.
    fn register_pool(&mut self, pool: &FleetPoolDescriptor) -> Result<()>;

    /// Ensure the router has ingress state for `region` (called for any region
    /// discovered when loading an external trace file).
    fn ensure_region(&mut self, _region: &str) {}

    /// Update inter-region RTT estimates observed by routers in `src_region`.
    fn set_region_rtts(&mut self, src_region: &str, rtts_ms: &BTreeMap<String, f64>);

    /// Deliver a delayed Relay load + KV report for `pool_id` to `target_region`.
    fn on_load_report(
        &mut self,
        target_region: &str,
        pool_id: &str,
        load: FleetPoolLoad,
        now_ms: f64,
    );

    /// Notify the router that `pool_id`'s active generation has been retired.
    fn on_pool_retired(&mut self, pool_id: &str);

    /// Inject or clear an affinity-store outage (no-op for stateless routers).
    fn on_affinity_store_outage(&mut self, region: Option<&str>, down: bool);

    /// Choose one pool from `candidates` for `request` at virtual time `now_ms`.
    fn select_pool(
        &mut self,
        now_ms: f64,
        request: &FleetRoutingRequest<'_>,
        candidates: &[FleetPoolCandidate<'_>],
    ) -> Option<FleetRoutingDecision>;

    /// Collect per-region router diagnostics at the end of the simulation.
    fn stats_by_region(&self) -> BTreeMap<String, RegionStats>;
}

/// Arrival-time observables exposed to [`FleetRoutingPolicy::evaluate`].
///
/// Intentionally omits post-generation fields (`output_tokens`, realized
/// latency) so arrival-time purity is enforced by construction.
#[derive(Debug, Clone, Copy)]
pub struct FleetArrivalContext<'a> {
    pub model: &'a str,
    pub org_id: Option<&'a str>,
    pub app_id: Option<&'a str>,
    pub region: Option<&'a str>,
    pub sla_tier: Option<&'a str>,
    pub input_tokens: u64,
    pub max_tokens: Option<u64>,
    pub stream: bool,
    pub has_session: bool,
    pub prefix_reuse: Option<f64>,
    pub request_params: &'a BTreeMap<String, Value>,
}

/// Pool selection returned by [`FleetRoutingPolicy::evaluate`].
#[derive(Debug, Clone)]
pub struct FleetPolicyMatch {
    pub matched_rule_id: Option<String>,
    pub target_pool_id: String,
    pub spillover_pool_ids: Vec<String>,
}

/// Pluggable arrival-time routing policy evaluated ahead of [`FleetRouter`].
///
/// Maps each arriving request to a primary pool ID and ordered
/// spillover pool IDs. External systems (e.g. `dynamo-global-common`'s
/// `RoutingPolicy`) plug in here without coupling `aisim-core` to their AST.
pub trait FleetRoutingPolicy {
    /// Install or replace the active policy from a JSON document (at startup or
    /// on `routing_update` / `plan_change` timeline events).
    fn update_policy(&mut self, policy: &Value) -> Result<()>;

    /// Whether a policy is currently installed.
    fn has_policy(&self) -> bool;

    /// Serialized snapshot of the active policy for timeline event records.
    fn active_policy_json(&self) -> Option<Value>;

    /// Evaluate the active policy against arrival-time observables.
    fn evaluate(&self, ctx: &FleetArrivalContext<'_>) -> Option<FleetPolicyMatch>;
}

/// Default no-op policy: all healthy physical pools matching the requested
/// model are passed directly to [`FleetRouter::select_pool`]. It cannot
/// apply policy documents, so it rejects them.
#[derive(Debug, Default)]
pub struct NoOpRoutingPolicy;

impl FleetRoutingPolicy for NoOpRoutingPolicy {
    fn update_policy(&mut self, _policy: &Value) -> Result<()> {
        bail!(
            "routing policy documents require a FleetRoutingPolicy adapter; \
             the built-in NoOpRoutingPolicy cannot apply them"
        )
    }

    fn has_policy(&self) -> bool {
        false
    }

    fn active_policy_json(&self) -> Option<Value> {
        None
    }

    fn evaluate(&self, _ctx: &FleetArrivalContext<'_>) -> Option<FleetPolicyMatch> {
        None
    }
}

/// Engine-neutral built-in [`FleetRouter`] supporting `"round_robin"` and
/// `"least_in_flight"` (with locality preference when RTTs are known).
#[derive(Debug)]
pub struct BuiltinFleetRouter {
    policy: BuiltinPolicy,
    rr_cursor: HashMap<String, usize>,
    region_rtts: HashMap<String, BTreeMap<String, f64>>,
    region_requests: BTreeMap<String, u64>,
}

#[derive(Debug, Clone, Copy)]
enum BuiltinPolicy {
    RoundRobin,
    LeastInFlight,
}

impl BuiltinFleetRouter {
    /// Fails on a policy name other than `"round_robin"` or `"least_in_flight"`.
    pub fn new(policy: &str, regions: &[String]) -> Result<Self> {
        let policy = match policy {
            "round_robin" => BuiltinPolicy::RoundRobin,
            "least_in_flight" => BuiltinPolicy::LeastInFlight,
            other => bail!(
                "unknown routing.policy {other:?} for the built-in router; \
                 expected \"round_robin\" or \"least_in_flight\""
            ),
        };
        let region_requests = regions.iter().map(|r| (r.clone(), 0u64)).collect();
        Ok(Self {
            policy,
            rr_cursor: HashMap::new(),
            region_rtts: HashMap::new(),
            region_requests,
        })
    }

    fn rtt_ms(&self, from: &str, to: &str) -> f64 {
        if from == to {
            return 0.0;
        }
        self.region_rtts
            .get(from)
            .and_then(|m| m.get(to))
            .copied()
            .unwrap_or(60.0)
    }
}

impl FleetRouter for BuiltinFleetRouter {
    fn register_pool(&mut self, _pool: &FleetPoolDescriptor) -> Result<()> {
        Ok(())
    }

    fn set_region_rtts(&mut self, src_region: &str, rtts_ms: &BTreeMap<String, f64>) {
        self.region_rtts
            .insert(src_region.to_owned(), rtts_ms.clone());
    }

    fn on_load_report(
        &mut self,
        _target_region: &str,
        _pool_id: &str,
        _load: FleetPoolLoad,
        _now_ms: f64,
    ) {
    }

    fn on_pool_retired(&mut self, _pool_id: &str) {}

    fn on_affinity_store_outage(&mut self, _region: Option<&str>, _down: bool) {}

    fn select_pool(
        &mut self,
        _now_ms: f64,
        request: &FleetRoutingRequest<'_>,
        candidates: &[FleetPoolCandidate<'_>],
    ) -> Option<FleetRoutingDecision> {
        if candidates.is_empty() {
            return None;
        }
        *self
            .region_requests
            .entry(request.client_region.to_owned())
            .or_insert(0) += 1;

        let chosen = match self.policy {
            BuiltinPolicy::RoundRobin => {
                let cursor = self
                    .rr_cursor
                    .entry(request.client_region.to_owned())
                    .or_insert(0);
                let idx = *cursor % candidates.len();
                *cursor = cursor.wrapping_add(1);
                candidates[idx]
            }
            BuiltinPolicy::LeastInFlight => *candidates
                .iter()
                .min_by(|a, b| {
                    let load_a = a.in_flight as f64 / a.max_concurrency.max(1) as f64;
                    let load_b = b.in_flight as f64 / b.max_concurrency.max(1) as f64;
                    load_a
                        .total_cmp(&load_b)
                        .then_with(|| {
                            self.rtt_ms(request.client_region, a.region)
                                .total_cmp(&self.rtt_ms(request.client_region, b.region))
                        })
                        .then_with(|| a.pool_id.cmp(b.pool_id))
                })
                .expect("candidates non-empty"),
        };

        Some(FleetRoutingDecision {
            pool_id: chosen.pool_id.to_owned(),
            affinity_overhead_ms: 0.0,
            in_flight_guard: None,
        })
    }

    fn stats_by_region(&self) -> BTreeMap<String, RegionStats> {
        self.region_requests
            .iter()
            .map(|(region, &count)| {
                (
                    region.clone(),
                    RegionStats {
                        per_replica_requests: vec![count],
                        ..RegionStats::default()
                    },
                )
            })
            .collect()
    }
}
