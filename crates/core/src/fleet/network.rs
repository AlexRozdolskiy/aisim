// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inter-region network: RTT, jitter, shared link bandwidth, per-connection
//! caps, loss, and egress cost.

use std::collections::HashMap;

use crate::fleet::config::LinkConfig;

/// Same-region one-way delay.
pub(crate) const LOCAL_ONE_WAY_MS: f64 = 0.5;

/// Deterministic xorshift64* PRNG, so runs are reproducible.
pub(crate) struct Rng {
    state: u64,
}

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub(crate) fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }
}

/// A `link_degrade` override that is active until its event ends.
struct LinkOverride {
    event_id: usize,
    rtt_ms: Option<f64>,
    bandwidth_gbps: Option<f64>,
    loss_rate: Option<f64>,
}

/// One direction of a link, with its shared serialization queue.
struct LinkState {
    base_rtt_ms: f64,
    jitter_ms: f64,
    base_bandwidth_gbps: f64,
    per_conn_mbps: Option<f64>,
    base_loss_rate: f64,
    egress_cost_per_gb: f64,
    /// Active overrides in the order they started; the latest one that sets
    /// a field wins.
    overrides: Vec<LinkOverride>,
    busy_until_ms: f64,
}

impl LinkState {
    fn new(cfg: &LinkConfig) -> Self {
        Self {
            base_rtt_ms: cfg.rtt_ms,
            jitter_ms: cfg.jitter_ms,
            base_bandwidth_gbps: cfg.bandwidth_gbps,
            per_conn_mbps: cfg.per_conn_mbps,
            base_loss_rate: cfg.loss_rate,
            egress_cost_per_gb: cfg.egress_cost_per_gb,
            overrides: Vec::new(),
            busy_until_ms: 0.0,
        }
    }

    fn latest_override(&self, field: impl Fn(&LinkOverride) -> Option<f64>) -> Option<f64> {
        self.overrides.iter().rev().find_map(field)
    }

    fn effective_rtt_ms(&self) -> f64 {
        self.latest_override(|o| o.rtt_ms)
            .unwrap_or(self.base_rtt_ms)
    }

    fn shared_bandwidth_bps(&self) -> f64 {
        self.latest_override(|o| o.bandwidth_gbps)
            .unwrap_or(self.base_bandwidth_gbps)
            .max(0.001)
            * 1e9
    }

    /// One connection's transfer rate: the link rate, capped per connection.
    fn connection_bandwidth_bps(&self) -> f64 {
        let shared = self.shared_bandwidth_bps();
        match self.per_conn_mbps {
            Some(cap_mbps) => shared.min(cap_mbps.max(0.1) * 1e6),
            None => shared,
        }
    }

    fn effective_loss(&self) -> f64 {
        self.latest_override(|o| o.loss_rate)
            .unwrap_or(self.base_loss_rate)
    }

    fn transmit(&mut self, now_ms: f64, bytes: u64, lossy: bool, rng: &mut Rng) -> Transmission {
        if lossy && self.effective_loss() > 0.0 && rng.next_f64() < self.effective_loss() {
            return Transmission {
                delay_ms: self.effective_rtt_ms() * 0.5,
                dropped: true,
                cost_usd: 0.0,
            };
        }
        let jitter = if self.jitter_ms > 0.0 {
            (rng.next_f64() * 2.0 - 1.0) * self.jitter_ms
        } else {
            0.0
        };
        let prop_ms = (self.effective_rtt_ms() * 0.5 + jitter).max(0.05);
        let bits = (bytes as f64) * 8.0;
        // The link serializes every transfer at its shared rate; a capped
        // connection cannot finish sooner than its own rate allows, but its
        // cap does not slow other connections sharing the link.
        let link_ser_ms = bits / self.shared_bandwidth_bps() * 1000.0;
        let conn_ser_ms = bits / self.connection_bandwidth_bps() * 1000.0;
        let queue_start = self.busy_until_ms.max(now_ms);
        let queue_wait_ms = queue_start - now_ms;
        self.busy_until_ms = queue_start + link_ser_ms;
        Transmission {
            delay_ms: prop_ms + (queue_wait_ms + link_ser_ms).max(conn_ser_ms),
            dropped: false,
            cost_usd: (bytes as f64 / GIB) * self.egress_cost_per_gb,
        }
    }
}

pub(crate) const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Transmission {
    pub(crate) delay_ms: f64,
    pub(crate) dropped: bool,
    pub(crate) cost_usd: f64,
}

/// Directional links between every pair of regions. Unlisted reverse
/// directions mirror the listed one; unlisted pairs use the defaults.
pub(crate) struct Network {
    links: HashMap<(String, String), LinkState>,
    default_rtt_ms: f64,
}

impl Network {
    pub(crate) fn new(
        links: &[LinkConfig],
        regions: &[String],
        default_rtt_ms: f64,
        default_bandwidth_gbps: f64,
    ) -> Self {
        let mut states = HashMap::new();
        for l in links {
            states.insert(
                (l.from_region.clone(), l.to_region.clone()),
                LinkState::new(l),
            );
        }
        for l in links {
            states
                .entry((l.to_region.clone(), l.from_region.clone()))
                .or_insert_with(|| LinkState::new(l));
        }
        for r1 in regions {
            for r2 in regions {
                if r1 != r2 {
                    states.entry((r1.clone(), r2.clone())).or_insert_with(|| {
                        LinkState::new(&LinkConfig {
                            from_region: r1.clone(),
                            to_region: r2.clone(),
                            rtt_ms: default_rtt_ms,
                            jitter_ms: 0.0,
                            bandwidth_gbps: default_bandwidth_gbps,
                            per_conn_mbps: None,
                            loss_rate: 0.0,
                            egress_cost_per_gb: 0.0,
                        })
                    });
                }
            }
        }
        Self {
            links: states,
            default_rtt_ms,
        }
    }

    pub(crate) fn rtt_ms(&self, from: &str, to: &str) -> f64 {
        self.links
            .get(&(from.to_string(), to.to_string()))
            .map(LinkState::effective_rtt_ms)
            .unwrap_or(self.default_rtt_ms)
    }

    /// One-way propagation delay, without queueing, for control messages.
    pub(crate) fn one_way_ms(&self, from: &str, to: &str) -> f64 {
        if from == to {
            LOCAL_ONE_WAY_MS
        } else {
            self.rtt_ms(from, to) * 0.5
        }
    }

    /// Send `bytes` of request or response payload from `from` to `to`.
    pub(crate) fn transmit(
        &mut self,
        from: &str,
        to: &str,
        now_ms: f64,
        bytes: u64,
        rng: &mut Rng,
    ) -> Transmission {
        self.send(from, to, now_ms, bytes, true, rng)
    }

    /// Send the leading part of a stream whose loss the final part decides.
    pub(crate) fn transmit_stream_head(
        &mut self,
        from: &str,
        to: &str,
        now_ms: f64,
        bytes: u64,
        rng: &mut Rng,
    ) -> Transmission {
        self.send(from, to, now_ms, bytes, false, rng)
    }

    fn send(
        &mut self,
        from: &str,
        to: &str,
        now_ms: f64,
        bytes: u64,
        lossy: bool,
        rng: &mut Rng,
    ) -> Transmission {
        if from == to {
            return Transmission {
                delay_ms: LOCAL_ONE_WAY_MS,
                dropped: false,
                cost_usd: 0.0,
            };
        }
        match self.links.get_mut(&(from.to_string(), to.to_string())) {
            Some(link) => link.transmit(now_ms, bytes, lossy, rng),
            None => Transmission {
                delay_ms: self.default_rtt_ms * 0.5,
                dropped: false,
                cost_usd: 0.0,
            },
        }
    }

    /// Override both directions of a link until [`Self::restore`] ends
    /// `event_id`. A field left `None` falls through to an earlier active
    /// override, then to the link's configured value.
    pub(crate) fn degrade(
        &mut self,
        a: &str,
        b: &str,
        event_id: usize,
        rtt_ms: Option<f64>,
        bandwidth_gbps: Option<f64>,
        loss_rate: Option<f64>,
    ) {
        for pair in [
            (a.to_string(), b.to_string()),
            (b.to_string(), a.to_string()),
        ] {
            if let Some(link) = self.links.get_mut(&pair) {
                link.overrides.push(LinkOverride {
                    event_id,
                    rtt_ms,
                    bandwidth_gbps,
                    loss_rate,
                });
            }
        }
    }

    /// End the override that `event_id` started, keeping any others.
    pub(crate) fn restore(&mut self, a: &str, b: &str, event_id: usize) {
        for pair in [
            (a.to_string(), b.to_string()),
            (b.to_string(), a.to_string()),
        ] {
            if let Some(link) = self.links.get_mut(&pair) {
                link.overrides.retain(|o| o.event_id != event_id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn link(bandwidth_gbps: f64, per_conn_mbps: Option<f64>) -> Network {
        Network::new(
            &[LinkConfig {
                from_region: "a".into(),
                to_region: "b".into(),
                rtt_ms: 10.0,
                jitter_ms: 0.0,
                bandwidth_gbps,
                per_conn_mbps,
                loss_rate: 0.0,
                egress_cost_per_gb: 0.0,
            }],
            &["a".into(), "b".into()],
            50.0,
            10.0,
        )
    }

    #[test]
    fn a_per_connection_cap_does_not_throttle_concurrent_transfers() {
        // 1 Gb/s link, 100 Mb/s per connection: each 1 MB transfer takes
        // 80 ms on its connection but holds the shared link for only 8 ms.
        let mut net = link(1.0, Some(100.0));
        let mut rng = Rng::new(0);
        let delays: Vec<f64> = (0..4)
            .map(|_| net.transmit("a", "b", 0.0, 1_000_000, &mut rng).delay_ms)
            .collect();
        for (i, delay) in delays.iter().enumerate() {
            let link_ms = 8.0 * (i + 1) as f64;
            assert!(
                (delay - (5.0 + link_ms.max(80.0))).abs() < 1e-9,
                "{delays:?}"
            );
        }
    }

    #[test]
    fn ending_one_link_override_keeps_an_overlapping_one() {
        let mut net = link(10.0, None);
        net.degrade("a", "b", 1, Some(100.0), None, None);
        net.degrade("a", "b", 2, Some(200.0), None, None);
        assert_eq!(net.rtt_ms("a", "b"), 200.0);
        net.restore("a", "b", 2);
        assert_eq!(net.rtt_ms("b", "a"), 100.0);
        net.degrade("a", "b", 3, None, Some(1.0), None);
        // An override that leaves the RTT unset keeps the earlier one's.
        assert_eq!(net.rtt_ms("a", "b"), 100.0);
        net.restore("a", "b", 1);
        assert_eq!(net.rtt_ms("a", "b"), 10.0);
    }
}
