// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Response detokenization: the path from a worker to the client.
//!
//! A serving engine returns a pass's outputs through its server processes,
//! which detokenize each request's new tokens, format streamed chunks and write
//! them to the connections. Every worker that emits tokens has `workers` such
//! detokenizer servers, shared by its attention-DP ranks, and each request
//! belongs to one of them. A server takes the outputs of one pass that belong
//! to it as one job, after the jobs it has taken before: the job takes
//! `base_ms + per_output_ms * outputs`, and the client receives every output of
//! the job when it ends.
//!
//! The client records a finished request and acts on it when it receives the
//! end of its response. That is when a closed-loop slot, a session's next turn
//! or a dependent agentic request is released.

use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

use anyhow::{Result, ensure};
use rustc_hash::FxHashMap;
use uuid::Uuid;

use crate::replay::ReplayTerminalStatus;

/// Detokenization cost and server count of every worker that emits tokens.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetokenizationLatency {
    workers: usize,
    base_ms: f64,
    per_output_ms: f64,
}

impl DetokenizationLatency {
    /// Returns `None` when both costs are zero, which keeps outputs at the pass end.
    pub(crate) fn new(workers: usize, base_ms: f64, per_output_ms: f64) -> Option<Self> {
        (base_ms > 0.0 || per_output_ms > 0.0).then_some(Self {
            workers,
            base_ms,
            per_output_ms,
        })
    }

    fn service_ms(self, outputs: usize) -> f64 {
        self.base_ms + self.per_output_ms * outputs as f64
    }

    /// The detokenizer server a request with assignment `key` belongs to.
    fn server(self, key: u64) -> u32 {
        // SplitMix64 finalizer.
        let mut hash = (key ^ (key >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        hash = (hash ^ (hash >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        hash ^= hash >> 31;
        (hash % self.workers as u64) as u32
    }
}

/// When the client receives each output of one pass.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PassReceipt {
    /// Every output of the pass arrives at once.
    Together(f64),
    /// Each request's output arrives when its server finishes the pass's job.
    PerServer {
        /// When each server finishes its job of the pass.
        received_ms: Vec<f64>,
        /// The server of each request of the pass, in pass order.
        servers: Vec<u32>,
    },
}

impl PassReceipt {
    /// The time the client receives the output of the pass's `request`th
    /// request, counted from 0 in pass order.
    pub(crate) fn received_ms(&self, request: usize) -> f64 {
        match self {
            Self::Together(received_ms) => *received_ms,
            Self::PerServer {
                received_ms,
                servers,
            } => received_ms[servers[request] as usize],
        }
    }
}

/// Position of a signal's request among the requests of its pass, where a
/// request's consecutive signals share one position.
#[derive(Default)]
pub(crate) struct PassPosition {
    next: usize,
    request_id: Option<Uuid>,
}

impl PassPosition {
    /// The position of `request_id`, the request of the pass's next signal.
    pub(crate) fn of(&mut self, request_id: Uuid) -> usize {
        if self.request_id != Some(request_id) {
            self.next += usize::from(self.request_id.is_some());
            self.request_id = Some(request_id);
        }
        self.next
    }
}

/// Outputs on their way to the client, and finished requests the client has
/// not received yet.
pub(crate) struct DetokenizationStage {
    detokenization: DetokenizationLatency,
    /// Time each `(worker, server)` finishes the jobs it has taken. Only
    /// servers that have taken a job are tracked.
    server_free_at_ms: FxHashMap<(usize, usize), f64>,
    terminals: BinaryHeap<Reverse<PendingTerminal>>,
    next_entry: u64,
    /// Requests without an authored id that have been assigned a server.
    unnamed_requests: u64,
}

impl DetokenizationStage {
    pub(crate) fn new(detokenization: DetokenizationLatency) -> Self {
        Self {
            detokenization,
            server_free_at_ms: FxHashMap::default(),
            terminals: BinaryHeap::new(),
            next_entry: 0,
            unnamed_requests: 0,
        }
    }

    /// The detokenizer server of a request admitted to language replay now,
    /// or `None` when every request belongs to the one server. A hash of the id
    /// the workload authored for the request (agentic traces) stands in for how
    /// connections spread over the serving engine's server processes; a request
    /// without one is hashed by its ordinal among unnamed language admissions.
    /// With an encoder pool this happens after encoding, so admission order can
    /// differ from arrival order but remains deterministic. Neither key depends
    /// on the run's random request UUIDs, so a repeated run assigns every request
    /// the same server.
    pub(crate) fn assign_server(&mut self, authored_request_id: Option<&str>) -> Option<u32> {
        if self.detokenization.workers == 1 {
            return None;
        }
        let key = match authored_request_id {
            // FNV-1a.
            Some(id) => id.bytes().fold(0xcbf2_9ce4_8422_2325, |hash: u64, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
            }),
            None => {
                self.unnamed_requests += 1;
                self.unnamed_requests
            }
        };
        Some(self.detokenization.server(key))
    }

    /// Hand the outputs of a pass that ended at `pass_end_ms` on `worker` to
    /// its detokenizer servers and return when the client receives them.
    /// `requests` lists the pass's requests in pass order, each with whether it
    /// has an output: a rejection has none and takes no server time.
    /// `server_of` gives the server [`Self::assign_server`] returned for a
    /// request. Call once per pass, in pass order. A time that is not finite
    /// is rejected before any state changes.
    pub(crate) fn receive_pass(
        &mut self,
        worker: usize,
        pass_end_ms: f64,
        requests: impl Iterator<Item = (Uuid, bool)>,
        server_of: impl Fn(Uuid) -> u32,
    ) -> Result<PassReceipt> {
        let latency = self.detokenization;
        if latency.workers == 1 {
            let outputs = requests.filter(|&(_, has_output)| has_output).count();
            if outputs == 0 {
                return Ok(PassReceipt::Together(pass_end_ms));
            }
            let finished_ms = self.job_end_ms(worker, 0, pass_end_ms, outputs)?;
            self.server_free_at_ms.insert((worker, 0), finished_ms);
            return Ok(PassReceipt::Together(finished_ms));
        }
        let mut counts = vec![0usize; latency.workers];
        let servers: Vec<u32> = requests
            .map(|(request_id, has_output)| {
                let server = server_of(request_id);
                counts[server as usize] += usize::from(has_output);
                server
            })
            .collect();
        let mut received_ms = vec![pass_end_ms; latency.workers];
        for (server, &outputs) in counts.iter().enumerate() {
            if outputs > 0 {
                received_ms[server] = self.job_end_ms(worker, server, pass_end_ms, outputs)?;
            }
        }
        for (server, &outputs) in counts.iter().enumerate() {
            if outputs > 0 {
                self.server_free_at_ms
                    .insert((worker, server), received_ms[server]);
            }
        }
        Ok(PassReceipt::PerServer {
            received_ms,
            servers,
        })
    }

    fn job_end_ms(
        &self,
        worker: usize,
        server: usize,
        pass_end_ms: f64,
        outputs: usize,
    ) -> Result<f64> {
        let start_ms = self
            .server_free_at_ms
            .get(&(worker, server))
            .map_or(pass_end_ms, |free_at_ms| free_at_ms.max(pass_end_ms));
        let finished_ms = start_ms + self.detokenization.service_ms(outputs);
        ensure!(
            finished_ms.is_finite(),
            "detokenizing {outputs} outputs of a pass that ends at {pass_end_ms} ms does not finish in finite time"
        );
        Ok(finished_ms)
    }

    /// Hold a finished request until the client receives the end of its
    /// response at `received_ms`.
    pub(crate) fn defer_terminal(
        &mut self,
        received_ms: f64,
        request_id: Uuid,
        status: ReplayTerminalStatus,
    ) {
        self.terminals.push(Reverse(PendingTerminal {
            at_ms: received_ms,
            entry: self.next_entry,
            request_id,
            status,
        }));
        self.next_entry += 1;
    }

    /// Finished requests the client has not received yet.
    pub(crate) fn len(&self) -> usize {
        self.terminals.len()
    }

    pub(crate) fn next_release_ms(&self) -> Option<f64> {
        self.terminals.peek().map(|Reverse(pending)| pending.at_ms)
    }

    /// Remove every finished request the client has received by `now_ms`, in
    /// receive time and entry order.
    pub(crate) fn release_due(&mut self, now_ms: f64) -> Vec<(f64, Uuid, ReplayTerminalStatus)> {
        let mut released = Vec::new();
        while self
            .terminals
            .peek()
            .is_some_and(|Reverse(pending)| pending.at_ms <= now_ms)
        {
            let Reverse(pending) = self.terminals.pop().expect("peeked client terminal");
            released.push((pending.at_ms, pending.request_id, pending.status));
        }
        released
    }
}

#[derive(Debug, Clone, Copy)]
struct PendingTerminal {
    at_ms: f64,
    entry: u64,
    request_id: Uuid,
    status: ReplayTerminalStatus,
}

impl PartialEq for PendingTerminal {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for PendingTerminal {}

impl PartialOrd for PendingTerminal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PendingTerminal {
    fn cmp(&self, other: &Self) -> Ordering {
        self.at_ms
            .total_cmp(&other.at_ms)
            .then_with(|| self.entry.cmp(&other.entry))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn path(workers: usize, base_ms: f64, per_output_ms: f64) -> DetokenizationStage {
        DetokenizationStage::new(
            DetokenizationLatency::new(workers, base_ms, per_output_ms).unwrap(),
        )
    }

    fn ids(range: std::ops::Range<u128>) -> impl Iterator<Item = (Uuid, bool)> {
        range.map(|id| (Uuid::from_u128(id), true))
    }

    #[test]
    fn a_pass_reaches_the_client_when_its_job_ends() {
        let mut path = path(1, 1.0, 0.5);
        assert_eq!(
            path.receive_pass(0, 10.0, ids(0..3), |_| 0).unwrap(),
            PassReceipt::Together(12.5)
        );
    }

    #[test]
    fn a_pass_without_outputs_takes_no_server_time() {
        let mut path = path(1, 1.0, 0.5);
        assert_eq!(
            path.receive_pass(0, 10.0, ids(0..0), |_| 0).unwrap(),
            PassReceipt::Together(10.0)
        );
        assert!(path.server_free_at_ms.is_empty());
    }

    #[test]
    fn base_time_occupies_the_server_and_workers_have_their_own() {
        let mut path = path(1, 4.0, 0.0);
        assert_eq!(
            path.receive_pass(0, 0.0, ids(0..1), |_| 0)
                .unwrap()
                .received_ms(0),
            4.0
        );
        // The next pass ends while the server is still busy and queues behind it.
        assert_eq!(
            path.receive_pass(0, 1.0, ids(0..1), |_| 0)
                .unwrap()
                .received_ms(0),
            8.0
        );
        assert_eq!(
            path.receive_pass(1, 1.0, ids(0..1), |_| 0)
                .unwrap()
                .received_ms(0),
            5.0
        );
        // An idle server starts at the pass end.
        assert_eq!(
            path.receive_pass(0, 20.0, ids(0..1), |_| 0)
                .unwrap()
                .received_ms(0),
            24.0
        );
    }

    /// Requests with an even id belong to server 0, the others to server 1.
    fn parity(request_id: Uuid) -> u32 {
        (request_id.as_u128() % 2) as u32
    }

    #[test]
    fn a_request_belongs_to_the_same_server_in_every_run() {
        let names: Vec<_> = (0..64).map(|id| format!("request-{id}")).collect();
        let mut forward = path(4, 1.0, 0.0);
        let mut backward = path(4, 1.0, 0.0);
        let servers: Vec<_> = names
            .iter()
            .map(|name| forward.assign_server(Some(name)).unwrap())
            .collect();
        // An authored id decides the server, whatever arrives before it.
        for (name, server) in names.iter().zip(&servers).rev() {
            assert_eq!(backward.assign_server(Some(name)), Some(*server));
        }
        // Requests without one take theirs from the order they arrive in.
        let unnamed = |path: &mut DetokenizationStage| -> Vec<_> {
            (0..64).map(|_| path.assign_server(None).unwrap()).collect()
        };
        let unnamed_servers = unnamed(&mut forward);
        assert_eq!(unnamed(&mut backward), unnamed_servers);
        // Both kinds spread over every server.
        for servers in [servers, unnamed_servers] {
            let used: std::collections::HashSet<_> = servers.into_iter().collect();
            assert_eq!(used.len(), 4);
        }
        assert_eq!(path(1, 1.0, 0.0).assign_server(Some("request-0")), None);
    }

    #[test]
    fn servers_split_a_pass_and_queue_independently() {
        let mut path = path(2, 1.0, 1.0);
        // Three outputs on server 0 and one on server 1.
        let first = path
            .receive_pass(
                0,
                0.0,
                // The rejection of request 3 is no output.
                [(0, true), (2, true), (4, true), (3, false), (1, true)]
                    .map(|(id, has_output)| (Uuid::from_u128(id), has_output))
                    .into_iter(),
                parity,
            )
            .unwrap();
        assert_eq!(
            [0, 1, 2, 3, 4].map(|request| first.received_ms(request)),
            [4.0, 4.0, 4.0, 2.0, 2.0]
        );
        // Server 1 is free again at 2 ms, server 0 only at 4 ms.
        let second = path.receive_pass(0, 3.0, ids(0..2), parity).unwrap();
        assert_eq!(second.received_ms(0), 6.0);
        assert_eq!(second.received_ms(1), 5.0);
        // A request's consecutive signals share its position in the pass.
        let mut position = PassPosition::default();
        assert_eq!(
            [7, 7, 8, 7].map(|id| position.of(Uuid::from_u128(id))),
            [0, 0, 1, 2]
        );
    }

    #[test]
    fn the_client_acts_on_a_request_when_it_receives_it() {
        let mut path = path(1, 1.0, 0.0);
        let (first, second, third) = (Uuid::from_u128(1), Uuid::from_u128(2), Uuid::from_u128(3));
        path.defer_terminal(7.0, first, ReplayTerminalStatus::Completed);
        path.defer_terminal(5.0, second, ReplayTerminalStatus::Rejected);
        path.defer_terminal(7.0, third, ReplayTerminalStatus::Completed);
        assert_eq!(path.len(), 3);
        assert_eq!(path.next_release_ms(), Some(5.0));
        assert_eq!(path.release_due(4.0), vec![]);
        assert_eq!(
            path.release_due(5.0),
            vec![(5.0, second, ReplayTerminalStatus::Rejected)]
        );
        // Requests received together are released in entry order.
        assert_eq!(
            path.release_due(7.0),
            vec![
                (7.0, first, ReplayTerminalStatus::Completed),
                (7.0, third, ReplayTerminalStatus::Completed),
            ]
        );
        assert_eq!(path.len(), 0);
        assert_eq!(path.next_release_ms(), None);
    }

    #[test]
    fn a_non_finite_receive_time_is_rejected_without_state_changes() {
        let mut path = path(2, 0.0, f64::MAX);
        // Server 1 can take one output, but two on server 0 overflow: nothing changes.
        assert!(
            path.receive_pass(
                0,
                0.0,
                [1, 0, 2].map(|id| (Uuid::from_u128(id), true)).into_iter(),
                parity
            )
            .is_err()
        );
        assert!(path.server_free_at_ms.is_empty());
    }

    #[test]
    fn zero_costs_disable_detokenization() {
        assert_eq!(DetokenizationLatency::new(1, 0.0, 0.0), None);
    }
}
