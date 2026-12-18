// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0

//! Modified from vLLM's `v1/kv_cache_layout.py`, pinned in THIRD_PARTY_NOTICES.md.

use super::{
    BackendNameRule, BackendNameSource, HeadGeometry, UNIFORM_SPEC, Worker, conflict, known,
};
use crate::AicError;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

// Physical axes in descending stride order. The initialized layer view's logical axes are
// [blocks, heads, tokens, content], with the layer axis supplied by its allocation.
const LAYOUTS: [(&str, [usize; 5]); 6] = [
    ("LBHNC", [0, 1, 2, 3, 4]),
    ("LBNHC", [0, 1, 3, 2, 4]),
    ("LHBNC", [0, 2, 1, 3, 4]),
    ("BLHNC", [1, 0, 2, 3, 4]),
    ("BLNHC", [1, 0, 3, 2, 4]),
    ("BHLNC", [1, 2, 0, 3, 4]),
];

/// A compact scalar preserves previously recorded names. An array retains measured alternatives
/// when unit dimensions make more than one physical order possible.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(untagged)]
pub(super) enum Layouts {
    Named(String),
    Possible(Vec<String>),
}

impl Layouts {
    pub(super) fn named(name: &str) -> Option<Self> {
        LAYOUTS
            .iter()
            .any(|(n, _)| *n == name)
            .then(|| Self::Named(name.to_owned()))
    }

    pub(super) fn names(&self) -> &[String] {
        match self {
            Self::Named(name) => std::slice::from_ref(name),
            Self::Possible(names) => names,
        }
    }

    pub(super) fn has_contiguous_blocks(&self) -> bool {
        self.names()
            .iter()
            .all(|name| !matches!(name.as_str(), "LHBNC" | "BHLNC"))
    }

    pub(super) fn from_names(mut names: Vec<String>) -> Option<Self> {
        names.sort_unstable();
        names.dedup();
        match names.len() {
            0 => None,
            1 => names.pop().map(Self::Named),
            _ => Some(Self::Possible(names)),
        }
    }

    pub(super) fn intersect(&self, other: &Self) -> Result<Self, AicError> {
        Self::from_names(
            self.names()
                .iter()
                .filter(|n| other.names().contains(n))
                .cloned()
                .collect(),
        )
        .ok_or_else(|| conflict("kv_cache_layout"))
    }

    pub(super) fn host(self, permute: Option<bool>) -> Option<Self> {
        if !self.names().iter().any(|n| n == "LBNHC") {
            return Some(self);
        }
        let mut names = self.names().to_vec();
        if permute != Some(false) {
            names.push("LBHNC".to_owned());
        }
        if permute == Some(true) {
            names.retain(|name| name != "LBNHC");
        }
        Self::from_names(names)
    }
}

// Indices into LAYOUTS. Only these two orders participate in the NIXL permutation.
const LBHNC: usize = 0;
const LBNHC: usize = 1;
pub(super) const ALL: u8 = (1 << LAYOUTS.len()) - 1;

fn routes_fit(senders: &[u8], receivers: &[[u8; 6]]) -> bool {
    // NIXL's repack flag belongs to the decoder worker. Native and repacked inputs
    // cannot share that decoder. Only MLA accepts several remote layouts unchanged.
    (1..=ALL).any(|set| {
        senders.iter().all(|s| s & set != 0)
            && receivers.iter().all(|opts| {
                opts.iter()
                    .any(|&r| set & !r == 0 && (set.count_ones() == 1 || r == ALL))
            })
    })
}

fn announced(received: &[u8; 6]) -> u8 {
    received
        .iter()
        .enumerate()
        .fold(0, |bits, (i, &v)| bits | (u8::from(v != 0) << i))
}

fn registration_options(
    worker: &Worker,
    orders: u8,
    version: Option<&str>,
    no_repack: bool,
) -> [u8; 6] {
    let choices = std::array::from_fn(|gpu| {
        if orders & (1 << gpu) != 0 {
            transfer(worker, gpu, version, no_repack)
        } else {
            [0; 6]
        }
    });
    receive_options(&choices, orders)
}

fn worker_pair_routable(
    sender: &Worker,
    receiver: &Worker,
    orders: (u8, u8),
    version: Option<&str>,
    no_repack: bool,
) -> bool {
    let send = announced(&registration_options(sender, orders.0, version, no_repack));
    registration_options(receiver, orders.1, version, no_repack)
        .iter()
        .any(|receive| receive & send != 0)
}

// A partially observed worker may have a TP rank without a DP engine identifier.
pub(super) fn routable(
    prefill: &[&Worker],
    decode: &[&Worker],
    version: Option<&str>,
    no_repack: bool,
    layouts: u8,
) -> bool {
    if let ([sender], [receiver]) = (prefill, decode) {
        return worker_pair_routable(sender, receiver, (layouts, layouts), version, no_repack);
    }
    let allowed = |w: &Worker| registration_options(w, layouts, version, no_repack);
    let senders = prefill
        .iter()
        .map(|w| announced(&allowed(w)))
        .collect::<Vec<_>>();
    let receivers = decode.iter().map(|w| allowed(w)).collect::<Vec<_>>();
    routes_fit(&senders, &receivers)
}

/// A measured receiver must accept a registration from every sender engine even if
/// its peer on that TP route was omitted. The sender engine broadcasts its physical GPU order.
/// The missing peer can still choose its own buffer and host permutation.
pub(super) fn partial_receivers_fit(
    roles: [(&[Worker], bool); 2],
    version: Option<&str>,
    no_repack: bool,
    layouts: u8,
) -> bool {
    if !roles.iter().any(|(workers, _)| {
        workers.iter().any(|w| {
            w.phase.is_some() && w.has_layout() && (w.tp_rank.is_none() || w.dp_rank.is_none())
        })
    }) {
        return true;
    }
    let engine = |w: &Worker, single: bool| w.dp_rank.or(single.then_some(0));
    let known = roles.map(|(workers, single)| {
        let mut orders = BTreeMap::new();
        for w in workers.iter().filter(|w| w.phase.is_some()) {
            if let Some(dp) = engine(w, single) {
                *orders.entry(dp).or_insert(layouts) &= possible_gpu(w);
            }
        }
        orders
    });
    let domain = |side: usize, w: &Worker| {
        engine(w, roles[side].1)
            .and_then(|dp| known[side].get(&dp).copied())
            .unwrap_or_else(|| possible_gpu(w) & layouts)
    };
    let unknown = Worker::default();
    let choices = |w: &Worker| std::array::from_fn(|gpu| transfer(w, gpu, version, no_repack));
    let unmeasured = choices(&unknown);
    let [(source, _), (dest, _)] = roles;
    let senders: BTreeSet<_> = source
        .iter()
        .filter(|w| w.phase.is_some())
        .map(|w| announced(&receive_options(&unmeasured, domain(0, w))))
        .collect();
    let senders: Vec<_> = senders.into_iter().collect();
    dest.iter().filter(|w| w.phase.is_some()).all(|w| {
        let receiver = receive_options(&choices(w), domain(1, w));
        routes_fit(&senders, &[receiver])
    })
}

fn mask(layout: Option<&Layouts>) -> u8 {
    layout.map_or(ALL, |values| {
        LAYOUTS.iter().enumerate().fold(0, |bits, (i, (name, _))| {
            bits | (u8::from(values.names().iter().any(|value| value == name)) << i)
        })
    })
}

/// For each announced layout, the set of remote layouts one decoder configuration can accept.
/// The host buffer changes LBNHC to LBHNC only for an ordinary attention worker with permutation enabled.
/// Older receipts retain only the announced layout, so either registration device can explain those observations.
fn transfer(worker: &Worker, gpu: usize, version: Option<&str>, no_repack: bool) -> [u8; 6] {
    let mut allowed = [0; 6];
    let effective = mask(worker.kv_cache_layout.as_ref());
    if mask(worker.gpu_cache_layout.as_ref()) & (1 << gpu) == 0 {
        return allowed;
    }
    for host in [false, true].into_iter().filter(|&host| {
        (!host || !worker.requires_gpu_buffer) && worker.host_buffer.is_none_or(|x| x == host)
    }) {
        for mla in [false, true]
            .into_iter()
            .filter(|v| worker.use_mla.is_none_or(|x| x == *v))
        {
            for permute in [false, true]
                .into_iter()
                .filter(|v| worker.permit_permute.is_none_or(|x| x == *v))
            {
                let local = if host && !mla && permute && gpu == LBNHC {
                    LBHNC
                } else {
                    gpu
                };
                if effective & (1 << local) == 0 {
                    continue;
                }
                let can_repack = permute
                    && !worker.requires_hma
                    && !no_repack
                    && (local == LBNHC || version.is_none_or(|v| v == "0.31.0"));
                allowed[local] |= if mla {
                    ALL
                } else {
                    (1 << local) | (u8::from(can_repack) << LBHNC)
                };
            }
        }
    }
    allowed
}

fn receive_options(choices: &[[u8; 6]; 6], domain: u8) -> [u8; 6] {
    let mut received = [0; 6];
    for (_, local) in choices
        .iter()
        .enumerate()
        .filter(|(i, _)| domain & (1 << i) != 0)
    {
        for (to, options) in received.iter_mut().zip(local) {
            *to |= options;
        }
    }
    received
}

pub(super) fn possible_gpu(worker: &Worker) -> u8 {
    if worker.kv_cache_layout.is_none() {
        return mask(worker.gpu_cache_layout.as_ref());
    }
    (0..LAYOUTS.len()).fold(0, |bits, gpu| {
        bits | (u8::from(transfer(worker, gpu, None, false) != [0; 6]) << gpu)
    })
}

pub(super) const LAYER_FIRST: u8 = 0b000111;
pub(super) const BLOCK_FIRST: u8 = 0b111000;

pub(super) fn push_gpu(worker: &Worker, single_head_mla: bool) -> u8 {
    let layouts = possible_gpu(worker);
    if !single_head_mla {
        return layouts;
    }
    // The one latent KV head has no stride effect. Moving H preserves the order of L, B, N and C.
    [LAYER_FIRST, BLOCK_FIRST]
        .into_iter()
        .filter(|class| class & layouts != 0)
        .fold(0, |all, class| all | class)
}

#[derive(Clone, Default)]
struct Engine {
    workers: BTreeMap<u64, Worker>,
    unranked_workers: Vec<Worker>,
    layouts: u8,
    route_observation: Option<(u64, Box<Worker>)>,
}

impl Engine {
    fn routed_workers(&self, ranks: u64) -> impl Iterator<Item = (u64, &Worker)> {
        self.workers
            .iter()
            .map(move |(&rank, worker)| (rank / ranks, worker))
            .chain(
                self.route_observation
                    .iter()
                    .map(|(route, worker)| (*route, worker.as_ref())),
            )
    }

    fn route_workers(&self, route: u64, ranks: u64) -> impl Iterator<Item = &Worker> {
        route
            .checked_mul(ranks)
            .into_iter()
            .flat_map(move |start| {
                self.workers
                    .range(start..=start.saturating_add(ranks - 1))
                    .map(|(_, worker)| worker)
            })
            .chain(
                self.route_observation
                    .iter()
                    .filter_map(move |(observed_route, worker)| {
                        (*observed_route == route).then_some(worker.as_ref())
                    }),
            )
    }
}

#[derive(Clone, Default)]
pub(crate) struct Deployment {
    engines: Vec<Engine>,
}

impl Deployment {
    pub(super) fn from_workers(
        workers: &[Worker],
        width: Option<u64>,
        tp: Option<u64>,
    ) -> Result<Self, AicError> {
        Self::collect_engines(workers, width, tp, false)
    }

    fn collect_engines(
        workers: &[Worker],
        width: Option<u64>,
        tp: Option<u64>,
        retain_unranked: bool,
    ) -> Result<Self, AicError> {
        let mut engines = BTreeMap::<u64, Engine>::new();
        for worker in workers {
            let Some(dp) = worker
                .dp_rank
                .or((tp.is_some() && tp == width).then_some(0))
            else {
                continue;
            };
            if let Some(rank) = worker.tp_rank.or((tp == Some(1)).then_some(0)) {
                engines
                    .entry(dp)
                    .or_default()
                    .workers
                    .entry(rank)
                    .or_default()
                    .combine(worker)?;
            } else if retain_unranked {
                engines
                    .entry(dp)
                    .or_default()
                    .unranked_workers
                    .push(worker.clone());
            }
        }
        for engine in engines.values_mut() {
            engine.layouts = engine
                .workers
                .values()
                .chain(&engine.unranked_workers)
                .fold(ALL, |layouts, w| layouts & possible_gpu(w));
            if engine.layouts == 0 {
                return Err(conflict("kv_cache_layout"));
            }
        }
        Ok(Self {
            engines: engines.into_values().collect(),
        })
    }

    fn route_workers(&self, route: u64, ranks: u64) -> impl Iterator<Item = (&Worker, u8)> {
        self.engines.iter().flat_map(move |engine| {
            engine
                .route_workers(route, ranks)
                .map(|worker| (worker, engine.layouts))
        })
    }
}

/// A DP engine advertises one physical GPU layout across TP ranks. Registration and receive-side
/// conversion remain worker-local. Try a common physical choice per engine and enforce the
/// all-to-all DP routes separately for each rank of the narrower TP role.
pub(super) fn engines_routable(
    prefill: &Deployment,
    decode: &Deployment,
    ranks_per_route: (u64, u64),
    version: Option<&str>,
    no_repack: bool,
    layouts: u8,
    push: bool,
) -> bool {
    if ![prefill, decode].iter().any(|r| {
        r.engines.iter().any(|e| {
            e.layouts != ALL
                || e.workers.values().any(Worker::has_layout)
                || e.unranked_workers.iter().any(Worker::has_layout)
                || e.route_observation
                    .as_ref()
                    .is_some_and(|(_, worker)| worker.has_layout())
        })
    }) {
        return true;
    }
    let unknown = Engine {
        layouts: ALL,
        ..Default::default()
    };
    let mut engines: Vec<_> = prefill.engines.iter().collect();
    if engines.is_empty() {
        engines.push(&unknown);
    }
    let senders_count = engines.len();
    if decode.engines.is_empty() {
        engines.push(&unknown);
    } else {
        engines.extend(&decode.engines);
    }
    let factors = (0..engines.len()).map(|i| {
        if i < senders_count {
            ranks_per_route.0
        } else {
            ranks_per_route.1
        }
    });
    let routes: BTreeSet<_> = engines
        .iter()
        .zip(factors.clone())
        .flat_map(|(engine, factor)| engine.routed_workers(factor).map(|(route, _)| route))
        .collect();
    let unknown_worker = Worker::default();
    let unknown_choices =
        std::array::from_fn(|gpu| transfer(&unknown_worker, gpu, version, no_repack));
    let unranked_receivers: Vec<_> = engines
        .iter()
        .enumerate()
        .skip(senders_count)
        .flat_map(|(index, engine)| {
            engine.unranked_workers.iter().map(move |worker| {
                (
                    index,
                    std::array::from_fn(|gpu| transfer(worker, gpu, version, no_repack)),
                )
            })
        })
        .collect();
    let mut domains = engines
        .iter()
        .map(|e| e.layouts & layouts)
        .collect::<Vec<_>>();
    let mut packed = Vec::new();
    // Cache the six hardware choices for measured ranks. One unknown worker per
    // engine and route represents any number of unmeasured ranks in that route.
    let options: Vec<_> = routes
        .into_iter()
        .map(|route| {
            let mut workers = Vec::new();
            for (index, (engine, factor)) in engines.iter().zip(factors.clone()).enumerate() {
                let offset = workers.len();
                workers.extend(
                    engine
                        .route_workers(route, factor)
                        .map(|worker| (index, worker)),
                );
                if engine.route_observation.is_none() && ((workers.len() - offset) as u64) < factor
                {
                    workers.push((index, &unknown_worker));
                }
            }
            let split = workers.partition_point(|(i, _)| *i < senders_count);
            for &(i, p) in workers[..split]
                .iter()
                .filter(|(_, w)| has_packed_evidence(w))
            {
                for &(j, d) in workers[split..]
                    .iter()
                    .filter(|(_, w)| has_packed_evidence(w))
                {
                    packed.push((i, j, p, d));
                }
            }
            workers
                .into_iter()
                .map(|(index, worker)| {
                    (
                        index,
                        std::array::from_fn(|gpu| transfer(worker, gpu, version, no_repack)),
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let fits = |domains: &[u8]| {
        if packed
            .iter()
            .any(|&(i, j, p, d)| packed_members_conflict(p, d, (domains[i], domains[j]), push))
        {
            return false;
        }
        if !unranked_receivers.is_empty() {
            // Known DP engines broadcast their physical layout on every route.
            // Relax the worker-local registration and the receiver's route.
            let senders: Vec<_> = engines[..senders_count]
                .iter()
                .zip(domains)
                .filter(|(engine, _)| engine.route_observation.is_none())
                .map(|(_, &domain)| announced(&receive_options(&unknown_choices, domain)))
                .collect();
            if !unranked_receivers.iter().all(|(index, choices)| {
                routes_fit(&senders, &[receive_options(choices, domains[*index])])
            }) {
                return false;
            }
        }
        options.iter().all(|choices| {
            let mut senders = Vec::new();
            let mut receivers = Vec::new();
            for (index, gpus) in choices {
                let received = receive_options(gpus, domains[*index]);
                if *index < senders_count {
                    senders.push(announced(&received));
                } else {
                    receivers.push(received);
                }
            }
            routes_fit(&senders, &receivers)
        })
    };
    // A single TP row has no second worker to constrain the same engine's physical layout.
    if ranks_per_route == (1, 1) && options.len() == 1 && packed.is_empty() {
        return fits(&domains);
    }
    shared_gpu_orders_fit(&mut domains, &fits)
}

fn shared_gpu_orders_fit(domains: &mut [u8], fits: &impl Fn(&[u8]) -> bool) -> bool {
    fn choose(domains: &mut [u8], fits: &impl Fn(&[u8]) -> bool) -> bool {
        if !fits(domains) {
            return false;
        }
        let narrowest = domains
            .iter()
            .enumerate()
            .filter(|(_, d)| d.count_ones() > 1)
            .min_by_key(|(_, d)| d.count_ones());
        let Some((i, &choices)) = narrowest else {
            return true;
        };
        for gpu in 0..LAYOUTS.len() {
            if choices & (1 << gpu) != 0 {
                domains[i] = 1 << gpu;
                if choose(domains, fits) {
                    return true;
                }
            }
        }
        domains[i] = choices;
        false
    }
    // Measured GPU names and a common feasible first choice need no search.
    let first: Vec<_> = domains.iter().map(|d| d & d.wrapping_neg()).collect();
    fits(&first) || choose(domains, fits)
}

/// A complete captured roster occupies each physical slot exactly once. Known TP or
/// DP coordinates and the engine's shared physical order restrict each placement.
struct RosterPlacement<'a> {
    workers: &'a [Worker],
    observations: &'a [Worker],
    slots: Vec<Option<usize>>,
    used: Vec<bool>,
    orders: Vec<u8>,
}

impl<'a> RosterPlacement<'a> {
    fn new(workers: &'a [Worker], observations: &'a [Worker], tp: usize, layouts: u8) -> Self {
        let engines = workers.len() / tp;
        let mut orders = vec![layouts; engines];
        for worker in observations {
            if let Some(dp) = worker.dp_rank.or((engines == 1).then_some(0))
                && let Some(order) = orders.get_mut(dp as usize)
            {
                *order &= possible_gpu(worker);
            }
        }
        Self {
            workers,
            observations,
            slots: vec![None; workers.len()],
            used: vec![false; workers.len()],
            orders,
        }
    }

    fn allows(&self, index: usize, slot: usize, tp: usize) -> bool {
        let w = &self.workers[index];
        w.tp_rank.is_none_or(|r| r == (slot % tp) as u64)
            && w.dp_rank.is_none_or(|r| r == (slot / tp) as u64)
            && possible_gpu(w) & self.orders[slot / tp] != 0
    }

    fn possible_orders(&self, w: &Worker) -> u8 {
        let engines = w
            .dp_rank
            .and_then(|dp| self.orders.get(dp as usize))
            .copied()
            .unwrap_or_else(|| self.orders.iter().fold(0, |all, order| all | order));
        engines & possible_gpu(w)
    }

    fn assigned(&self, tp: usize) -> Option<Deployment> {
        let mut ranks = Vec::with_capacity(self.workers.len());
        for (slot, index) in self.slots.iter().enumerate() {
            let mut w = self.workers[(*index)?].clone();
            w.dp_rank = Some((slot / tp) as u64);
            w.tp_rank = Some((slot % tp) as u64);
            ranks.push(w);
        }
        let mut deployment =
            Deployment::from_workers(&ranks, Some(self.workers.len() as u64), Some(tp as u64))
                .ok()?;
        for (engine, &order) in deployment.engines.iter_mut().zip(&self.orders) {
            // A separate observation may identify a DP engine without identifying its TP rank.
            engine.layouts &= order;
        }
        Some(deployment)
    }
}

/// Once the engine chooses this order, does the worker already prove the layout
/// observation for every allowed buffer device and host permutation?
fn engine_proves_observation(worker: &Worker, combined: &Worker, orders: u8) -> bool {
    if combined == worker {
        return true;
    }
    let mut with_layouts = worker.clone();
    with_layouts
        .kv_cache_layout
        .clone_from(&combined.kv_cache_layout);
    with_layouts
        .gpu_cache_layout
        .clone_from(&combined.gpu_cache_layout);
    if &with_layouts != combined {
        return false;
    }
    let recorded = mask(combined.kv_cache_layout.as_ref());
    (0..LAYOUTS.len())
        .filter(|gpu| orders & (1 << gpu) != 0)
        .all(|gpu| announced(&transfer(worker, gpu, None, false)) & !recorded == 0)
}

struct SlotObservation<'a> {
    side: usize,
    worker: &'a Worker,
    backend: Option<&'a SlotBackend<'a>>,
}

enum SlotBackend<'a> {
    First(&'a Worker, BackendNameRule),
    Packed(std::sync::Arc<Worker>),
}

/// Constrain the first name without merging the two exact backend inventories.
fn constrain_first_backend(worker: &mut Worker, observed: &Worker, rule: BackendNameRule) -> bool {
    use super::FirstBackendConstraint::{Exact, Folded};

    let slot_known = worker.has_first_names() && worker.first_names_known(rule);
    let exact = observed.exact_first_names().or_else(|| {
        if slot_known {
            worker.exact_first_names()
        } else {
            None
        }
    });
    let mut names = exact
        .or_else(|| observed.first_names())
        .cloned()
        .unwrap_or_else(|| observed.backends.iter().cloned().collect());
    names.retain(|name| {
        observed.could_be_first(name) && (!slot_known || worker.could_be_first(name))
    });
    if names.is_empty() {
        return false;
    }
    worker.bound_first_backends = Some(if exact.is_some() {
        Exact(names)
    } else {
        Folded(names)
    });
    true
}

/// Supplemental observations can describe the same worker. Bind each to one permitted
/// coordinate, keeping the merged facts and the common engine order for all later observations.
fn place_observations(
    roles: &mut [Deployment; 2],
    observations: &[SlotObservation<'_>],
    anonymous_engines: Option<[usize; 2]>,
    check_backend: bool,
    fits: &impl Fn(&[Deployment; 2]) -> bool,
) -> bool {
    let Some((slot, later)) = observations.split_first() else {
        return fits(roles);
    };
    let (side, observation) = (slot.side, slot.worker);
    // Within one route, identical slots are interchangeable once every ranked
    // observation for that side has been placed.
    let interchangeable = anonymous_engines.is_some()
        && observation.tp_rank.is_none()
        && later
            .iter()
            .all(|slot| slot.side != side || slot.worker.tp_rank.is_none());
    for dp in 0..roles[side].engines.len() {
        if observation.dp_rank.is_some_and(|d| d != dp as u64) {
            continue;
        }
        if let Some(first) = anonymous_engines.map(|engines| engines[side])
            && dp >= first
        {
            // Only unobserved engines have no observations pinned to their ID.
            let candidate = &roles[side].engines[dp];
            if roles[side].engines[first..dp]
                .iter()
                .any(|e| e.layouts == candidate.layouts && e.workers == candidate.workers)
            {
                continue;
            }
        }
        let mut engine_orders_tried = BTreeSet::new();
        let ranks = roles[side].engines[dp].workers.len() as u64;
        for tp in 0..ranks {
            if observation.tp_rank.is_some_and(|r| r != tp) {
                continue;
            }
            let engine = &mut roles[side].engines[dp];
            if interchangeable
                && engine
                    .workers
                    .range(..tp)
                    .any(|(_, w)| w == &engine.workers[&tp])
            {
                continue;
            }
            let worker = engine.workers.get_mut(&tp).expect("complete TP roster");
            let mut combined = worker.clone();
            if anonymous_engines.is_some() && combined == Worker::default() {
                // The first observation is the slot's evidence. Merging into an
                // empty worker can drop its historical backend alternatives.
                combined.clone_from(observation);
                combined.tp_rank = None;
                combined.dp_rank = None;
                if combined.constrain_registration_layout().is_err() {
                    continue;
                }
            } else if combined.combine(observation).is_err() {
                continue;
            }
            if check_backend && let Some(backend) = slot.backend {
                match backend {
                    SlotBackend::First(first, rule) => {
                        if !constrain_first_backend(&mut combined, first, *rule) {
                            continue;
                        }
                    }
                    SlotBackend::Packed(evidence) => {
                        combined.bound_packed_backends.push(evidence.clone())
                    }
                }
            }
            let order = engine.layouts & possible_gpu(&combined);
            if order == 0 {
                continue;
            }
            if engine_proves_observation(worker, &combined, order) {
                // This observation constrains only the engine. Every equivalent TP slot
                // yields the same state, including for observations that will be placed later.
                if order == engine.layouts {
                    return place_observations(
                        roles,
                        later,
                        anonymous_engines,
                        check_backend,
                        fits,
                    );
                }
                if engine_orders_tried.insert(order) {
                    let prior = std::mem::replace(&mut engine.layouts, order);
                    if place_observations(roles, later, anonymous_engines, check_backend, fits) {
                        return true;
                    }
                    roles[side].engines[dp].layouts = prior;
                }
                continue;
            }
            let prior_worker = std::mem::replace(worker, combined);
            let prior_order = std::mem::replace(&mut engine.layouts, order);
            if place_observations(roles, later, anonymous_engines, check_backend, fits) {
                return true;
            }
            let engine = &mut roles[side].engines[dp];
            engine.layouts = prior_order;
            engine.workers.insert(tp, prior_worker);
        }
    }
    false
}

/// Every worker must reach every peer in the corresponding TP route.
fn roster_counts_fit(
    roles: &[RosterPlacement; 2],
    compatible: &impl Fn(&Worker, &Worker, u8, u8) -> bool,
) -> bool {
    let (p, d) = (roles[0].workers, roles[1].workers);
    let pair = |a: &Worker, b: &Worker| {
        compatible(
            a,
            b,
            roles[0].possible_orders(a),
            roles[1].possible_orders(b),
        )
    };
    // For integral ratios, match individual workers to the required number of
    // peers with the existing augmenting-path matcher. Expand only to the larger width.
    if p.len().is_multiple_of(d.len()) {
        let peers: Vec<_> = (0..p.len()).map(|i| &d[i % d.len()]).collect();
        return super::roster::can_pair(p, &peers, |a, b| pair(a, b));
    }
    if d.len().is_multiple_of(p.len()) {
        let peers: Vec<_> = (0..d.len()).map(|i| &p[i % p.len()]).collect();
        return super::roster::can_pair(d, &peers, |b, a| pair(a, b));
    }
    // With different replica denominators, bound each cohort's demand by its share
    // of compatible peers. This disproves unequal map counts without replicating
    // the rosters up to their least common multiple. Exact placement follows.
    let cohorts = roles.each_ref().map(|role| {
        let mut groups = BTreeMap::new();
        for w in role.workers {
            let mut same = w.clone();
            same.dp_rank = None;
            *groups
                .entry((same, role.possible_orders(w)))
                .or_insert(0u128) += 1;
        }
        groups
    });
    for side in 0..2 {
        let peer = 1 - side;
        for ((w, domain), n) in &cohorts[side] {
            let eligible: u128 = cohorts[peer]
                .iter()
                .filter(|((other, order), _)| {
                    if side == 0 {
                        compatible(w, other, *domain, *order)
                    } else {
                        compatible(other, w, *order, *domain)
                    }
                })
                .map(|(_, count)| *count)
                .sum();
            if n * roles[peer].workers.len() as u128 > eligible * roles[side].workers.len() as u128
            {
                return false;
            }
        }
    }
    true
}

pub(super) struct RouteBackendChecks<F> {
    pub pair_fits: F,
    pub handshake: Option<(u8, BackendNameRule)>,
}

fn registration_observed(worker: &Worker) -> bool {
    worker.has_layout()
        || has_packed_evidence(worker)
        || worker.host_buffer.is_some()
        || worker.use_mla.is_some()
        || worker.permit_permute.is_some()
        || worker.requires_hma
        || worker.requires_gpu_buffer
}

fn observed_dp_count(phase_width: Option<u64>, tp: u64) -> Option<u64> {
    phase_width
        .filter(|&width| width > 0 && width.is_multiple_of(tp))
        .map(|width| width / tp)
}

fn packed_backend_rule(check: Option<(u8, BackendNameRule)>) -> Option<BackendNameRule> {
    check
        .filter(|&(orders, _)| orders != 0 && orders & !BLOCK_FIRST == 0)
        .map(|(_, rule)| rule)
}

/// A partial capture can constrain a route without proving which physical slot an
/// observation belongs to. A complete peer roster has already been placed.
fn partial_routes_fit(
    roles: [(&super::NixlIdentity, Option<&Deployment>); 2],
    tp: [usize; 2],
    layouts: u8,
    version: Option<&str>,
    no_repack: bool,
    push: bool,
    check: Option<(u8, BackendNameRule)>,
) -> bool {
    type Observation<'a> = (&'a Worker, Option<usize>, Option<u64>);
    type Route<'a> = [Vec<Observation<'a>>; 2];
    let narrow = tp[0].min(tp[1]);
    let packed_rule = packed_backend_rule(check);
    let mut routes = BTreeMap::<_, Route<'_>>::new();
    let mut unranked = BTreeSet::new();
    let mut engine_orders = Vec::new();
    let mut known_engines = [0..0, 0..0];
    let mut anonymous_engines = [None, None];
    let sender_side = usize::from(push);
    let receiver_side = 1 - sender_side;
    let sender_ranks = tp[sender_side] / narrow;
    for (side, (role, assigned)) in roles.into_iter().enumerate() {
        let dp_count = observed_dp_count(role.phase_width, tp[side] as u64);
        let ranks_per_route = (tp[side] / narrow) as u64;
        let first_engine = engine_orders.len();
        let mut engines = BTreeMap::new();
        let mut anonymous_workers = 0;
        let mut anonymous_sender_orders = 0;
        let recorded = if assigned.is_none() {
            role.workers.as_slice()
        } else {
            &[]
        };
        let recorded = recorded.iter().map(|w| {
            (
                w,
                ALL,
                w.observed_tp_route(tp[side] as u64, ranks_per_route),
                w.dp_rank,
                w.observed_tp_rank(tp[side] as u64),
            )
        });
        let placed = assigned
            .into_iter()
            .flat_map(|deployment| &deployment.engines)
            .enumerate()
            .flat_map(|(dp, engine)| {
                engine.workers.iter().map(move |(&rank, w)| {
                    (
                        w,
                        engine.layouts,
                        Some(rank / ranks_per_route),
                        Some(dp as u64),
                        Some(rank),
                    )
                })
            });
        for (worker, domain, route, dp, rank) in recorded.chain(placed) {
            let incomplete = worker.tp_rank.is_none()
                && (registration_observed(worker)
                    || check.is_some() && !worker.backends.is_empty());
            if route.is_none() && !incomplete {
                continue;
            }
            let gpu_orders = domain & possible_gpu(worker);
            let engine = dp.or((dp_count == Some(1)).then_some(0)).map(|dp| {
                let index = *engines.entry(dp).or_insert_with(|| {
                    let index = engine_orders.len();
                    engine_orders.push(layouts);
                    index
                });
                engine_orders[index] &= gpu_orders;
                index
            });
            if side == sender_side && engine.is_none() {
                anonymous_sender_orders |= gpu_orders;
            }
            if let Some(route) = route {
                anonymous_workers += usize::from(engine.is_none());
                routes.entry(route).or_default()[side].push((worker, engine, rank));
            } else if unranked.insert((side, engine, worker)) {
                // Identical observations can refer to the same worker. Preserve
                // all fields that can prevent two observations from merging.
                anonymous_workers += usize::from(engine.is_none());
            }
        }
        known_engines[side] = first_engine..engine_orders.len();
        if let Some(dp) = dp_count
            && anonymous_workers > 0
            && engines.keys().all(|&rank| rank < dp)
        {
            let unseen = dp - engines.len() as u64;
            // Sender layouts constrain even the routes without a capture from
            // that engine. One unseen engine per observation is enough.
            if side == sender_side || unseen < anonymous_workers as u64 {
                // An unused sender can copy the order of an engine that hosts
                // an anonymous observation. No other order needs to be tried.
                let orders = if side == sender_side {
                    layouts & anonymous_sender_orders
                } else {
                    layouts
                };
                engine_orders.resize(
                    engine_orders.len() + unseen.min(anonymous_workers as u64) as usize,
                    orders,
                );
                anonymous_engines[side] = Some(first_engine..engine_orders.len());
            }
        }
    }
    let engine_ranges = std::array::from_fn::<_, 2, _>(|side| {
        anonymous_engines[side]
            .as_ref()
            .unwrap_or(&known_engines[side])
    });
    let sender_engines = engine_ranges[sender_side];
    let unknown = Worker::default();
    let unknown_choices = std::array::from_fn(|gpu| transfer(&unknown, gpu, version, no_repack));
    let registrations_fit = |route: &Route<'_>, orders: &[u8]| {
        // With fixed engine orders, an anonymous worker can use any order
        // backed by an engine on its side. TP routing does not depend on DP.
        let anonymous_orders = anonymous_engines.each_ref().map(|engines| {
            engines.as_ref().map_or(layouts, |engines| {
                orders[engines.clone()]
                    .iter()
                    .fold(0, |domain, order| domain | order)
            })
        });
        let worker_orders = |side: usize, engine: Option<usize>| {
            engine.map_or(anonymous_orders[side], |i| orders[i])
        };
        let registration = |side: usize, &(worker, engine, _): &Observation<'_>| {
            registration_options(worker, worker_orders(side, engine), version, no_repack)
        };
        if route[0].iter().any(|&(p, p_engine, _)| {
            has_packed_evidence(p)
                && route[1].iter().any(|&(d, d_engine, _)| {
                    packed_members_conflict(
                        p,
                        d,
                        (worker_orders(0, p_engine), worker_orders(1, d_engine)),
                        push,
                    )
                })
        }) {
            return false;
        }
        let mut senders = Vec::with_capacity(route[sender_side].len() + sender_engines.len());
        let mut observed = vec![0; sender_engines.len()];
        for worker in &route[sender_side] {
            senders.push(announced(&registration(sender_side, worker)));
            if let Some(engine) = worker.1 {
                observed[engine - sender_engines.start] += 1;
            }
        }
        // Every sender engine uses the same GPU order even on routes whose
        // ranks were not captured. Leave their worker-local settings open.
        for (engine, count) in sender_engines.clone().zip(observed) {
            if count < sender_ranks {
                let choices = receive_options(&unknown_choices, orders[engine]);
                senders.push(announced(&choices));
            }
        }
        let receivers: Vec<_> = route[receiver_side]
            .iter()
            .map(|worker| registration(receiver_side, worker))
            .collect();
        routes_fit(&senders, &receivers)
    };
    let backends_fit = |route: &Route<'_>| {
        check.is_none_or(|check| {
            super::roster::routed_backends_fit(
                route.iter().flatten().map(|&(w, _, _)| (0, w)),
                check,
            )
        })
    };
    let declarations_fit = |route: &Route<'_>| {
        (0..2).all(|side| {
            let capacity = (tp[side] / narrow).saturating_mul(engine_ranges[side].len());
            if roles[side].1.is_some() || route[side].len() <= capacity {
                return true;
            }
            // Distinct complete declarations cannot share a slot, even if
            // they allow the same first backend for the route.
            let declarations: BTreeSet<_> = route[side]
                .iter()
                .filter(|(_, engine, _)| engine.is_some() || anonymous_engines[side].is_some())
                .filter(|(worker, _, _)| {
                    worker.backend_name_source == Some(BackendNameSource::Declared)
                        && worker.recorded_backend_sets.len() == 1
                })
                .filter_map(|(worker, _, _)| worker.recorded_backend_sets.first())
                .collect();
            declarations.len() <= capacity
        })
    };
    let fits = |route: &Route<'_>| {
        declarations_fit(route)
            && registrations_fit(route, &engine_orders)
            && packed_rule.map_or_else(
                || backends_fit(route),
                |rule| {
                    // Newly placed workers can contribute more concrete wire
                    // candidates. Test only pairwise exclusions before the leaf.
                    let workers = route.iter().flatten().map(|&(w, _, _)| w);
                    workers.clone().enumerate().all(|(i, worker)| {
                        workers
                            .clone()
                            .skip(i + 1)
                            .all(|peer| !worker.excludes_packed(peer, rule))
                    })
                },
            )
    };
    let mut routes: Vec<_> = routes.into_values().collect();
    if !routes.iter().all(&fits) {
        return false;
    }
    // Empty routes are interchangeable. At most one is needed per observation.
    let unobserved = narrow.saturating_sub(routes.len());
    routes.resize_with(
        routes.len() + unobserved.min(unranked.len()),
        Default::default,
    );
    type Placement<'a> = (usize, Observation<'a>, Vec<usize>);
    let mut placements = Vec::with_capacity(unranked.len());
    // A route that fails with one added observation cannot fit it later.
    for (side, engine, worker) in unranked {
        let observation = (worker, engine, None);
        let candidates: Vec<_> = routes
            .iter_mut()
            .enumerate()
            .filter_map(|(index, route)| {
                route[side].push(observation);
                let compatible = fits(route);
                route[side].pop();
                compatible.then_some(index)
            })
            .collect();
        if candidates.is_empty() {
            return false;
        }
        placements.push((side, observation, candidates));
    }
    placements.sort_by_key(|(_, _, candidates)| candidates.len());

    fn place<'a>(
        routes: &mut [Route<'a>],
        observations: &[Placement<'a>],
        fits: &impl Fn(&Route<'a>) -> bool,
        all_routes_fit: &impl Fn(&[Route<'a>]) -> bool,
    ) -> bool {
        let Some(((side, worker, candidates), remaining)) = observations.split_first() else {
            return all_routes_fit(routes);
        };
        for &index in candidates {
            if routes[..index].contains(&routes[index]) {
                continue;
            }
            routes[index][*side].push(*worker);
            if fits(&routes[index]) && place(routes, remaining, fits, all_routes_fit) {
                return true;
            }
            routes[index][*side].pop();
        }
        false
    }
    let slots_fit = |route: &Route<'_>, orders: &[u8]| {
        let mut outside: Route<'_> = Default::default();
        let mut deployments = [Deployment::default(), Deployment::default()];
        let mut observations = Vec::new();
        for side in 0..2 {
            let mut coordinates = BTreeSet::new();
            let needs_slots = roles[side].1.is_none()
                && route[side]
                    .iter()
                    .any(|&(_, engine, rank)| match (engine, rank) {
                        (Some(engine), Some(rank)) => !coordinates.insert((engine, rank)),
                        (Some(_), None) => true,
                        (None, _) => anonymous_engines[side].is_some(),
                    });
            if !needs_slots {
                outside[side].extend_from_slice(&route[side]);
                continue;
            }
            let ranks: BTreeSet<_> = route[side]
                .iter()
                .filter_map(|&(_, _, rank)| rank)
                .collect();
            let ranks: BTreeMap<_, _> = ranks
                .into_iter()
                .enumerate()
                .map(|(i, rank)| (rank, i as u64))
                .collect();
            // Distinct recorded ranks keep their identity. Any unrecorded
            // rank within the route is interchangeable until assigned.
            let slots = (tp[side] / narrow).min(route[side].len());
            let engines = engine_ranges[side];
            deployments[side].engines = engines
                .clone()
                .map(|engine| Engine {
                    layouts: orders[engine],
                    workers: (0..slots as u64)
                        .map(|rank| (rank, Worker::default()))
                        .collect(),
                    ..Default::default()
                })
                .collect();
            for &(worker, engine, rank) in &route[side] {
                if engine.is_none() && anonymous_engines[side].is_none() {
                    outside[side].push((worker, engine, rank));
                } else {
                    let mut observed = worker.clone();
                    observed.dp_rank = engine.map(|index| (index - engines.start) as u64);
                    observed.tp_rank = rank.map(|rank| ranks[&rank]);
                    observations.push((side, observed));
                }
            }
        }
        if observations.is_empty() {
            return true;
        }
        observations.sort_by_key(|(_, w)| (w.tp_rank.is_none(), w.dp_rank.is_none()));
        let observations: Vec<_> = observations
            .iter()
            .map(|(side, worker)| SlotObservation {
                side: *side,
                worker,
                backend: None,
            })
            .collect();
        let unobserved = std::array::from_fn(|side| {
            known_engines[side]
                .len()
                .min(deployments[side].engines.len())
        });
        place_observations(
            &mut deployments,
            &observations,
            Some(unobserved),
            false,
            &|placed| {
                let combined: Route<'_> = std::array::from_fn(|side| {
                    outside[side]
                        .iter()
                        .copied()
                        .chain(
                            placed[side]
                                .engines
                                .iter()
                                .zip(engine_ranges[side].clone())
                                .flat_map(|(engine, index)| {
                                    engine
                                        .workers
                                        .values()
                                        .filter(|worker| **worker != unknown)
                                        .map(move |w| (w, Some(index), None))
                                }),
                        )
                        .collect()
                });
                registrations_fit(&combined, orders) && backends_fit(&combined)
            },
        )
    };
    place(&mut routes, &placements, &fits, &|routes| {
        (packed_rule.is_none() || routes.iter().all(&backends_fit))
            && shared_gpu_orders_fit(&mut engine_orders.clone(), &|orders| {
                // Unobserved engines are interchangeable. Try each assignment of
                // orders to them once, without permuting their engine IDs.
                let ordered = (0..2).all(|side| {
                    orders[known_engines[side].end..engine_ranges[side].end]
                        .windows(2)
                        .all(|pair| {
                            pair.iter().any(|order| order.count_ones() > 1) || pair[0] <= pair[1]
                        })
                });
                let resolved = orders.iter().all(|order| order.count_ones() <= 1);
                ordered
                    && routes.iter().all(|route| {
                        registrations_fit(route, orders) && (!resolved || slots_fit(route, orders))
                    })
            })
    })
}

/// Check PP1 handoffs with missing worker coordinates. Each rank must reach
/// every peer in its TP route under one GPU order per engine.
pub(super) fn anonymous_layout_mismatch(
    roles: [&super::NixlIdentity; 2],
    tp: [usize; 2],
    layouts: u8,
    push: bool,
    version: Option<&str>,
    no_repack: bool,
    backend: RouteBackendChecks<impl Fn(&Worker, &Worker) -> bool>,
) -> Option<&'static str> {
    let narrow = tp[0].min(tp[1]);
    let fixed = roles.map(|role| role.rosters.is_empty());
    if narrow == 0
        || !tp[0].max(tp[1]).is_multiple_of(narrow)
        || (tp[0] == tp[1] && fixed.contains(&true))
        || roles.iter().zip(tp).any(|(role, width)| {
            role.rosters
                .iter()
                .any(|r| r.is_empty() || !r.len().is_multiple_of(width))
        })
    {
        return None;
    }
    let factors = tp.map(|width| width / narrow);
    let ranks_per_route = factors.map(|n| n as u64);
    let fixed_deployments = std::array::from_fn::<_, 2, _>(|side| {
        if !fixed[side] {
            return Ok(Deployment::default());
        }
        let role = roles[side];
        let width = tp[side] as u64;
        let mut deployment =
            Deployment::collect_engines(&role.workers, role.phase_width, role.tp_size, true)?;
        // A worker with missing coordinates can still constrain a known route.
        deployment
            .engines
            .extend(role.workers.iter().filter_map(|worker| {
                let dp_known = worker.dp_rank.is_some()
                    || role.tp_size == role.phase_width && role.tp_size.is_some();
                let tp_known = worker.tp_rank.is_some() || role.tp_size == Some(1);
                if dp_known && tp_known {
                    return None;
                }
                let route = worker.observed_tp_route(width, ranks_per_route[side])?;
                Some(Engine {
                    layouts: possible_gpu(worker),
                    route_observation: Some((route, Box::new(worker.clone()))),
                    ..Default::default()
                })
            }));
        Ok::<_, AicError>(deployment)
    });
    let [Ok(prefill), Ok(decode)] = fixed_deployments else {
        return Some("kv_cache_layout");
    };
    let fixed_deployments = [prefill, decode];
    let missing_engines = fixed
        .iter()
        .zip(&fixed_deployments)
        .any(|(&fixed, role)| fixed && role.engines.is_empty());
    let layouts_fit = |p: &Deployment, d: &Deployment| {
        let [p_ranks, d_ranks] = ranks_per_route;
        let (remote, local, widths) = if push {
            (d, p, (d_ranks, p_ranks))
        } else {
            (p, d, (p_ranks, d_ranks))
        };
        engines_routable(remote, local, widths, version, no_repack, layouts, push)
    };
    let added_observations = fixed_deployments
        .iter()
        .flat_map(|role| &role.engines)
        .any(|e| e.route_observation.is_some() || !e.unranked_workers.is_empty());
    let packed_rule = packed_backend_rule(backend.handshake);
    let has_packed_backend = |worker: &Worker| {
        packed_rule.is_some_and(|rule| {
            !worker.backends.is_empty()
                && (worker.selected_names_known(rule) || worker.physical_selection().is_some())
        })
    };
    let needs_route_placement = |side: usize, worker: &Worker| {
        let width = tp[side] as u64;
        let multiple_dp =
            observed_dp_count(roles[side].phase_width, width).is_some_and(|dp| dp > 1);
        (registration_observed(worker) || has_packed_backend(worker))
            && (worker.tp_rank.is_none() && width > 1 || worker.dp_rank.is_none() && multiple_dp)
    };
    // The Push caller checks layer-first and block-first hash candidates separately.
    let check_partial_routes = (!push || layouts & LAYER_FIRST == 0 || layouts & BLOCK_FIRST == 0)
        && roles.iter().enumerate().any(|(side, role)| {
            fixed[side]
                && role
                    .workers
                    .iter()
                    .any(|worker| needs_route_placement(side, worker))
        });
    if fixed == [true, true] {
        // The caller already checks registered engines and backends for known routes.
        let [p, d] = &fixed_deployments;
        if !missing_engines && added_observations && !layouts_fit(p, d) {
            return Some("kv_cache_layout");
        }
        if check_partial_routes
            && !partial_routes_fit(
                roles.map(|role| (role, None)),
                tp,
                layouts,
                version,
                no_repack,
                push,
                backend.handshake,
            )
        {
            return Some(if backend.handshake.is_some() {
                "attention_backend and kv_cache_layout"
            } else {
                "kv_cache_layout"
            });
        }
        return None;
    }
    let mut supplemental = Vec::new();
    let mut unplaced_backends = Vec::new();
    let first_backend_rule = backend
        .handshake
        .filter(|&(orders, _)| orders != 0 && orders & !LAYER_FIRST == 0)
        .map(|(_, rule)| rule);
    for (side, role) in roles.iter().enumerate() {
        let recorded: BTreeSet<_> = role.rosters.iter().flatten().collect();
        for worker in role.workers.iter().filter(|w| !recorded.contains(w)) {
            if !fixed[side]
                && (worker.phase.is_some()
                    || (worker.tp_rank.is_some() && worker.dp_rank.is_some()))
            {
                supplemental.push((side, Cow::Borrowed(worker), None));
                continue;
            }
            let first_backend = first_backend_rule
                .filter(|&rule| !worker.backends.is_empty() && worker.selected_names_known(rule));
            if !fixed[side] && factors != [1, 1] && registration_observed(worker) {
                // Place the registration and its backend constraint in
                // one slot, without replacing that slot's backend inventory.
                let slot_backend = first_backend
                    .map(|rule| SlotBackend::First(worker, rule))
                    .or_else(|| {
                        has_packed_backend(worker)
                            .then(|| SlotBackend::Packed(std::sync::Arc::new(worker.clone())))
                    });
                supplemental.push((
                    side,
                    Cow::Owned(Worker {
                        tp_rank: worker.tp_rank,
                        dp_rank: worker.dp_rank,
                        gpu_cache_layout: worker.gpu_cache_layout.clone(),
                        kv_cache_layout: worker.kv_cache_layout.clone(),
                        host_buffer: worker.host_buffer,
                        use_mla: worker.use_mla,
                        permit_permute: worker.permit_permute,
                        requires_hma: worker.requires_hma,
                        requires_gpu_buffer: worker.requires_gpu_buffer,
                        packed_mla_members: worker.packed_mla_members.clone(),
                        packed_mla_group_count: worker.packed_mla_group_count,
                        gpu_mla_pages: worker.gpu_mla_pages.clone(),
                        ..Default::default()
                    }),
                    slot_backend,
                ));
            } else if first_backend.is_some()
                && worker.tp_rank.is_none()
                && worker
                    .observed_tp_route(tp[side] as u64, ranks_per_route[side])
                    .is_none()
            {
                // This observation requires a compatible route but does not
                // identify a worker slot in the complete roster.
                unplaced_backends.push(worker);
            }
        }
    }
    let supplemental_registrations = supplemental
        .iter()
        .any(|(_, w, _)| registration_observed(w));
    if missing_engines
        && unplaced_backends.is_empty()
        && !supplemental_registrations
        && supplemental.iter().all(|(_, _, first)| first.is_none())
        && !check_partial_routes
    {
        return None;
    }
    let packed = roles
        .iter()
        .all(|role| role.workers.iter().any(has_packed_evidence));
    let has_layout = check_partial_routes
        || factors != [1, 1] && supplemental_registrations
        || roles
            .iter()
            .any(|role| role.workers.iter().any(Worker::has_layout));
    let cross_tp_backend = factors != [1, 1]
        && roles
            .iter()
            .any(|role| role.workers.iter().any(|w| !w.backends.is_empty()));
    if !packed && !has_layout && !cross_tp_backend {
        return None;
    }
    if !added_observations
        && supplemental.is_empty()
        && unplaced_backends.is_empty()
        && !check_partial_routes
        && roles
            .iter()
            .flat_map(|role| role.rosters.iter().flatten())
            .all(|w| w.tp_rank.is_some() && w.dp_rank.is_some())
    {
        return None;
    }
    supplemental.sort_by_key(|(_, w, backend)| {
        (backend.is_some(), w.dp_rank.is_none(), w.tp_rank.is_none())
    });
    let supplemental: Vec<_> = supplemental
        .iter()
        .map(|(side, worker, backend)| SlotObservation {
            side: *side,
            worker: worker.as_ref(),
            backend: backend.as_ref(),
        })
        .collect();
    let compatible = |p: &Worker, d: &Worker, a: u8, b: u8, check_backend: bool| {
        let (sender, receiver, orders) = if push { (d, p, (b, a)) } else { (p, d, (a, b)) };
        p.tp_rank
            .zip(d.tp_rank)
            .is_none_or(|(p, d)| p / ranks_per_route[0] == d / ranks_per_route[1])
            && (!check_backend || (backend.pair_fits)(p, d))
            && !packed_members_conflict(p, d, (a, b), push)
            && (receiver.use_mla == Some(true)
                || worker_pair_routable(sender, receiver, orders, version, no_repack))
    };
    let fits_fixed_peer = |side: usize, slot: usize, worker: &Worker, orders: u8, check_backend| {
        let peer = 1 - side;
        let route = (slot % tp[side]) as u64 / ranks_per_route[side];
        fixed_deployments[peer]
            .route_workers(route, ranks_per_route[peer])
            .all(|(other, peer_orders)| {
                if side == 0 {
                    compatible(worker, other, orders, peer_orders, check_backend)
                } else {
                    compatible(other, worker, peer_orders, orders, check_backend)
                }
            })
    };
    let fits_first_backend =
        |placements: &[RosterPlacement; 2], side: usize, slot: usize, worker: &Worker| {
            // A first-backend intersection cannot recover as more workers join.
            // The packed projection can discover new wire candidates at the leaf.
            let Some(check) = backend
                .handshake
                .filter(|&(layouts, _)| layouts == LAYER_FIRST)
            else {
                return true;
            };
            if worker.backends.is_empty() {
                return true;
            }
            let route = (slot % tp[side]) / factors[side];
            let fixed = fixed_deployments
                .iter()
                .zip(ranks_per_route)
                .flat_map(|(role, ranks)| {
                    role.route_workers(route as u64, ranks)
                        .map(|(worker, _)| worker)
                });
            let placed =
                placements
                    .iter()
                    .zip(tp)
                    .zip(factors)
                    .flat_map(|((role, width), ranks)| {
                        let start = route * ranks;
                        role.slots.chunks_exact(width).flat_map(move |engine| {
                            engine[start..start + ranks]
                                .iter()
                                .flatten()
                                .map(|&index| &role.workers[index])
                        })
                    });
            let workers = std::iter::once(worker)
                .chain(fixed)
                .chain(placed)
                .map(|worker| (route as u64, worker));
            super::roster::routed_backends_fit(workers, check)
        };
    let backends_fit = |p: &Deployment, d: &Deployment| {
        let workers = [p, d]
            .into_iter()
            .zip(ranks_per_route)
            .flat_map(|(role, factor)| {
                role.engines
                    .iter()
                    .flat_map(move |engine| engine.routed_workers(factor))
            });
        backend.handshake.is_none_or(|check| {
            if unplaced_backends.is_empty() {
                super::roster::routed_backends_fit(workers, check)
            } else {
                let observations = workers
                    .map(|(route, worker)| (Some(route), worker))
                    .chain(unplaced_backends.iter().map(|&worker| (None, worker)));
                super::roster::partial_routed_backends_fit(observations, check, Some(narrow as u64))
            }
        }) && p
            .engines
            .iter()
            .flat_map(|source| source.routed_workers(ranks_per_route[0]))
            .all(|(route, worker)| {
                d.route_workers(route, ranks_per_route[1])
                    .all(|(other, _)| (backend.pair_fits)(worker, other))
            })
    };
    let assignment_fits = |placements: &[RosterPlacement; 2], check_backend: bool| {
        let deployment = |side: usize| {
            if fixed[side] {
                Some(fixed_deployments[side].clone())
            } else {
                placements[side].assigned(tp[side])
            }
        };
        let Some(p) = deployment(0) else {
            return false;
        };
        let Some(d) = deployment(1) else {
            return false;
        };
        place_observations(
            &mut [p, d],
            &supplemental,
            None,
            check_backend,
            &|[p, d]| {
                (!check_backend || backends_fit(p, d))
                    && layouts_fit(p, d)
                    && (!check_partial_routes
                        || partial_routes_fit(
                            [
                                (roles[0], (!fixed[0]).then_some(p)),
                                (roles[1], (!fixed[1]).then_some(d)),
                            ],
                            tp,
                            layouts,
                            version,
                            no_repack,
                            push,
                            backend.handshake.filter(|_| check_backend),
                        ))
            },
        )
    };
    let [prefill, decode] = roles;
    let place = |role: &super::NixlIdentity, callback: &dyn Fn(&[Worker]) -> bool| {
        if role.rosters.is_empty() {
            callback(&[])
        } else {
            super::roster::handoff_workers_fit(&role.rosters, callback)
        }
    };
    let enough_compatible_peers = |side: usize, peers: &[Worker], check_backend: bool| {
        // Each route includes the same fraction of each complete peer roster.
        // Test this lower bound before enumerating positions for that roster.
        !fixed[side]
            || roles[side]
                .workers
                .iter()
                .filter(|worker| needs_route_placement(side, worker))
                .all(|worker| {
                    let orders = possible_gpu(worker) & layouts;
                    let required = peers.len() / narrow;
                    peers
                        .iter()
                        .filter(|peer| {
                            let peer_orders = possible_gpu(peer) & layouts;
                            if side == 0 {
                                compatible(worker, peer, orders, peer_orders, check_backend)
                            } else {
                                compatible(peer, worker, peer_orders, orders, check_backend)
                            }
                        })
                        .take(required)
                        .count()
                        == required
                })
    };
    let fits = |check_backend| {
        place(prefill, &|p| {
            place(decode, &|d| {
                let check_wire = check_backend && packed_rule.is_some();
                if check_partial_routes
                    && (!enough_compatible_peers(0, d, check_wire)
                        || !enough_compatible_peers(1, p, check_wire))
                {
                    return false;
                }
                place_rosters(
                    [
                        RosterPlacement::new(p, &prefill.workers, tp[0], layouts),
                        RosterPlacement::new(d, &decode.workers, tp[1], layouts),
                    ],
                    tp,
                    factors,
                    &|p, d, a, b| compatible(p, d, a, b, check_backend),
                    &|side, slot, worker, orders| {
                        fits_fixed_peer(side, slot, worker, orders, check_backend)
                    },
                    &|roles, side, slot, worker| {
                        !check_backend || fits_first_backend(roles, side, slot, worker)
                    },
                    &|roles| assignment_fits(roles, check_backend),
                )
            })
        })
    };
    if fits(true) {
        return None;
    }
    // Report the backend when the layouts fit without its constraints.
    if (packed || has_layout) && cross_tp_backend && fits(false) {
        return Some("attention_backend");
    }
    Some(if packed {
        "packed MLA member pages"
    } else if has_layout {
        "kv_cache_layout"
    } else {
        "attention_backend"
    })
}

fn place_rosters(
    mut roles: [RosterPlacement; 2],
    tp: [usize; 2],
    factors: [usize; 2],
    compatible: &impl Fn(&Worker, &Worker, u8, u8) -> bool,
    fits_fixed_peer: &impl Fn(usize, usize, &Worker, u8) -> bool,
    fits_first_backend: &impl Fn(&[RosterPlacement; 2], usize, usize, &Worker) -> bool,
    assignment_fits: &impl Fn(&[RosterPlacement; 2]) -> bool,
) -> bool {
    if roles.iter().any(|r| r.orders.contains(&0)) {
        return false;
    }
    // Identical workers add no placement constraint. This also avoids enumerating a large
    // homogeneous historical roster merely because its coordinate columns were absent.
    let anonymous = |w: &Worker| {
        let mut w = w.clone();
        w.tp_rank = None;
        w.dp_rank = None;
        w
    };
    let uniform = |rows: &[Worker]| {
        rows.split_first().is_none_or(|(first, rest)| {
            let first = anonymous(first);
            rest.iter().all(|w| anonymous(w) == first)
        })
    };
    if roles.iter().all(|role| uniform(role.workers)) {
        for role in &mut roles {
            role.slots.fill(Some(0));
        }
        return assignment_fits(&roles);
    }
    let fixed_side = roles.iter().position(|role| role.workers.is_empty());
    let fits_slot = |role: &RosterPlacement, side: usize, index: usize, slot: usize| {
        let width = tp[side];
        role.allows(index, slot, width)
            && (fixed_side != Some(1 - side)
                || fits_fixed_peer(
                    side,
                    slot,
                    &role.workers[index],
                    role.orders[slot / width] & possible_gpu(&role.workers[index]),
                ))
    };
    if let Some(fixed_side) = fixed_side {
        let side = 1 - fixed_side;
        let role = &roles[side];
        let indices: Vec<_> = (0..role.workers.len()).collect();
        // Fixed peers can leave too few eligible slots for a subset of workers.
        // Disprove such rosters before searching across shared engine layouts.
        if !super::roster::can_pair(&indices, &indices, |&index, &slot| {
            fits_slot(role, side, index, slot)
        }) {
            return false;
        }
    } else if !roster_counts_fit(&roles, compatible) {
        return false;
    }

    // Visit the most constrained slots first. Peers on the same TP route then
    // immediately constrain one another across every DP replica.
    let mut slots: Vec<_> = roles
        .iter()
        .enumerate()
        .flat_map(|(side, r)| (0..r.slots.len()).map(move |slot| (side, slot)))
        .collect();
    slots.sort_by_cached_key(|&(side, s)| {
        let r = &roles[side];
        let tp = tp[side];
        (
            (0..r.workers.len())
                .filter(|&i| fits_slot(r, side, i, s))
                .count(),
            (s % tp) / factors[side],
            s / tp,
            side,
        )
    });
    let candidates = roles.each_ref().map(|role| {
        let mut workers: Vec<_> = (0..role.workers.len()).collect();
        workers.sort_unstable_by_key(|&i| &role.workers[i]);
        workers
    });
    let free_tp = roles
        .iter()
        .all(|r| r.observations.iter().all(|w| w.tp_rank.is_none()));
    // A free TP route label is shared between the roles. Select a canonical
    // ordering of the first narrow engine; every placement has one such relabeling.
    let narrow_side = usize::from(tp[0] > tp[1]);
    let mut pending = vec![(0usize, None::<usize>, 0u8); slots.len()];
    let mut depth = 0;
    loop {
        let (side, slot) = slots[depth];
        let width = tp[side];
        let dp = slot / width;
        let (next, last, prior_order) = &mut pending[depth];
        if let Some(previous) = roles[side].slots[slot].take() {
            roles[side].used[previous] = false;
            roles[side].orders[dp] = *prior_order;
        }
        let mut placed = false;
        while let Some(&index) = candidates[side].get(*next) {
            *next += 1;
            let r = &roles[side];
            let w = &r.workers[index];
            if r.used[index]
                || !fits_slot(r, side, index, slot)
                || last.is_some_and(|j| r.workers[j] == *w)
            {
                continue;
            }
            *last = Some(index);
            if free_tp
                && side == narrow_side
                && dp == 0
                && r.slots[..width].iter().enumerate().any(|(rank, chosen)| {
                    chosen.is_some_and(|j| {
                        (rank < slot && r.workers[j] > *w) || (rank > slot && r.workers[j] < *w)
                    })
                })
            {
                continue;
            }
            let old = r.orders[dp];
            let domain = old & possible_gpu(w);
            let other_side = 1 - side;
            let peer = &roles[other_side];
            let route = (slot % width) / factors[side];
            let peer_ranks = factors[other_side];
            let start = route * peer_ranks;
            if peer
                .slots
                .chunks_exact(tp[other_side])
                .zip(&peer.orders)
                .any(|(engine, &other_order)| {
                    engine[start..start + peer_ranks]
                        .iter()
                        .flatten()
                        .any(|&i| {
                            let other = &peer.workers[i];
                            if side == 0 {
                                !compatible(w, other, domain, other_order)
                            } else {
                                !compatible(other, w, other_order, domain)
                            }
                        })
                })
            {
                continue;
            }
            if !fits_first_backend(&roles, side, slot, w) {
                continue;
            }
            *prior_order = old;
            roles[side].slots[slot] = Some(index);
            roles[side].used[index] = true;
            roles[side].orders[dp] = domain;
            placed = true;
            break;
        }
        if placed {
            if depth + 1 == slots.len() {
                if assignment_fits(&roles) {
                    return true;
                }
            } else {
                depth += 1;
            }
        } else {
            pending[depth] = (0, None, 0);
            if depth == 0 {
                return false;
            }
            depth -= 1;
        }
    }
}

// The 0.31 and 0.33 probes record a list of block-first views for each layer.
pub(super) fn block_first_probe(version: Option<&str>) -> bool {
    version.is_some_and(|v| matches!(v.split('+').next(), Some("0.31.0" | "0.33.0")))
}

fn layer_views(saved: &Value, block_first: bool) -> &[Value] {
    match saved.as_array() {
        Some(views) if block_first => views,
        _ => std::slice::from_ref(saved),
    }
}

fn on_gpu(cache: &Value, allocation: &Value, view: &Value, block_first: bool) -> bool {
    match allocation.get("host_resident") {
        Some(Value::Bool(host)) => !host,
        None if block_first => view["storage_id"].as_str().is_some_and(|id| {
            cache["storages"].as_array().is_some_and(|storages| {
                storages.iter().any(|s| {
                    s["storage_id"] == id
                        && s["device"]
                            .as_str()
                            .is_some_and(|d| d == "cuda" || d.starts_with("cuda:"))
                })
            })
        }),
        _ => false,
    }
}

pub(super) fn view_span(dims: &[(u64, u64)], item_bytes: u64) -> Option<u128> {
    dims.iter()
        .try_fold(u128::from(item_bytes), |span, &(count, stride)| {
            span.checked_add(u128::from(count.checked_sub(1)?) * u128::from(stride))
        })
}

fn view_dimensions(
    cache: &Value,
    allocation: &Value,
    layers: usize,
    view: &Value,
    block_first: bool,
) -> Option<Result<[(u64, u64); 5], AicError>> {
    if !on_gpu(cache, allocation, view, block_first) {
        return None;
    }
    let shape = view["shape"].as_array()?;
    let strides = view["stride_bytes"].as_array()?;
    if shape.len() != 4 || strides.len() != 4 || view["block_axis"] != 0 {
        return None;
    }
    // A negative stride on a non-singleton axis cannot describe these GPU views.
    let stride = |v: &Value| v.as_u64().or_else(|| v.as_i64().map(|_| 0));
    let layer_stride = stride(&allocation["layer_stride"]).or((layers == 1).then_some(0))?;
    let mut dims = [(layers as u64, layer_stride); 5];
    for (i, (size, step)) in shape.iter().zip(strides).enumerate() {
        let Some(size) = size.as_u64().filter(|&n| n > 0) else {
            return Some(Err(conflict("kv_cache_layout tensor dimensions")));
        };
        dims[i + 1] = (size, stride(step).or((size == 1).then_some(0))?);
    }
    Some(Ok(dims))
}

fn shared_spec(group: &Value) -> Option<&str> {
    group["spec_type"]
        .as_str()
        .filter(|name| known(name) && *name != UNIFORM_SPEC)
}

fn concrete_spec<'a>(group: &'a Value, name: &str) -> Option<&'a str> {
    shared_spec(group).or_else(|| shared_spec(&group["layer_specs"][name]))
}

/// The hybrid collector records this marker from every concrete layer spec in the group.
pub(super) fn prefix_cacheable(group: &Value) -> Option<bool> {
    let specs = group["layer_specs"].as_object()?;
    let layers = group["layer_names"]
        .as_array()
        .filter(|names| !names.is_empty() && names.len() == specs.len())?;
    let mut cacheable = true;
    for layer in layers {
        match specs.get(layer.as_str()?)?["spec_type"]
            .as_str()?
            .strip_prefix("vllm.v1.kv_cache_interface.")?
        {
            "CircularBufferSpec" => cacheable = false,
            "FullAttentionSpec"
            | "MLAAttentionSpec"
            | "SinkFullAttentionSpec"
            | "HiddenStateCacheSpec"
            | "SlidingWindowSpec"
            | "MambaSpec" => {}
            _ => return None,
        }
    }
    Some(cacheable)
}

pub(super) fn mla_groups(groups: Option<&Vec<Value>>, raw_groups: Option<&Vec<Value>>) -> bool {
    groups.is_some_and(|groups| {
        !groups.is_empty()
            && groups
                .iter()
                .all(|g| g["kind"] == "attention" && single_head_mla(g))
    }) && raw_groups.is_none_or(|raw| {
        !raw.is_empty()
            && groups.is_some_and(|normalized| {
                raw.len() == normalized.len() && raw.iter().all(|g| raw_mla_group(g, normalized))
            })
    })
}

pub(super) fn records_one_head(group: &Value) -> bool {
    group["num_kv_heads"] == 1
        || group["layer_names"].as_array().is_some_and(|names| {
            !names.is_empty()
                && names.iter().all(|n| {
                    n.as_str()
                        .is_some_and(|n| group["layer_specs"][n]["num_kv_heads"] == 1)
                })
        })
}

pub(super) fn single_head_mla(group: &Value) -> bool {
    let mla = |spec: &Value| {
        matches!(
            spec["spec_type"].as_str(),
            Some(
                "vllm.v1.kv_cache_interface.MLAAttentionSpec"
                    | "vllm.v1.kv_cache_interface.SlidingWindowMLASpec"
            )
        ) && spec
            .get("num_kv_heads")
            .is_none_or(|heads| heads.is_null() || *heads == 1)
    };
    if group["spec_type"] == UNIFORM_SPEC {
        return group["num_kv_heads"]
            .as_u64()
            .is_none_or(|heads| heads == 1)
            && group["layer_names"].as_array().is_some_and(|names| {
                !names.is_empty()
                    && names
                        .iter()
                        .all(|name| name.as_str().is_some_and(|n| mla(&group["layer_specs"][n])))
            });
    }
    mla(group)
        && group["layer_specs"]
            .as_object()
            .is_none_or(|layers| layers.values().all(mla))
}

/// The raw uniform wrapper names its layers. The normalized observation supplies
/// their concrete specs; some instrumented releases record those specs only there.
pub(super) fn raw_mla_group(raw: &Value, normalized: &[Value]) -> bool {
    if raw["spec_type"] != UNIFORM_SPEC {
        return single_head_mla(raw);
    }
    let Some(names) = raw["layer_names"]
        .as_array()
        .filter(|names| !names.is_empty())
    else {
        return false;
    };
    normalized.iter().any(|g| {
        g["spec_type"] == UNIFORM_SPEC
            && single_head_mla(g)
            && raw["num_kv_heads"].as_u64().is_none_or(|heads| heads == 1)
            && g["layer_names"].as_array().is_some_and(|other| {
                names.len() == other.len() && names.iter().all(|name| other.contains(name))
            })
            && raw["layer_specs"].as_object().is_none_or(|specs| {
                specs.iter().all(|(name, spec)| {
                    let measured = &g["layer_specs"][name];
                    !measured.is_null()
                        && spec["spec_type"]
                            .as_str()
                            .is_none_or(|t| measured["spec_type"] == t)
                        && spec["num_kv_heads"].as_u64().is_none_or(|h| h == 1)
                })
            })
    })
}

pub(super) fn check_layer_specs(group: &Value) -> Result<(), AicError> {
    if let Some(shared) = shared_spec(group)
        && group["layer_specs"].as_object().is_some_and(|layers| {
            layers.values().any(|layer| {
                layer["spec_type"]
                    .as_str()
                    .is_some_and(|specific| known(specific) && specific != shared)
            })
        })
    {
        return Err(conflict("cache group spec_type"));
    }
    Ok(())
}

/// UniformTypeKVCacheSpecs records each layer's spec. Older probes can record a shared
/// attention spec only on the group, or name a stock decoder class without its spec.
fn ordinary_spec(spec: &str) -> bool {
    matches!(
        spec,
        "vllm.v1.kv_cache_interface.FullAttentionSpec"
            | "vllm.v1.kv_cache_interface.SlidingWindowSpec"
            | "vllm.v1.kv_cache_interface.SinkFullAttentionSpec"
    )
}

pub(super) fn decoder_layers(group: &Value) -> impl Iterator<Item = (&str, bool)> {
    let names = group["layer_names"].as_array();
    let legacy = group["layer_classes"]
        .as_object()
        .or_else(|| group["layer_specs"].as_object())
        .filter(|_| names.is_none());
    names
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .chain(
            legacy
                .into_iter()
                .flat_map(|layers| layers.keys().map(String::as_str)),
        )
        .map(move |name| {
            let inner = group["layer_specs"][name]["spec_type"].as_str().filter(|name| known(name));
            let spec = shared_spec(group).or(inner).or_else(|| group["spec_type"].as_str());
            let ordinary = if group["kind"] == "convolution" {
                spec == Some("vllm.v1.kv_cache_interface.SlidingWindowSpec")
                    && group["layer_classes"][name] == "vllm.models.inkling.nvidia.sconv_swa_attn.InklingConvState"
            } else { match spec {
                Some(spec) => ordinary_spec(spec),
                None => matches!(
                    group["layer_classes"][name].as_str(),
                    Some(
                        "vllm.model_executor.layers.attention.Attention"
                            | "vllm.model_executor.layers.attention.attention.Attention"
                            | "vllm.model_executor.layers.attention.prefill_prefix_lm_attention.PrefillPrefixLMAttention"
                    )
                ),
            }};
            (name, ordinary)
        })
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub(super) struct LayerRegions {
    possible: BTreeSet<usize>,
    required: BTreeSet<usize>,
}

impl LayerRegions {
    pub(super) fn new(possible: BTreeSet<usize>, first_attention: Option<usize>) -> Self {
        // NIXL visits the native mixers in layer order and keeps the first name at each address.
        let required = possible
            .first()
            .copied()
            .filter(|i| first_attention.is_none_or(|a| *i < a))
            .into_iter()
            .collect();
        Self { possible, required }
    }

    pub(super) fn first_possible(&self) -> Option<usize> {
        self.possible.first().copied()
    }

    pub(super) fn exact(names: BTreeSet<usize>) -> Self {
        Self {
            required: names.clone(),
            possible: names,
        }
    }

    pub(super) fn merge(&mut self, other: &Self) {
        self.possible.retain(|name| other.possible.contains(name));
        self.required.extend(&other.required);
    }

    pub(super) fn missing(&self, peer: &Self) -> Option<usize> {
        self.required.difference(&peer.possible).next().copied()
    }
}

pub(super) fn nemotron_owners(names: &BTreeSet<String>, suffix: &str) -> Option<LayerRegions> {
    let mut indices = BTreeSet::new();
    for name in names {
        let (index, mixer) = name.strip_prefix("model.layers.")?.split_once('.')?;
        if !matches!(mixer, "mixer" | "mixer.attn") {
            return None;
        }
        if mixer == suffix {
            indices.insert(index.parse().ok()?);
        }
    }
    Some(LayerRegions::exact(indices))
}

/// A Mamba position is a possible region name. An aliased state can never replace an
/// earlier mixer at its address. The GPU probe retains the starts of its state views.
pub(super) fn nemotron_state_regions(
    rank: &Value,
    block_first: bool,
    groups: &[Value],
    skip_gpu_addresses: bool,
    owners: Option<&BTreeSet<String>>,
    observed_layers: &mut BTreeSet<usize>,
) -> Option<LayerRegions> {
    let mut names = BTreeMap::new();
    let mut first_attention = None;
    let mut complete = true;
    for g in groups {
        let state = match g["kind"].as_str() {
            Some("state") => true,
            Some("attention") => false,
            _ => {
                complete = false;
                continue;
            }
        };
        let Some(layers) = g["layer_names"].as_array() else {
            complete = false;
            continue;
        };
        for layer in layers {
            let suffix = if state { ".mixer" } else { ".mixer.attn" };
            let index = layer
                .as_str()
                .and_then(|n| n.strip_prefix("model.layers."))
                .and_then(|n| n.strip_suffix(suffix))
                .and_then(|n| n.parse::<usize>().ok());
            let (Some(index), Some(name)) = (index, layer.as_str()) else {
                complete = false;
                continue;
            };
            if state {
                if concrete_spec(g, name) == Some("vllm.v1.kv_cache_interface.MambaSpec") {
                    observed_layers.insert(index);
                    names.insert(index, name);
                } else {
                    complete = false;
                }
            } else {
                first_attention = Some(first_attention.map_or(index, |i: usize| i.min(index)));
            }
        }
    }
    if !complete || names.is_empty() {
        return None;
    }
    if let Some(exact) = owners.and_then(|n| nemotron_owners(n, "mixer")) {
        return Some(exact);
    }
    let mut regions = LayerRegions::new(names.keys().copied().collect(), first_attention);
    if skip_gpu_addresses {
        return Some(regions);
    }
    let cache = &rank["cache"];
    let mut addresses = BTreeSet::new();
    for (&i, &name) in names
        .iter()
        .take_while(|(i, _)| first_attention.is_none_or(|a| **i < a))
    {
        let views = layer_views(&cache["layer_tensors"][name], block_first);
        let Some((id, offset)) = views.first().and_then(|v| {
            let id = v["storage_id"].as_str()?;
            let allocation = cache["tensor_allocations"]
                .as_array()?
                .iter()
                .find(|allocation| {
                    allocation["storage_id"] == id
                        && allocation["layers"]
                            .as_array()
                            .is_some_and(|ns| ns.iter().any(|n| *n == name))
                })?;
            let start = v["storage_offset_bytes"].as_u64()?;
            (on_gpu(cache, allocation, v, block_first)
                && views.iter().all(|v| {
                    v["storage_id"] == id
                        && v["storage_offset_bytes"]
                            .as_u64()
                            .is_some_and(|offset| offset >= start)
                }))
            .then_some((id, start))
        }) else {
            break; // Later aliases can refer to this unobserved address.
        };
        if addresses.insert((id, offset)) {
            regions.required.insert(i);
        } else {
            regions.possible.remove(&i);
        }
    }
    Some(regions)
}

/// For a block-outer allocation NIXL registers per-layer pointers only when each
/// tensor row is contiguous and has exactly one physical cache page.
fn contiguous_page(
    group: &Value,
    name: &str,
    view: &Value,
    axes: &[(u64, u64)],
    item: u64,
) -> Option<u128> {
    let pool_block = group["block_size_tokens"].as_u64()?;
    let kernel_block = view["kernel_block_size_tokens"].as_u64()?;
    if kernel_block == 0 || !pool_block.is_multiple_of(kernel_block) {
        return None;
    }
    let page = group["layer_specs"][name]["page_size_bytes"]
        .as_u64()
        .or_else(|| shared_spec(group).and(group["spec_page_size_bytes"].as_u64()))?;
    let bytes = axes.iter().rev().try_fold(item, |width, &(n, stride)| {
        (n > 0 && (n == 1 || stride == width))
            .then(|| width.checked_mul(n))
            .flatten()
    })?;
    (bytes > 0 && bytes.checked_mul(pool_block / kernel_block) == Some(page))
        .then_some(u128::from(bytes))
}

/// The tagged NIXL connector retains the first layer name at each registered
/// address. Numeric substrings sort as integers, including double-digit layers.
fn layer_order(left: &str, right: &str) -> std::cmp::Ordering {
    fn parts(name: &str) -> impl Iterator<Item = (bool, usize, &[u8])> {
        name.as_bytes()
            .chunk_by(|a, b| a.is_ascii_digit() == b.is_ascii_digit())
            .map(|part| {
                if part[0].is_ascii_digit() {
                    let digits = &part[part.iter().take_while(|&&b| b == b'0').count()..];
                    (false, digits.len(), digits)
                } else {
                    (true, 0, part)
                }
            })
    }
    parts(left).cmp(parts(right))
}

fn attention_region(
    group: &Value,
    name: &str,
    view: &Value,
    bytes: u64,
    blocks: u64,
) -> Option<(u64, Option<u64>)> {
    let start = view["storage_offset_bytes"].as_u64()?;
    let shape = view["shape"].as_array()?;
    let steps = view["stride_bytes"].as_array()?;
    let item = view["element_size_bytes"].as_u64().filter(|&b| b > 0)?;
    if view["block_axis"] != 0 || shape.len() <= 1 || shape.len() != steps.len() {
        return None;
    }
    let dims = shape
        .iter()
        .zip(steps)
        .map(|(d, s)| Some((d.as_u64()?, s.as_u64()?)))
        .collect::<Option<Vec<_>>>()?;
    if u128::from(start).checked_add(view_span(&dims, item)?)? > u128::from(bytes) {
        return None;
    }
    let (num, stride) = dims[0];
    let kernel = view["kernel_block_size_tokens"]
        .as_u64()
        .filter(|&n| n > 0)?;
    let pool = group["block_size_tokens"].as_u64()?;
    if stride == 0 || !pool.is_multiple_of(kernel) || blocks.checked_mul(pool / kernel)? != num {
        return None;
    }
    let page = group["layer_specs"][name]["page_size_bytes"]
        .as_u64()
        .or_else(|| shared_spec(group).and(group["spec_page_size_bytes"].as_u64()))?;
    if page == 0 || pool == 0 || !page.is_multiple_of(pool / kernel) {
        return None;
    }
    let segment = num.checked_mul(stride)?;
    let block_major = bytes.checked_sub(segment).is_some_and(|tail| tail < stride);
    Some(if block_major {
        if let Some(width) = contiguous_page(group, name, view, &dims[1..], item) {
            (start, u64::try_from(width).ok())
        } else {
            (0, None)
        }
    } else {
        // The connector can split a plane-major cache into several regions.
        // A single observed segment determines its sole registration address.
        if dims.iter().try_fold(item, |n, (d, _)| n.checked_mul(*d))? != segment {
            return None;
        }
        (start, Some(page / (pool / kernel)))
    })
}

fn gpu_region_owners(rank: &Value, block_first: bool) -> Option<BTreeSet<String>> {
    let cache = &rank["cache"];
    let blocks = cache["num_blocks"].as_u64().filter(|&n| n > 0)?;
    let mut groups = BTreeMap::new();
    for group in cache["groups"].as_array()? {
        for name in group["layer_names"].as_array()? {
            if groups.insert(name.as_str()?, group).is_some() {
                return None;
            }
        }
    }
    if groups.is_empty() || groups.len() != cache["layer_tensors"].as_object()?.len() {
        return None;
    }
    let count = groups.len();
    let has_state = groups.values().any(|g| g["kind"] == "state");
    let mut owners: BTreeMap<(&str, u64), &str> = BTreeMap::new();
    for allocation in cache["tensor_allocations"].as_array()? {
        let storage_id = allocation["storage_id"].as_str()?;
        let bytes = cache["storages"]
            .as_array()?
            .iter()
            .find(|s| s["storage_id"] == storage_id)?["size_bytes"]
            .as_u64()?;
        for layer in allocation["layers"].as_array()? {
            let name = layer.as_str()?;
            let group = groups.remove(name)?;
            let views = layer_views(&cache["layer_tensors"][name], block_first);
            let first = views.first()?;
            if first["storage_id"] != storage_id || !on_gpu(cache, allocation, first, block_first) {
                return None;
            }
            let start = first["storage_offset_bytes"].as_u64()?;
            let address = match group["kind"].as_str()? {
                "state"
                    if concrete_spec(group, name)? == "vllm.v1.kv_cache_interface.MambaSpec" =>
                {
                    // The observer retains the typed state views of the same raw cache.
                    if !views.iter().all(|v| {
                        v["storage_id"] == storage_id
                            && v["storage_offset_bytes"]
                                .as_u64()
                                .is_some_and(|n| n >= start && n < bytes)
                    }) {
                        return None;
                    }
                    start
                }
                "attention" if views.len() == 1 && ordinary_spec(concrete_spec(group, name)?) => {
                    attention_region(group, name, first, bytes, blocks)?.0
                }
                _ => return None,
            };
            let owner = owners.entry((storage_id, address)).or_insert(name);
            match layer_order(name, owner) {
                std::cmp::Ordering::Less => *owner = name,
                std::cmp::Ordering::Equal if name != *owner => return None,
                _ => {}
            }
        }
    }
    (groups.is_empty() && (has_state || owners.len() < count))
        .then(|| owners.into_values().map(str::to_owned).collect())
}

/// PP1 NIXL 0.33 compares offsets and member page widths for whole packed MLA rows.
/// Every participating group must have the same measured GPU kernel and physical block stride.
pub(super) fn packed_mla_members(
    rank: &Value,
    layouts: u8,
) -> Option<BTreeMap<String, (u64, u64)>> {
    let config = &rank["resolved_config"];
    let cache = &rank["cache"];
    if rank["runtime"]["version"].as_str()?.split('+').next()? != "0.33.0"
        || config["parallel_config"]["pipeline_parallel_size"] != 1
        || config["kv_transfer_config"]["kv_buffer_device"] != "cuda"
    {
        return None;
    }
    // A layer-outer worker registers no whole packed rows, independent of its page geometry.
    if layouts & BLOCK_FIRST == 0 {
        return Some(BTreeMap::new());
    }
    packed_gpu_members(cache, false)
}

/// The connector uses one physical kernel block size across all participating layers.
fn mla_block_sizes(cache: &Value) -> Option<(u64, u64)> {
    let groups = cache["groups"].as_array()?;
    let kernels = cache["model_runner"]["kernel_block_sizes"].as_array()?;
    let block = groups.first()?["block_size_tokens"]
        .as_u64()
        .filter(|&n| n > 0)?;
    let kernel = kernels.first()?.as_u64().filter(|&n| n > 0)?;
    if kernels.len() != groups.len()
        || !block.is_multiple_of(kernel)
        || groups
            .iter()
            .zip(kernels)
            .any(|(g, k)| g["block_size_tokens"] != block || *k != kernel)
    {
        return None;
    }
    // Compressed layers do not participate in the connector's kernel selection.
    let proven = block == kernel
        || groups.iter().any(|g| {
            g["layer_names"].as_array().is_some_and(|ns| {
                !ns.is_empty()
                    && ns.iter().all(|n| {
                        n.as_str().is_some_and(|name| {
                            super::roster::participates_in_transfer_kernel(&g["layer_specs"][name])
                        })
                    })
            })
        });
    proven.then_some((block, kernel))
}

fn packed_gpu_members(cache: &Value, bound_views: bool) -> Option<BTreeMap<String, (u64, u64)>> {
    let groups = cache["groups"].as_array()?;
    let (block, kernel) = mla_block_sizes(cache)?;
    let ratio = block / kernel;
    let [storage] = cache["storages"].as_array()?.as_slice() else {
        return None;
    };
    let device = storage["device"].as_str()?;
    if !(device == "cuda" || device.starts_with("cuda:")) {
        return None;
    }
    let size = storage["size_bytes"].as_u64()?;
    let blocks = cache["num_blocks"].as_u64()?.checked_mul(ratio)?;
    if blocks == 0 {
        return None;
    }
    let views = cache["layer_tensors"].as_object()?;
    let mut members = BTreeMap::new();
    let mut row_stride = None;
    for group in groups {
        if group["kind"] != "attention" || !single_head_mla(group) {
            return None;
        }
        let names = group["layer_names"].as_array()?;
        for name in names {
            let name = name.as_str()?;
            let spec = &group["layer_specs"][name];
            let [view] = views.get(name)?.as_array()?.as_slice() else {
                return None;
            };
            let view_stride = view["stride_bytes"][0].as_u64().filter(|v| *v > 0)?;
            let view_kernel = view["kernel_block_size_tokens"]
                .as_u64()
                .filter(|&n| n > 0)?;
            let mapping = view["kernel_block_stride"].as_u64()?;
            let (stride, count) = if mapping == 0 && view_kernel == kernel {
                (view_stride, blocks)
            } else if bound_views && mapping > 0 && kernel.is_multiple_of(view_kernel) {
                // Bound views address manager block b at b * mapping. Recover the measured manager stride.
                let manager_stride = view_stride.checked_mul(mapping)?;
                if !manager_stride.is_multiple_of(ratio) {
                    return None;
                }
                let last = cache["num_blocks"]
                    .as_u64()?
                    .checked_sub(1)?
                    .checked_mul(mapping)?;
                (
                    manager_stride / ratio,
                    last.checked_add(block / view_kernel)?,
                )
            } else {
                return None;
            };
            let offset = view["storage_offset_bytes"].as_u64()?;
            let width = spec["page_size_bytes"].as_u64()? / ratio;
            if storage["storage_id"].as_str()? != view["storage_id"].as_str()?
                || view["block_axis"] != 0
                || view["shape"][0] != count
                || size / stride != blocks
                || width == 0
                || row_stride
                    .replace(stride)
                    .is_some_and(|other| other != stride)
                || offset.checked_add(width)? > stride
                || members.insert(name.to_owned(), (offset, width)).is_some()
            {
                return None;
            }
        }
    }
    (!members.is_empty() && members.len() == views.len()).then_some(members)
}

pub(super) fn packed_mla_group_count(groups: &[Value]) -> usize {
    groups
        .iter()
        .filter(|group| {
            group["layer_names"]
                .as_array()
                .is_some_and(|names| !names.is_empty())
        })
        .count()
}

/// Physical PP1 MLA GPU pages observed independently of the connector selected for serving.
/// Their member layout applies to CUDA block-first registration; Pull can split a single-group row.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, serde::Deserialize, serde::Serialize)]
pub(super) struct MlaPages {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    members: Option<BTreeMap<String, (u64, u64)>>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    shared_groups: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    region_names: Option<BTreeSet<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    block_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    region_widths: BTreeMap<String, u64>,
}

impl MlaPages {
    pub(super) fn observed(rank: &Value, layouts: u8, version: Option<&str>) -> Option<Self> {
        if version?.split('+').next()? != "0.33.0"
            || rank["resolved_config"]["parallel_config"]["pipeline_parallel_size"] != 1
        {
            return None;
        }
        let cache = &rank["cache"];
        let groups = cache["groups"].as_array()?;
        let raw = rank["raw_cache_config"]["groups"].as_array();
        if !mla_groups(Some(groups), raw)
            || groups.iter().chain(raw.into_iter().flatten()).any(|g| {
                g.get("enable_kv_transfer")
                    .is_some_and(|enabled| enabled != true)
                    || g.get("host_resident").is_some_and(|host| host != false)
            })
        {
            return None;
        }
        let members = (layouts & BLOCK_FIRST != 0)
            .then(|| packed_gpu_members(cache, true))
            .flatten();
        let shared_groups = members.is_some() && packed_mla_group_count(groups) > 1;
        let block_tokens = mla_block_sizes(cache).map(|(_, kernel)| kernel);
        let mut region_widths = BTreeMap::new();
        // A packed sender advertises every participating layer in its member map. For a
        // layer-first receiver, use NIXL registration addresses to establish the region names.
        let region_names = (|| {
            let mut addresses = BTreeSet::new();
            let mut names = BTreeSet::new();
            let views = cache["layer_tensors"].as_object()?;
            let blocks = cache["num_blocks"].as_u64().filter(|n| *n > 0)?;
            let stores: BTreeMap<_, _> = cache["storages"]
                .as_array()?
                .iter()
                .filter(|s| {
                    s["device"]
                        .as_str()
                        .is_some_and(|n| n == "cuda" || n.starts_with("cuda:"))
                })
                .filter_map(|s| Some((s["storage_id"].as_str()?, s["size_bytes"].as_u64()?)))
                .collect();
            for group in groups {
                for name in group["layer_names"].as_array()? {
                    let name = name.as_str()?;
                    let [view] = views.get(name)?.as_array()?.as_slice() else {
                        return None;
                    };
                    let storage = view["storage_id"].as_str()?;
                    let (address, width) =
                        attention_region(group, name, view, *stores.get(storage)?, blocks)?;
                    if !names.insert(name.to_owned()) || !addresses.insert((storage, address)) {
                        return None;
                    }
                    if view["kernel_block_stride"] == 0
                        && block_tokens
                            .is_some_and(|kernel| view["kernel_block_size_tokens"] == kernel)
                        && let Some(width) = width
                    {
                        region_widths.insert(name.to_owned(), width);
                    }
                }
            }
            (!names.is_empty() && names.len() == views.len()).then_some(names)
        })();
        if region_names.is_none() {
            region_widths.clear();
        }
        (members.is_some() || region_names.is_some()).then_some(Self {
            members,
            shared_groups,
            region_names,
            block_tokens,
            region_widths,
        })
    }

    pub(super) fn merge(&mut self, other: &Self) -> Result<(), AicError> {
        if let Some(other) = &other.members {
            if self.members.as_ref().is_some_and(|ours| ours != other) {
                return Err(conflict("packed MLA member pages"));
            }
            self.members = Some(other.clone());
        }
        if let Some(other) = &other.region_names {
            if self.region_names.as_ref().is_some_and(|ours| ours != other) {
                return Err(conflict("cache region names"));
            }
            self.region_names = Some(other.clone());
        }
        if let Some(other) = other.block_tokens {
            if self
                .block_tokens
                .replace(other)
                .is_some_and(|ours| ours != other)
            {
                return Err(conflict("physical transfer block size"));
            }
        }
        for (name, &width) in &other.region_widths {
            if self
                .region_widths
                .insert(name.clone(), width)
                .is_some_and(|ours| ours != width)
            {
                return Err(conflict("cache region widths"));
            }
        }
        self.shared_groups |= other.shared_groups;
        Ok(())
    }
}

fn selected_gpu_pages(worker: &Worker) -> Option<&MlaPages> {
    (worker.host_buffer == Some(false) && worker.use_mla == Some(true))
        .then_some(worker.gpu_mla_pages.as_ref())
        .flatten()
}

fn has_packed_evidence(worker: &Worker) -> bool {
    worker.packed_mla_members.is_some() || selected_gpu_pages(worker).is_some()
}

pub(super) fn packed_members_conflict(
    prefill: &Worker,
    decode: &Worker,
    layouts: (u8, u8),
    push: bool,
) -> bool {
    if !has_packed_evidence(prefill) || !has_packed_evidence(decode) {
        return false;
    }
    let p = possible_gpu(prefill) & layouts.0;
    let d = possible_gpu(decode) & layouts.1;
    if p == 0 || d == 0 {
        return false;
    }
    let empty = BTreeMap::new();
    let p_pages = selected_gpu_pages(prefill);
    let d_pages = selected_gpu_pages(decode);
    fn local_map<'a>(
        worker: &'a Worker,
        class: u8,
        pages: Option<&'a MlaPages>,
        empty: &'a BTreeMap<String, (u64, u64)>,
    ) -> Option<&'a BTreeMap<String, (u64, u64)>> {
        if class == LAYER_FIRST {
            Some(empty)
        } else {
            worker
                .packed_mla_members
                .as_ref()
                .or_else(|| pages?.members.as_ref())
        }
    }
    for source in [LAYER_FIRST, BLOCK_FIRST]
        .into_iter()
        .filter(|class| p & class != 0)
    {
        for dest in [LAYER_FIRST, BLOCK_FIRST]
            .into_iter()
            .filter(|class| d & class != 0)
        {
            let (Some(sender), Some(receiver)) = (
                local_map(prefill, source, p_pages, &empty),
                local_map(decode, dest, d_pages, &empty),
            ) else {
                return false;
            };
            // Layer-first registrations have empty packed maps, but their known
            // region names must still agree before those maps can compare equal.
            if source == LAYER_FIRST
                && dest == LAYER_FIRST
                && let (Some(remote), Some(local)) = (
                    p_pages.and_then(|pages| pages.region_names.as_ref()),
                    d_pages.and_then(|pages| pages.region_names.as_ref()),
                )
                && remote != local
            {
                continue;
            }
            if source == LAYER_FIRST
                && dest == LAYER_FIRST
                && let (Some(remote), Some(local)) = (p_pages, d_pages)
                && let (Some(remote_tokens), Some(local_tokens)) =
                    (remote.block_tokens, local.block_tokens)
                && (remote_tokens == 0
                    || local_tokens == 0
                    || !local_tokens.is_multiple_of(remote_tokens)
                    || local.region_widths.iter().any(|(name, width)| {
                        remote
                            .region_widths
                            .get(name)
                            .is_some_and(|&sent| width / (local_tokens / remote_tokens) != sent)
                    }))
            {
                continue;
            }
            if sender == receiver {
                return false;
            }
            if !push && receiver.is_empty() {
                if let (Some(remote), Some(local)) = (p_pages.and_then(|p| p.block_tokens), d_pages)
                    && let Some(tokens) = local.block_tokens
                    && (remote == 0
                        || tokens == 0
                        || !tokens.is_multiple_of(remote)
                        || local.region_widths.iter().any(|(n, width)| {
                            sender.get(n).is_some_and(|(_, remote_width)| {
                                width / (tokens / remote) != *remote_width
                            })
                        }))
                {
                    continue;
                }
                if p_pages.is_some_and(|pages| pages.shared_groups)
                    || prefill
                        .packed_mla_group_count
                        .is_some_and(|count| count > 1)
                {
                    continue;
                }
                if let (Some(known), Some(required)) = (
                    p_pages,
                    d_pages.and_then(|pages| pages.region_names.as_ref()),
                ) && known.members.is_some()
                    && !required.iter().all(|name| {
                        sender.contains_key(name)
                            || known
                                .region_names
                                .as_ref()
                                .is_some_and(|names| names.contains(name))
                    })
                {
                    continue;
                }
                return false;
            }
        }
    }
    true
}

pub(super) fn registered_layers(rank: &Value, block_first: bool) -> Option<BTreeSet<String>> {
    disjoint_layers(rank, block_first).or_else(|| {
        if rank
            .pointer("/resolved_config/kv_transfer_config/kv_buffer_device")
            .and_then(Value::as_str)
            == Some("cpu")
        {
            return None;
        }
        gpu_region_owners(rank, block_first)
    })
}

/// Disjoint ordinary cache pages register each layer under its own name. Older
/// probes can establish this even when the full shaped view is unavailable.
fn disjoint_layers(rank: &Value, block_first: bool) -> Option<BTreeSet<String>> {
    let cache = &rank["cache"];
    let groups = cache["groups"].as_array()?;
    let mut by_name = BTreeMap::new();
    for group in groups {
        let layers = group["layer_names"].as_array()?;
        if group["kind"] != "attention"
            || layers.is_empty()
            || !decoder_layers(group).all(|(_, ordinary)| ordinary)
        {
            return None;
        }
        for layer in layers {
            if by_name.insert(layer.as_str()?, group).is_some() {
                return None;
            }
        }
    }
    if cache["layer_tensors"].as_object()?.len() != by_name.len() {
        return None;
    }
    let blocks = cache["num_blocks"].as_u64().filter(|&n| n > 0)?;
    let mut placed = BTreeSet::new();
    let mut ranges = Vec::new();
    for allocation in cache["tensor_allocations"].as_array()? {
        let layers = allocation["layers"].as_array()?;
        let block_stride = allocation["block_stride"].as_u64().filter(|&n| n > 0)?;
        if layers.is_empty() {
            return None;
        }
        for layer in layers {
            let name = layer.as_str()?;
            let group = by_name.get(name)?;
            let [view] = layer_views(&cache["layer_tensors"][name], block_first) else {
                return None;
            };
            let storage = allocation["storage_id"].as_str()?;
            if view["block_axis"] != 0
                || view["storage_id"] != storage
                || !on_gpu(cache, allocation, view, block_first)
                || !placed.insert(name.to_owned())
            {
                return None;
            }
            let start = view["storage_offset_bytes"].as_u64()?;
            let stride = view["stride_bytes"][0].as_u64().filter(|&n| n > 0)?;
            let mut span = u128::from(blocks) * u128::from(block_stride);
            let mut page = None;
            if let Some(shape) = view["shape"].as_array() {
                let steps = view["stride_bytes"].as_array()?;
                let dims = shape
                    .iter()
                    .zip(steps)
                    .map(|(n, step)| Some((n.as_u64()?, step.as_u64()?)))
                    .collect::<Option<Vec<_>>>()?;
                let physical = u128::from(dims.first()?.0);
                // The probe records a whole pool-block stride on the allocation and kernel-block
                // strides on the view. The final logical block can have unused trailing slots.
                if shape.len() != steps.len()
                    || !block_stride.is_multiple_of(stride)
                    || physical * u128::from(stride) > span
                    || physical * u128::from(stride) <= span - u128::from(block_stride)
                {
                    return None;
                }
                // Head- or plane-major views can extend beyond the first run of blocks.
                let item = view["element_size_bytes"].as_u64()?;
                span = span.max(view_span(&dims, item)?);
                page = contiguous_page(group, name, view, &dims[1..], item)
                    .filter(|width| *width <= u128::from(stride));
            } else if block_first || stride != block_stride {
                return None;
            }
            ranges.push((
                storage,
                u128::from(start),
                u128::from(start).checked_add(span)?,
                u128::from(stride),
                page,
            ));
        }
    }
    ranges.sort_unstable();
    for (i, &(storage, start, end, stride, page)) in ranges.iter().enumerate() {
        for &(peer, next, _, step, width) in &ranges[i + 1..] {
            if peer != storage || next >= end {
                break;
            }
            // BL* can interleave per-layer pages inside every physical block.
            // Only equal strides and disjoint occupied bytes prove this layout.
            let delta = (next - start) % stride;
            if stride != step
                || !page
                    .zip(width)
                    .is_some_and(|(a, b)| a <= delta && b <= stride - delta)
            {
                return None;
            }
        }
    }
    (!by_name.is_empty() && by_name.len() == placed.len()).then_some(placed)
}

pub(super) fn from_strides(
    rank: &Value,
    heads: &mut BTreeMap<String, HeadGeometry>,
    block_first: bool,
) -> Result<Option<Layouts>, AicError> {
    if rank["schema_version"] != super::roster::INDEXED_SCHEMA
        && !super::roster::has_measured_worker_pool(rank)
    {
        return Ok(None);
    }
    let cache = &rank["cache"];
    // A separate state allocation can have four axes with different meanings.
    let attention_layers = cache["groups"].as_array().map(|groups| {
        groups
            .iter()
            .filter(|g| matches!(g["kind"].as_str(), Some("attention" | "convolution")))
            .flat_map(|g| {
                decoder_layers(g)
                    .filter(|(_, ordinary)| *ordinary)
                    .map(move |(name, _)| (name, g["kind"] == "attention"))
            })
            .collect::<BTreeMap<_, _>>()
    });
    let recorded_specs: BTreeMap<_, _> = cache["groups"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|g| {
            decoder_layers(g).filter_map(move |(name, _)| Some((name, concrete_spec(g, name)?)))
        })
        .collect();
    // Only a decoder cache spec supplies logical KV geometry. An Inkling window or an MLA
    // indexer may carry similarly named dimensions for different data.
    for group in rank["raw_cache_config"]["groups"]
        .as_array()
        .into_iter()
        .flatten()
    {
        check_layer_specs(group)?;
        for (name, ordinary) in decoder_layers(group) {
            if let Some(raw) = concrete_spec(group, name)
                && recorded_specs.get(name).is_some_and(|saved| *saved != raw)
            {
                return Err(conflict("cache group spec_type"));
            }
            if !ordinary
                || attention_layers
                    .as_ref()
                    .and_then(|layers| layers.get(name))
                    != Some(&true)
            {
                continue;
            }
            for spec in shared_spec(group)
                .map(|_| group)
                .into_iter()
                .chain(group["layer_specs"].get(name))
            {
                let saved = HeadGeometry {
                    num_kv_heads: spec["num_kv_heads"].as_u64().filter(|v| *v > 0),
                    head_size: spec["head_size"].as_u64().filter(|v| *v > 0),
                    ..Default::default()
                };
                if !saved.is_empty() {
                    heads.entry(name.to_owned()).or_default().merge(&saved)?;
                }
            }
        }
    }
    let (Some(allocations), Some(tensors)) = (
        cache["tensor_allocations"].as_array(),
        cache["layer_tensors"].as_object(),
    ) else {
        return Ok(None);
    };
    let storages: BTreeMap<_, _> = cache["storages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|storage| Some((storage["storage_id"].as_str()?, storage)))
        .collect();
    let mut candidates = LAYOUTS.to_vec();
    let mut measured = false;
    for allocation in allocations {
        let layers = allocation["layers"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or_default();
        for name in layers {
            let name = name.as_str().unwrap_or_default();
            if attention_layers
                .as_ref()
                .is_some_and(|names| !names.contains_key(name))
            {
                continue;
            }
            let saved = tensors.get(name).unwrap_or(&Value::Null);
            let views = layer_views(saved, block_first);
            for view in views {
                if allocation["host_resident"] == false
                    && [allocation, view]
                        .into_iter()
                        .filter_map(|v| v["storage_id"].as_str().and_then(|id| storages.get(id)))
                        .filter_map(|storage| storage["device"].as_str())
                        .any(|name| name != "cuda" && !name.starts_with("cuda:"))
                {
                    return Err(conflict("kv_cache_layout storage device"));
                }
                let item = view
                    .get("element_size_bytes")
                    .map(|value| {
                        super::positive(value)
                            .ok_or_else(|| conflict("kv_cache_layout element_size_bytes"))
                    })
                    .transpose()?;
                let Some(dims) =
                    view_dimensions(cache, allocation, layers.len(), view, block_first)
                else {
                    // Opaque views contribute no constraint on the initialized layout.
                    continue;
                };
                let dims = dims?;
                if let (Some(size), Some(start), Some(item)) = (
                    view["storage_id"]
                        .as_str()
                        .and_then(|id| storages.get(id))
                        .and_then(|storage| storage["size_bytes"].as_u64()),
                    view["storage_offset_bytes"].as_u64(),
                    item,
                ) {
                    let end = view_span(&dims[1..], item)
                        .and_then(|span| u128::from(start).checked_add(span));
                    if end.is_none_or(|end| end > u128::from(size)) {
                        return Err(conflict("kv_cache_layout tensor storage bounds"));
                    }
                }
                measured = true;
                // Inkling packs several streams into C. Only an ordinary attention view describes KV heads.
                if attention_layers
                    .as_ref()
                    .and_then(|layers| layers.get(name))
                    == Some(&true)
                {
                    heads
                        .entry(name.to_owned())
                        .or_default()
                        .merge(&HeadGeometry {
                            num_kv_heads: Some(dims[2].0),
                            // C is the packed storage width, which need not equal the logical head size.
                            content_size: (views.len() == 1).then_some(dims[4].0),
                            ..Default::default()
                        })?;
                }
                candidates.retain(|(_, order)| {
                    let mut span = u128::from(item.unwrap_or(1));
                    for &axis in order.iter().rev() {
                        let (size, stride) = dims[axis];
                        if size == 0 || (size > 1 && u128::from(stride) < span) {
                            return false;
                        }
                        if size > 1 {
                            span += u128::from(size - 1) * u128::from(stride);
                        }
                    }
                    true
                });
                if candidates.is_empty() {
                    return Err(conflict("kv_cache_layout"));
                }
            }
        }
    }
    if !measured {
        return Ok(None);
    }
    Ok(Layouts::from_names(
        candidates
            .into_iter()
            .map(|(name, _)| name.to_owned())
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn layer_first_mla_compares_matching_registered_regions_by_name() {
        let worker = |name: &str, a, b| Worker {
            host_buffer: Some(false),
            use_mla: Some(true),
            gpu_cache_layout: Layouts::named("LBNHC"),
            gpu_mla_pages: Some(MlaPages {
                block_tokens: Some(16),
                region_names: Some(BTreeSet::from(["a".into(), name.into()])),
                region_widths: BTreeMap::from([("a".into(), a), (name.into(), b)]),
                ..Default::default()
            }),
            ..Default::default()
        };
        let sender = worker("b", 64, 32);
        for push in [false, true] {
            assert!(!packed_members_conflict(&sender, &sender, (ALL, ALL), push));
            assert!(packed_members_conflict(
                &sender,
                &worker("b", 32, 64),
                (ALL, ALL),
                push
            ));
            let mut renamed = worker("c", 64, 32);
            // Complete region names conflict even without physical block sizes.
            renamed.gpu_mla_pages.as_mut().unwrap().block_tokens = None;
            assert!(packed_members_conflict(&sender, &renamed, (ALL, ALL), push));
            renamed.gpu_mla_pages.as_mut().unwrap().region_names = None;
            assert!(!packed_members_conflict(
                &sender,
                &renamed,
                (ALL, ALL),
                push
            ));
        }
    }

    #[test]
    fn split_mla_regions_use_the_receiver_to_sender_physical_block_ratio() {
        let maps = |bytes| BTreeMap::from([("a".to_owned(), bytes)]);
        let sender = Worker {
            host_buffer: Some(false),
            use_mla: Some(true),
            gpu_cache_layout: Layouts::named("BLHNC"),
            gpu_mla_pages: Some(MlaPages {
                block_tokens: Some(16),
                members: Some(BTreeMap::from([("a".to_owned(), (0, 64))])),
                ..Default::default()
            }),
            ..Default::default()
        };
        for (tokens, width, conflict) in [
            (Some(16), 64, false),
            (Some(16), 32, true),
            (Some(32), 128, false),
            (Some(32), 64, true),
            (Some(24), 96, true),
            (None, 32, false),
        ] {
            let destination = Worker {
                host_buffer: Some(false),
                use_mla: Some(true),
                gpu_cache_layout: Layouts::named("LBHNC"),
                gpu_mla_pages: Some(MlaPages {
                    block_tokens: tokens,
                    region_widths: maps(width),
                    ..Default::default()
                }),
                ..Default::default()
            };
            assert_eq!(
                packed_members_conflict(&sender, &destination, (ALL, ALL), false),
                conflict
            );
        }
    }

    fn registered_layers(rank: &Value) -> Option<BTreeSet<String>> {
        super::registered_layers(rank, block_first_probe(rank["runtime"]["version"].as_str()))
    }

    fn from_strides(
        rank: &Value,
        heads: &mut BTreeMap<String, HeadGeometry>,
    ) -> Result<Option<Layouts>, AicError> {
        super::from_strides(
            rank,
            heads,
            block_first_probe(rank["runtime"]["version"].as_str()),
        )
    }

    #[test]
    fn layer_names_require_complete_nonoverlapping_ordinary_buffers() {
        let view = |start| json!({"storage_id":"s0","storage_offset_bytes":start,"block_axis":0,"stride_bytes":[16]});
        let mut row = json!({"cache":{"num_blocks":2,
            "groups":[{"kind":"attention","layer_names":["a","b"],"spec_type":"vllm.v1.kv_cache_interface.FullAttentionSpec"}],
            "tensor_allocations":[{"storage_id":"s0","layers":["b","a"],"block_stride":16,"host_resident":false}],
            "layer_tensors":{"a":view(0),"b":view(32)}}});
        let names = BTreeSet::from(["a".to_owned(), "b".to_owned()]);
        assert_eq!(registered_layers(&row), Some(names));
        row["cache"]["layer_tensors"]["b"] = view(16);
        assert!(registered_layers(&row).is_none());
        row["cache"]["tensor_allocations"][0]["layers"] = json!(["a"]);
        assert!(registered_layers(&row).is_none());
    }

    #[test]
    fn registered_layers_follow_the_cuda_views_of_each_probe() {
        let names = BTreeSet::from(["a".to_owned(), "b".to_owned()]);
        for version in ["0.31.0", "0.32.0", "0.33.0"] {
            for per_block in [1, 4] {
                let pool_stride = 16_384 * per_block;
                let layer_bytes = 40 * pool_stride;
                let view = |start| {
                    let tensor = json!({"storage_id":"s0", "storage_offset_bytes":start, "block_axis":0,
                        "shape":[40 * per_block, 2, 16, 256],
                        "stride_bytes":[16_384, 8192, 512, 2],
                        "element_size_bytes":2, "kernel_block_size_tokens":16});
                    if version == "0.32.0" {
                        tensor
                    } else {
                        json!([tensor])
                    }
                };
                let mut rank = json!({"schema_version":"aisimulate-runtime-observation/v1",
                    "runtime":{"version":version}, "cache":{"num_blocks":40,
                        "groups":[{"kind":"attention", "layer_names":["a","b"], "block_size_tokens":16 * per_block,"spec_page_size_bytes":pool_stride,
                                   "spec_type":"vllm.v1.kv_cache_interface.FullAttentionSpec"}],
                        "storages":[{"storage_id":"s0", "size_bytes":2 * layer_bytes, "device":"cuda:0"}],
                        "tensor_allocations":[{"storage_id":"s0", "layers":["a","b"],
                            "offset":0, "size":2 * layer_bytes, "layer_stride":layer_bytes, "block_stride":pool_stride}],
                        "layer_tensors":{"a":view(0),"b":view(layer_bytes)}}});
                if version == "0.32.0" {
                    rank["cache"]["tensor_allocations"][0]["host_resident"] = json!(false);
                }
                assert_eq!(
                    registered_layers(&rank).as_ref(),
                    Some(&names),
                    "{version} {per_block}"
                );
                let mut interleaved = rank.clone();
                let al = &mut interleaved["cache"]["tensor_allocations"][0];
                al["block_stride"] = json!(2 * pool_stride);
                al["layer_stride"] = json!(16_384);
                for (i, name) in ["a", "b"].iter().enumerate() {
                    let layer = &mut interleaved["cache"]["layer_tensors"][name];
                    let tensor = if version == "0.32.0" {
                        layer
                    } else {
                        &mut layer[0]
                    };
                    tensor["stride_bytes"][0] = json!(32_768);
                    tensor["storage_offset_bytes"] = json!(i * 16_384);
                }
                assert_eq!(registered_layers(&interleaved).as_ref(), Some(&names));
                let layer = &mut interleaved["cache"]["layer_tensors"]["b"];
                let tensor = if version == "0.32.0" {
                    layer
                } else {
                    &mut layer[0]
                };
                tensor["storage_offset_bytes"] = json!(8_192);
                assert!(registered_layers(&interleaved).is_none());
                let layer = &mut interleaved["cache"]["layer_tensors"]["b"];
                let tensor = if version == "0.32.0" {
                    layer
                } else {
                    &mut layer[0]
                };
                tensor["storage_offset_bytes"] = json!(16_384);
                tensor["stride_bytes"] = json!([32_768, 512, 1024, 2]);
                assert_eq!(
                    registered_layers(&interleaved),
                    Some(BTreeSet::from(["a".to_owned()])),
                    "the shared row keeps its first registration"
                );
                rank["cache"]["layer_tensors"]["b"] = view(0);
                assert_eq!(
                    registered_layers(&rank),
                    Some(BTreeSet::from(["a".to_owned()])),
                    "aliased {version}"
                );
                rank["cache"]["layer_tensors"]["b"] = view(layer_bytes);
                let first = &mut rank["cache"]["layer_tensors"]["a"];
                let first = if version == "0.32.0" {
                    first
                } else {
                    &mut first[0]
                };
                first["stride_bytes"][1] = json!(layer_bytes);
                assert!(
                    registered_layers(&rank).is_none(),
                    "overlapping planes {version}"
                );
            }
        }
    }

    #[test]
    fn shared_attention_and_mamba_buffers_keep_the_first_name_at_each_address() {
        let attention = "model.layers.0.mixer.attn";
        let earlier = "model.layers.3.mixer";
        let later = "model.layers.11.mixer";
        let alias = "model.layers.4.mixer.attn";
        let state = |start| {
            json!([{"storage_id":"s", "storage_offset_bytes":start},
                                   {"storage_id":"s", "storage_offset_bytes":start + 4}])
        };
        let page = |start| {
            json!([{"storage_id":"s", "storage_offset_bytes":start,
            "shape":[4,1,1,8], "stride_bytes":[16,16,16,2], "block_axis":0,
            "element_size_bytes":2, "kernel_block_size_tokens":1}])
        };
        let mut rank = json!({"runtime":{"version":"0.33.0"}, "cache":{"num_blocks":4,
            "groups":[{"kind":"attention", "layer_names":[attention,alias], "block_size_tokens":1,
                "spec_type":"vllm.v1.kv_cache_interface.FullAttentionSpec", "spec_page_size_bytes":16},
                {"kind":"state", "layer_names":[earlier,later],
                "spec_type":"vllm.v1.kv_cache_interface.MambaSpec"}],
            "storages":[{"storage_id":"s", "size_bytes":128, "device":"cuda:0"}],
            "tensor_allocations":[{"layers":[later,alias,attention,earlier], "storage_id":"s"}],
            "layer_tensors":{(attention):page(0),(earlier):state(64),(later):state(64),(alias):page(64)}}});
        assert_eq!(
            registered_layers(&rank),
            Some(BTreeSet::from([attention.to_owned(), earlier.to_owned()]))
        );
        rank["cache"]["layer_tensors"][earlier] = state(0);
        assert_eq!(
            registered_layers(&rank),
            Some(BTreeSet::from([attention.to_owned(), alias.to_owned()]))
        );
        rank["cache"]["layer_tensors"][later][1]["storage_id"] = json!("unobserved");
        assert!(registered_layers(&rank).is_none());
    }

    #[test]
    fn ordinary_spec_and_view_must_agree_with_the_recorded_storage() {
        let full = "vllm.v1.kv_cache_interface.FullAttentionSpec";
        let mut rank = json!({"schema_version":"aisimulate-runtime-observation/v1",
            "raw_cache_config":{"groups":[{"layer_names":["a"],"spec_type":full}]},
            "cache":{"groups":[{"kind":"attention","layer_names":["a"],"spec_type":full}],
            "tensor_allocations":[{"layers":["a"],"host_resident":false}],
            "storages":[{"storage_id":"s","size_bytes":32}],
            "layer_tensors":{"a":{"storage_id":"s","storage_offset_bytes":8,"element_size_bytes":2,
                "block_axis":0,"shape":[2,1,2,2],"stride_bytes":[16,8,4,2]}}}});
        let project = |rank: &Value| from_strides(rank, &mut BTreeMap::new());
        assert!(project(&rank).is_ok());
        let mut historical = rank.clone();
        historical["cache"]["layer_tensors"]["a"]
            .as_object_mut()
            .unwrap()
            .remove("element_size_bytes");
        assert!(super::Worker::observed(&historical, None).is_ok());
        let mut zero = rank.clone();
        zero["cache"]["layer_tensors"]["a"]["element_size_bytes"] = json!(0);
        assert!(super::Worker::observed(&zero, None).is_err());
        rank["cache"]["groups"][0]["spec_type"] =
            json!("vllm.v1.kv_cache_interface.MLAAttentionSpec");
        assert!(project(&rank).is_err());
        rank["cache"]["groups"][0]["spec_type"] = json!(full);
        rank["cache"]["layer_tensors"]["a"]["shape"][2] = json!(-2);
        assert!(project(&rank).is_err());
        rank["cache"]["layer_tensors"]["a"]["shape"][2] = json!(2);
        rank["cache"]["layer_tensors"]["a"]["stride_bytes"][0] = json!(32);
        assert!(project(&rank).is_err());
        rank["cache"].as_object_mut().unwrap().remove("storages");
        assert!(project(&rank).is_ok());
    }

    #[test]
    fn tensor_strides_preserve_every_feasible_physical_order() {
        let capture = |shape: [u64; 4], strides: [u64; 4], layer_stride| {
            let view = json!({"shape":shape,"stride_bytes":strides,"block_axis":0});
            json!({"schema_version":"aisimulate-runtime-observation/v1", "cache":{
                "tensor_allocations":[{"layers":["a","b"],"host_resident":false,"layer_stride":layer_stride}],
                "layer_tensors":{"a":view,"b":view}
            }})
        };
        let inferred = |rank: &Value| from_strides(rank, &mut BTreeMap::new()).unwrap();
        let shape = [100, 2, 16, 4];
        let compact = capture(shape, [256, 128, 8, 2], 25600);
        assert_eq!(inferred(&compact), Layouts::named("LBHNC"));
        assert_eq!(
            inferred(&capture(shape, [256, 8, 16, 2], 25600)),
            Layouts::named("LBNHC")
        );
        assert_eq!(
            inferred(&capture(shape, [512, 8, 16, 2], 256)),
            Layouts::named("BLNHC")
        );
        for invalid in [[256, 0, 8, 2], [256, 8, 8, 2], [256, 64, 8, 2]] {
            assert!(from_strides(&capture(shape, invalid, 25600), &mut BTreeMap::new()).is_err());
        }
        let one_head = capture([100, 1, 16, 4], [128, 0, 8, 2], 12800);
        assert_eq!(
            inferred(&one_head).unwrap().names(),
            ["LBHNC", "LBNHC", "LHBNC"]
        );
        let mut block_first = capture([10, 1, 64, 32], [10240, 4096, 64, 2], 4096);
        block_first["runtime"] = json!({"version":"0.33.0"});
        let cache = &mut block_first["cache"];
        cache["tensor_allocations"][0]
            .as_object_mut()
            .unwrap()
            .remove("host_resident");
        cache["storages"] = json!([{"storage_id":"s0","device":"cuda:0"}]);
        for view in cache["layer_tensors"].as_object_mut().unwrap().values_mut() {
            view["storage_id"] = json!("s0");
            *view = json!([view]);
        }
        for version in ["0.31.0", "0.33.0"] {
            block_first["runtime"]["version"] = json!(version);
            assert_eq!(
                inferred(&block_first).unwrap().names(),
                ["BHLNC", "BLHNC", "BLNHC"]
            );
        }
        block_first["cache"]["storages"][0]["device"] = json!("cpu");
        assert_eq!(inferred(&block_first), None);
        let mut empty = compact.clone();
        empty["cache"]["tensor_allocations"] = json!([]);
        assert_eq!(inferred(&empty), None);
        let mut incomplete = compact.clone();
        incomplete["cache"]["layer_tensors"]
            .as_object_mut()
            .unwrap()
            .remove("b");
        assert_eq!(inferred(&incomplete), Layouts::named("LBHNC"));
        let mut unrelated = compact;
        unrelated["schema_version"] = json!("other");
        assert_eq!(inferred(&unrelated), None);
    }
    #[test]
    fn opaque_or_separate_state_views_do_not_erase_attention_layouts() {
        let head_first = json!({"shape":[10,2,16,4],"stride_bytes":[4096,128,8,2],"block_axis":0});
        let token_first = json!({"shape":[10,2,16,4],"stride_bytes":[4096,8,16,2],"block_axis":0});
        let opaque = json!({"shape":[10,512],"stride_bytes":[4096,2],"block_axis":0});
        for block_first in [false, true] {
            let view = |v: &Value| if block_first { json!([v]) } else { v.clone() };
            for (a, b, layout) in [
                (&head_first, &opaque, Some("BLHNC")),
                (&opaque, &head_first, Some("BLHNC")),
                (&token_first, &token_first, Some("BLNHC")),
                (&opaque, &opaque, None),
                (&head_first, &token_first, Some("conflict")),
            ] {
                let rank = json!({
                    "schema_version":"aisimulate-runtime-observation/v1",
                    "runtime":{"version": if block_first { "0.33.0" } else { "0.32.0" }},
                    "cache":{
                        "groups":[{"kind":"attention","layer_classes":{"a":"vllm.model_executor.layers.attention.Attention","b":"vllm.model_executor.layers.attention.Attention"}},
                                  {"kind":"state","layer_classes":{"s":"State"}}],
                        "tensor_allocations":[{"layers":["a","b"],"host_resident":false,"layer_stride":1024},
                                              {"layers":["s"],"host_resident":false,"layer_stride":1024}],
                        "layer_tensors":{"a":view(a),"b":view(b),"s":view(&token_first)}
                    }
                });
                let physical = from_strides(&rank, &mut BTreeMap::new());
                if layout == Some("conflict") {
                    assert!(
                        physical
                            .unwrap_err()
                            .to_string()
                            .contains("kv_cache_layout")
                    );
                } else {
                    assert_eq!(physical.unwrap(), layout.and_then(Layouts::named));
                }
            }
        }
    }
}
