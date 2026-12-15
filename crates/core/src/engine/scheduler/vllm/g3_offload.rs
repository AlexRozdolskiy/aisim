// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! G3 writes own G2 source pins; promotions own pending G2 destinations.
//! Request termination detaches from admitted promotions rather than aborting I/O.
use super::host_offload::{MAX_RESTORE_ROUNDS_WITHOUT_PROGRESS, RestoreRounds};
use super::kvcr::planned_meta;
use crate::engine::g3_offload::{Direction, G3Tier, Probe, SharedG3Tier};
use crate::engine::host_offload::{
    ExternalPlan, HostBlockKey, HostBlockMeta, HostTier, Lookup, TransferId,
};
use rustc_hash::FxHashSet;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use uuid::Uuid;

struct G3StagingState {
    owner: Option<Uuid>,
    reservation: TransferId,
}

/// The leading keys G2 held, resident or pending, at a request's latest
/// [`VllmG3OffloadAdapter::stage`]. A blocked queue head stages again on
/// every pass, and staging only notes whether one of these keys is pending,
/// so while G2 is unchanged the next one resumes at the first key G2 lacks.
/// The default is a reading of no keys.
#[derive(Debug, Default, PartialEq)]
pub(super) struct HeldPrefix {
    /// The [`HostTier::lookup_epoch`] the keys were read at.
    epoch: u64,
    /// How many keys were read: a suffix of the request's prompt blocks,
    /// which its length identifies.
    keys_len: usize,
    len: usize,
    /// Whether any of the `len` keys was pending.
    pending: bool,
    /// Refreshing the G2 prefix also clears the cached G3 walk.
    rest: Option<RestWalk>,
}

/// Before the first promotion, staging only counts probes and tracks pending
/// keys. These results hold while the G2 and G3 lookup epochs stay the same.
#[derive(Clone, Copy, Debug, PartialEq)]
struct RestWalk {
    /// The [`G3Tier::probe_epoch`] the keys were probed at.
    epoch: u64,
    /// Index of the first block to promote, or `keys.len()` if there is none.
    resume_at: usize,
    /// G3 probes before promotion, including a final miss.
    probes: u64,
    /// How many of those probes found a pending write.
    pending: u64,
    /// Whether either tier had a pending key, including the G2 prefix.
    deferred: bool,
}

impl RestWalk {
    /// Scan past the G2 prefix without touching LRU or stats.
    fn read(
        tier: &HostTier,
        g3: &G3Tier,
        worker: usize,
        epoch: u64,
        keys: &[HostBlockKey],
        held: &HeldPrefix,
    ) -> Self {
        let mut walk = Self {
            epoch,
            resume_at: keys.len(),
            probes: 0,
            pending: 0,
            deferred: held.pending,
        };
        for (index, &key) in keys.iter().enumerate().skip(held.len) {
            match tier.lookup(key) {
                Lookup::Hit => {}
                Lookup::Pending { .. } => walk.deferred = true,
                Lookup::Miss => match g3.peek(worker, key) {
                    Probe::Resident => {
                        walk.resume_at = index;
                        break;
                    }
                    Probe::Pending => {
                        walk.probes += 1;
                        walk.pending += 1;
                        walk.deferred = true;
                    }
                    Probe::Miss => {
                        walk.probes += 1;
                        break;
                    }
                },
            }
        }
        walk
    }
}

impl HeldPrefix {
    fn read(tier: &HostTier, keys: &[HostBlockKey]) -> Self {
        let mut held = Self {
            epoch: tier.lookup_epoch(),
            keys_len: keys.len(),
            ..Self::default()
        };
        for key in keys {
            match tier.lookup(*key) {
                Lookup::Hit => {}
                Lookup::Pending { .. } => held.pending = true,
                Lookup::Miss => break,
            }
            held.len += 1;
        }
        held
    }

    /// Read `keys` again unless G2 is unchanged since the last reading of
    /// them. Returns how many leading keys G2 holds and whether one of those
    /// is pending.
    pub(super) fn refresh(&mut self, tier: &HostTier, keys: &[HostBlockKey]) -> (usize, bool) {
        if (self.epoch, self.keys_len) != (tier.lookup_epoch(), keys.len()) {
            *self = Self::read(tier, keys);
        }
        debug_assert_eq!(
            *self,
            Self {
                rest: self.rest,
                ..Self::read(tier, keys)
            }
        );
        (self.len, self.pending)
    }
}

/// Stands for no deadline in [`VllmG3OffloadAdapter::deadline`]: a NaN, which
/// no tier time is.
const NO_DEADLINE: u64 = u64::MAX;

/// vLLM's sleep after an engine step that ran no forward
/// (vllm/v1/engine/core.py, `_process_engine_step`). Replay prices other
/// empty steps at zero, since they only poll. A repeated lookup stages
/// restores: at zero, the repeats vLLM runs a sleep apart would all stage
/// theirs at one timestamp.
const EMPTY_STEP_SLEEP_MS: f64 = 1.0;

pub(super) struct VllmG3OffloadAdapter {
    registry: SharedG3Tier,
    worker: usize,
    /// This rank's completion queue; sibling attention-DP ranks submit as
    /// the same worker.
    client: u32,
    stages: BTreeMap<u64, G3StagingState>,
    attempted_at: f64,
    attempted: FxHashSet<(Uuid, HostBlockKey)>,
    pub(super) epoch: u64,
    observed_completion_epoch: u64,
    /// Passes in which this rank scheduled work or emitted output.
    rank_progress: u64,
    /// When the rank's waiting lookups repeat without a completion: one
    /// empty step after a promotion evicted a G2 block that its own
    /// request's lookup had counted. A worker in a pass reads it when the
    /// pass ends, which is vLLM's next step.
    relookup_at: Option<f64>,
    /// Bits of the deadline this rank last read, or [`NO_DEADLINE`].
    deadline: AtomicU64,
    /// The tier's epoch when `deadline` was read.
    deadline_epoch: AtomicU64,
}

impl VllmG3OffloadAdapter {
    pub(super) fn new(registry: SharedG3Tier, worker: usize) -> Self {
        let client = registry.lock().unwrap().new_client();
        Self {
            registry,
            worker,
            client,
            stages: BTreeMap::new(),
            attempted_at: 0.0,
            attempted: FxHashSet::default(),
            epoch: 0,
            observed_completion_epoch: 0,
            rank_progress: 0,
            relookup_at: None,
            deadline: AtomicU64::new(NO_DEADLINE),
            // No tier reaches this epoch, so the first read misses.
            deadline_epoch: AtomicU64::new(u64::MAX),
        }
    }

    /// The rank scheduled work or emitted output: every waiting request's
    /// restore rounds start over.
    pub(super) fn note_rank_progress(&mut self) {
        self.rank_progress += 1;
    }

    /// Hand completed D2H sources to write-through. The G2 tier holds each
    /// completed source pin until this handoff: accepted blocks keep it until
    /// their G3 write completes; blocks G3 declines are released now.
    pub(super) fn store(&mut self, tier: &mut HostTier, keys: &[HostBlockKey], now: f64) {
        let mut registry = self.registry.lock().unwrap();
        let job = registry.submit_as(self.worker, self.client, Direction::Write, keys, now);
        // G3 accepts an ordered subsequence of `keys`, so one pass finds the rest.
        let mut accepted = job
            .map_or(&[][..], |job| registry.job_keys(job))
            .iter()
            .peekable();
        let declined = keys
            .iter()
            .filter(|key| accepted.next_if_eq(key).is_none())
            .copied()
            .collect::<Vec<_>>();
        tier.unpin_external(&declined);
        self.epoch += u64::from(job.is_some());
    }

    /// Promote, as one G2 reservation, the leading `keys` G2 lacks and G3
    /// holds. Return true only when a concrete pending transfer can wake the
    /// lookup.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage(
        &mut self,
        tier: &mut HostTier,
        client: u64,
        owner: Uuid,
        restore: &mut RestoreRounds,
        held: &mut HeldPrefix,
        keys: &[HostBlockKey],
        meta: Option<&[HostBlockMeta]>,
        now: f64,
    ) -> bool {
        if now > self.attempted_at {
            self.attempted_at = now;
            self.attempted.clear();
        }
        held.refresh(tier, keys);
        let mut registry = self.registry.lock().unwrap();
        let epoch = registry.probe_epoch(self.worker);
        let read = || RestWalk::read(tier, &registry, self.worker, epoch, keys, held);
        let walk = match held.rest.filter(|walk| walk.epoch == epoch) {
            Some(walk) => {
                debug_assert_eq!(walk, read());
                walk
            }
            None => {
                let walk = read();
                held.rest = Some(walk);
                walk
            }
        };
        registry.stats.lookup_probes += walk.probes;
        registry.stats.lookup_pending += walk.pending;
        if walk.resume_at == keys.len() {
            return walk.deferred;
        }
        // Re-probe the resident block on every retry. Releasing a G2 pin can
        // make room for it without changing either lookup epoch.
        let (mut plan, mut no_room, mut deferred) = (None::<ExternalPlan>, None, walk.deferred);
        // Like vLLM's tiering manager, which reserves each promoted block with
        // its own `prepare_write([key])`, a promotion protects only the blocks
        // it reserves: it may evict a later G2 hit of this same prefix, which
        // the walk then sees as missing.
        let mut hits = Vec::new();
        for key in keys[walk.resume_at..].iter().copied() {
            match tier.planned_lookup(plan.as_ref(), key) {
                Lookup::Hit if self.relookup_at.is_none() => hits.push(key),
                Lookup::Hit => {}
                Lookup::Pending { .. } => deferred = true,
                Lookup::Miss => match registry.probe(self.worker, key) {
                    Probe::Resident => {
                        // A zero-duration promotion can be evicted by a later
                        // lookup at this same timestamp. Do not re-promote the
                        // same request/key indefinitely while its recoverable
                        // prefix cannot fit. A read-only feasibility check lets
                        // real capacity relief resume promotion immediately.
                        if self.attempted.contains(&(owner, key)) {
                            let prefix = keys
                                .iter()
                                .copied()
                                .take_while(|key| {
                                    !matches!(
                                        tier.planned_lookup(plan.as_ref(), *key),
                                        Lookup::Miss
                                    ) || registry.contains(self.worker, *key)
                                })
                                .collect::<Vec<_>>();
                            let fits = match &plan {
                                Some(plan) => tier.plan_can_reserve_prefix(plan, &prefix),
                                None => tier.can_reserve_external_prefix(&prefix),
                            };
                            if !fits {
                                break;
                            }
                        }
                        let plan = plan.get_or_insert_with(|| tier.plan_external(&[], now));
                        if !tier.plan_reserve(plan, key) {
                            no_room = Some(key);
                            break;
                        }
                    }
                    Probe::Pending => deferred = true,
                    Probe::Miss => break,
                },
            }
        }
        let plan = plan.filter(|plan| !plan.reserved().is_empty());
        // A victim among the G2 hits this lookup counted makes its parked
        // answer stale. Before resume_at no reservation was open, and only
        // resident G2 hits can appear among the plan's victims.
        let stale = self.relookup_at.is_none()
            && plan.as_ref().is_some_and(|plan| {
                !plan.victims().is_empty()
                    && keys[..walk.resume_at]
                        .iter()
                        .chain(&hits)
                        .any(|key| plan.evicts(*key))
            });
        let missing = plan
            .as_ref()
            .map(|plan| plan.reserved().to_vec())
            .unwrap_or_default();
        let reservation = plan.map(|plan| {
            let meta = meta.map(|meta| planned_meta(keys, meta, &missing));
            tier.reserve_planned(client, owner, plan, meta, now)
        });
        if let Some(key) = no_room {
            tier.note_external_capacity_retry(owner, key, now);
        }
        let Some(reservation) = reservation else {
            return deferred;
        };
        let Some(job) =
            registry.submit_as(self.worker, self.client, Direction::Read, &missing, now)
        else {
            tier.cancel_external(reservation);
            return deferred;
        };
        if stale {
            // An earlier promotion's repeat comes first and covers this one.
            self.relookup_at.get_or_insert(now + EMPTY_STEP_SLEEP_MS);
        }
        if restore.record_round(self.rank_progress) {
            registry.stats.bypassed_restores += 1;
            tracing::warn!(
                %owner,
                "G3 restore made no progress in {MAX_RESTORE_ROUNDS_WITHOUT_PROGRESS} rounds; \
                 continuing without further G3 restores"
            );
        }
        self.attempted
            .extend(missing.into_iter().map(|key| (owner, key)));
        self.stages.insert(
            job,
            G3StagingState {
                owner: Some(owner),
                reservation,
            },
        );
        self.epoch += 1;
        true
    }

    pub(super) fn advance_pass_end(&mut self, tier: &mut HostTier, now: f64) -> bool {
        if let Some(at) = &mut self.relookup_at {
            *at = at.min(now);
        }
        self.advance(tier, now)
    }

    /// Clear a pending repeat when the scheduler is already waking waiting
    /// lookups for another reason (such as a G2 completion or cancellation).
    pub(super) fn clear_relookup(&mut self) {
        if self.relookup_at.take().is_some() {
            self.deadline_epoch.store(u64::MAX, Ordering::Release);
        }
    }

    pub(super) fn advance(&mut self, tier: &mut HostTier, now: f64) -> bool {
        let (done, completion_epoch) = {
            let mut registry = self.registry.lock().unwrap();
            let done = registry.take_completed_of(self.worker, self.client, now);
            (done, registry.completion_epoch)
        };
        let progressed = !done.is_empty()
            || completion_epoch != self.observed_completion_epoch
            || self.relookup_at.is_some_and(|at| at <= now);
        if progressed {
            // The scheduler repeats the rank's waiting lookups.
            self.relookup_at = None;
        }
        self.observed_completion_epoch = completion_epoch;
        for completion in done {
            match completion.direction {
                Direction::Write => tier.unpin_external(&completion.keys),
                Direction::Read => {
                    let stage = self
                        .stages
                        .remove(&completion.id)
                        .expect("promotion owns its G2 reservation");
                    tier.complete_external(stage.reservation);
                }
            }
            self.epoch += 1;
        }
        progressed
    }

    /// Forget a requester without aborting admitted cache promotions. Pending
    /// destinations are job-owned and still become resident on completion.
    pub(super) fn release(&mut self, owner: Uuid) -> bool {
        let mut detached = false;
        for stage in self.stages.values_mut() {
            if stage.owner == Some(owner) {
                stage.owner = None;
                detached = true;
            }
        }
        if detached {
            self.epoch += 1;
        }
        detached
    }

    pub(super) fn has_work(&self) -> bool {
        self.registry.read().has_work(self.worker)
    }

    /// Replay asks every idle rank several times per timestamp, so the answer
    /// is kept until the tier is next locked for change or this rank clears
    /// its repeat timer. This rank's own `observed_completion_epoch` and
    /// `relookup_at` otherwise move only in [`Self::stage`] and
    /// [`Self::advance`], which lock the tier.
    pub(super) fn next_deadline(&self) -> Option<f64> {
        let seen = self.deadline_epoch.load(Ordering::Acquire);
        if seen == self.registry.epoch() {
            let bits = self.deadline.load(Ordering::Relaxed);
            let deadline = (bits != NO_DEADLINE).then(|| f64::from_bits(bits));
            debug_assert!({
                let registry = self.registry.read();
                self.registry.epoch() != seen || self.read_deadline(&registry) == deadline
            });
            return deadline;
        }
        // The epoch cannot move while this holds the tier.
        let registry = self.registry.read();
        let deadline = self.read_deadline(&registry);
        self.deadline.store(
            deadline.map_or(NO_DEADLINE, f64::to_bits),
            Ordering::Relaxed,
        );
        self.deadline_epoch
            .store(self.registry.epoch(), Ordering::Release);
        deadline
    }

    fn read_deadline(&self, registry: &G3Tier) -> Option<f64> {
        // A foreign worker may already have consumed the last completion.
        // Retain a dependency notification until this adapter observes it.
        let tier = if registry.completion_epoch != self.observed_completion_epoch {
            Some(registry.current_time_ms())
        } else {
            registry.next_deadline_of(self.client)
        };
        match (tier, self.relookup_at) {
            (Some(tier), Some(relookup)) => Some(tier.min(relookup)),
            (tier, relookup) => tier.or(relookup),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::host_offload::StoreOutcome;
    use crate::engine::host_offload::{C, per_rank};
    use crate::engine::{G3OffloadConfig, G3Scope};

    fn fixture(capacity: usize) -> (VllmG3OffloadAdapter, HostTier, SharedG3Tier) {
        fixture_with_read_bandwidth(capacity, 1.0)
    }

    fn fixture_with_read_bandwidth(
        capacity: usize,
        read_bw: f64,
    ) -> (VllmG3OffloadAdapter, HostTier, SharedG3Tier) {
        let registry = G3Tier::new(
            G3OffloadConfig {
                scope: G3Scope::ClusterShared,
                num_g3_blocks: 8,
                latency_to_first_byte_ms: 0.0,
                read_bandwidth_gbps: read_bw,
                write_bandwidth_gbps: 1.0,
                shared_read_bandwidth_gbps: read_bw,
                shared_write_bandwidth_gbps: 1.0,
            },
            2,
            1_000_000,
        )
        .unwrap();
        let tier = per_rank(capacity, 0.0, 0.0);
        (
            VllmG3OffloadAdapter::new(registry.clone(), 1),
            tier,
            registry,
        )
    }

    fn seed(tier: &mut HostTier, key: HostBlockKey) {
        assert!(matches!(
            tier.prepare_store(C, Uuid::nil(), &[key], None, 0.0),
            StoreOutcome::Prepared { .. }
        ));
        tier.submit_prepared_stores(C, 0.0);
        tier.tick(C, 0.0);
    }

    impl VllmG3OffloadAdapter {
        /// Stage `keys` with a fresh restore budget and no block metadata.
        fn stage_new(
            &mut self,
            tier: &mut HostTier,
            owner: Uuid,
            keys: &[HostBlockKey],
            now: f64,
        ) -> bool {
            let (restore, held) = (&mut Default::default(), &mut Default::default());
            self.stage(tier, C, owner, restore, held, keys, None, now)
        }
    }

    fn seed_secondary(registry: &SharedG3Tier, tier: &mut HostTier, keys: &[HostBlockKey]) -> f64 {
        let now = keys.len() as f64;
        let mut r = registry.lock().unwrap();
        r.submit(0, Direction::Write, keys, 0.0).unwrap();
        r.take_completed(0, now);
        tier.tick(C, now);
        now
    }

    fn lookup_counts(registry: &SharedG3Tier) -> (u64, u64, u64) {
        let stats = &registry.lock().unwrap().stats;
        (stats.lookup_probes, stats.lookup_pending, stats.lookup_hits)
    }

    #[test]
    fn partial_admission_survives_later_miss_and_pending_deduplicates_across_requests() {
        let (mut g3, mut tier, registry) = fixture(2);
        let [x, a, b] = [9, 1, 2].map(HostBlockKey::new);
        seed(&mut tier, x);
        tier.pin_external(&[x]);
        let now = seed_secondary(&registry, &mut tier, &[a, b]);
        let owner = Uuid::from_u128(1);
        assert!(g3.stage_new(&mut tier, owner, &[a, b], now));
        assert!(matches!(tier.lookup(a), Lookup::Pending { .. }));
        assert_eq!(tier.lookup(b), Lookup::Miss);
        assert!(g3.stage_new(&mut tier, Uuid::from_u128(2), &[a, b], now));
        assert!(!g3.release(Uuid::from_u128(2)));
        assert_eq!(registry.lock().unwrap().snapshot().read.submitted_jobs, 1);
        assert!(g3.release(owner));
        g3.advance(&mut tier, now + 1.0);
        assert_eq!(tier.lookup(a), Lookup::Hit);
        assert_eq!(
            registry.lock().unwrap().snapshot().read.completed_bytes,
            1_000_000
        );
        // Completion removes promotion ownership; next lookup may evict A for B.
        assert!(g3.stage_new(&mut tier, owner, &[a, b], now + 1.0));
        assert_eq!(tier.lookup(a), Lookup::Miss);
        g3.advance(&mut tier, now + 2.0);
        assert_eq!(tier.lookup(b), Lookup::Hit);
        tier.unpin_external(&[x]);
        assert!(g3.stage_new(&mut tier, owner, &[a, b], now + 2.0));
        // Releasing X touches it in LRU, so this retry may re-promote both
        // A and B while evicting X. Account for the full merged2MB job.
        g3.advance(&mut tier, now + 4.0);
        assert_eq!(tier.lookup(a), Lookup::Hit);
        assert_eq!(tier.lookup(b), Lookup::Hit);
    }

    #[test]
    fn one_promotion_is_one_reservation_that_may_evict_a_later_prefix_hit() {
        // Like vLLM's per-block `prepare_write([key])`: promoting A evicts H,
        // the least recently used block though a later hit of this prefix;
        // H is then promoted in the same reservation, evicting X.
        let (mut g3, mut tier, registry) = fixture(2);
        let [a, h, x] = [1, 2, 9].map(HostBlockKey::new);
        seed(&mut tier, h);
        seed(&mut tier, x);
        let now = seed_secondary(&registry, &mut tier, &[a, h]);
        g3.advance(&mut tier, now);
        assert!(g3.stage_new(&mut tier, Uuid::nil(), &[a, h], now));
        let Lookup::Pending { transfer_id } = tier.lookup(a) else {
            panic!("A is promoted")
        };
        assert_eq!(tier.lookup(h), Lookup::Pending { transfer_id });
        assert_eq!(tier.lookup(x), Lookup::Miss);
        assert_eq!(g3.stages.len(), 1);
        // H was re-reserved by the same promotion, so no 1 ms repeat is armed.
        assert_eq!(g3.next_deadline(), Some(now + 2.0));
        g3.advance(&mut tier, now + 10.0);
        assert_eq!([tier.lookup(a), tier.lookup(h)], [Lookup::Hit; 2]);
        assert_eq!(
            registry.lock().unwrap().snapshot().read.completed_bytes,
            2_000_000
        );
    }

    #[test]
    fn pending_key_does_not_prevent_same_request_from_promoting_more_keys() {
        let (mut g3, mut tier, registry) = fixture(3);
        let [a, b, c] = [1, 2, 3].map(HostBlockKey::new);
        let now = seed_secondary(&registry, &mut tier, &[a, b, c]);
        assert!(g3.stage_new(&mut tier, Uuid::nil(), &[a], now));
        assert!(g3.stage_new(&mut tier, Uuid::nil(), &[a, b, c], now));
        assert_eq!(g3.stages.len(), 2);
        let stats = registry.lock().unwrap().snapshot();
        assert_eq!(stats.read.submitted_jobs, 2); // [A], then one merged [B,C].
        assert!(g3.release(Uuid::nil()));
        assert!(g3.stages.values().all(|s| s.owner.is_none()));
        g3.advance(&mut tier, now + 3.0);
        assert!(g3.stages.is_empty());
        for key in [a, b, c] {
            assert_eq!(tier.lookup(key), Lookup::Hit);
        }
        assert_eq!(
            registry.lock().unwrap().snapshot().read.completed_bytes,
            3_000_000
        );
    }

    #[test]
    fn a_waiting_request_s_repeated_stage_follows_g2() {
        // A blocked queue head stages on every pass. Each stage still probes
        // G3 for the first block G2 lacks, and must see the blocks G2 gained
        // or lost since the one before.
        let (mut g3, mut tier, registry) = fixture(2);
        let [a, b, x, y] = [1, 2, 8, 9].map(HostBlockKey::new);
        let mut held = HeldPrefix::default();
        let mut stage = |g3: &mut VllmG3OffloadAdapter, tier: &mut HostTier, now: f64| {
            let restore = &mut Default::default();
            g3.stage(tier, C, Uuid::nil(), restore, &mut held, &[a, b], None, now)
        };

        seed(&mut tier, a);
        for probes in 1..=2 {
            assert!(!stage(&mut g3, &mut tier, 0.0));
            // One probe each, for B, which G3 lacks.
            assert_eq!(registry.lock().unwrap().snapshot().lookup_probes, probes);
        }
        // X and Y evict A, which G3 can restore.
        seed(&mut tier, x);
        seed(&mut tier, y);
        let now = seed_secondary(&registry, &mut tier, &[a]);
        for _ in 0..3 {
            // Promote A, then wait for it.
            assert!(stage(&mut g3, &mut tier, now));
        }
        assert_eq!(g3.stages.len(), 1);
        g3.advance(&mut tier, now + 10.0);
        assert_eq!(tier.lookup(a), Lookup::Hit);
        assert!(!stage(&mut g3, &mut tier, now + 10.0));
    }

    #[test]
    fn a_waiting_request_s_repeated_stage_follows_g3() {
        // A request waiting for a sibling's write-through stages on every
        // wake. Each stage counts the probes of a whole walk, and must see
        // the blocks G3 gained or finished writing since the one before.
        let (mut g3, mut tier, registry) = fixture(2);
        let [a, b] = [1, 2].map(HostBlockKey::new);
        let mut held = HeldPrefix::default();
        let mut stage = |g3: &mut VllmG3OffloadAdapter, tier: &mut HostTier, now: f64| {
            let restore = &mut Default::default();
            g3.stage(tier, C, Uuid::nil(), restore, &mut held, &[a, b], None, now)
        };
        let write = |key| {
            let mut r = registry.lock().unwrap();
            r.submit(0, Direction::Write, &[key], 0.0).unwrap()
        };

        write(a);
        for stages in 1..=2 {
            // A is pending and B is missing.
            assert!(stage(&mut g3, &mut tier, 0.0));
            assert_eq!(lookup_counts(&registry), (2 * stages, stages, 0));
        }
        let b_write = write(b);
        assert!(stage(&mut g3, &mut tier, 0.0));
        assert_eq!(lookup_counts(&registry), (6, 4, 0));
        registry.lock().unwrap().cancel(b_write, 0.0);
        assert!(stage(&mut g3, &mut tier, 0.0));
        assert_eq!(lookup_counts(&registry), (8, 5, 0));
        write(b);
        registry.lock().unwrap().take_completed(0, 10.0);
        tier.tick(C, 10.0);
        // Both writes landed: promote A and B.
        assert!(stage(&mut g3, &mut tier, 10.0));
        assert_eq!(lookup_counts(&registry), (10, 5, 2));
        assert_eq!(g3.stages.len(), 1);
    }

    #[test]
    fn a_waiting_request_s_repeated_stage_retries_the_block_g2_has_no_room_for() {
        // H is the G2 prefix. X is a G2 hit between two pending G3 writes,
        // so the walk resumes at index 4 (B) after only two G3 probes.
        let (mut g3, mut tier, registry) = fixture(2);
        let keys = [1, 2, 3, 4, 5].map(HostBlockKey::new);
        let [h, a, x, c, b] = keys;
        seed(&mut tier, h);
        seed(&mut tier, x);
        tier.pin_external(&[h, x]);
        let now = seed_secondary(&registry, &mut tier, &[b]);
        registry
            .lock()
            .unwrap()
            .submit(0, Direction::Write, &[a, c], now)
            .unwrap();
        let mut held = HeldPrefix::default();
        let mut stage = |g3: &mut VllmG3OffloadAdapter, tier: &mut HostTier| {
            let restore = &mut Default::default();
            g3.stage(tier, C, Uuid::nil(), restore, &mut held, &keys, None, now)
        };

        for stages in 1..=2 {
            assert!(stage(&mut g3, &mut tier));
            assert_eq!(lookup_counts(&registry), (3 * stages, 2 * stages, stages));
            assert!(g3.stages.is_empty());
        }
        tier.unpin_external(&[x]);
        assert!(stage(&mut g3, &mut tier));
        assert_eq!(lookup_counts(&registry), (9, 6, 3));
        assert_eq!(g3.stages.len(), 1);
        assert!(matches!(tier.lookup(b), Lookup::Pending { .. }));
        // The resumed walk still counts X for eviction-triggered retries.
        assert_eq!(tier.lookup(x), Lookup::Miss);
        assert_eq!(g3.relookup_at, Some(now + EMPTY_STEP_SLEEP_MS));
    }

    #[test]
    fn ordinary_hit_can_be_evicted_but_h2d_pin_protects_it() {
        for pin in [false, true] {
            let (mut g3, mut tier, registry) = fixture(2);
            let [x, a, b] = [9, 1, 2].map(HostBlockKey::new);
            seed(&mut tier, x);
            seed(&mut tier, a);
            tier.pin_external(&[x]);
            let now = seed_secondary(&registry, &mut tier, &[b]);
            let load = if pin {
                Some(tier.schedule_load(C, Uuid::nil(), &[a], now, now))
            } else {
                None
            };
            assert_eq!(g3.stage_new(&mut tier, Uuid::nil(), &[a, b], now), !pin);
            assert_eq!(tier.lookup(a), if pin { Lookup::Hit } else { Lookup::Miss });
            if let Some(crate::engine::host_offload::LoadOutcome::Queued(id)) = load {
                assert!(tier.cancel_load(C, id, now, now));
                assert!(g3.stage_new(&mut tier, Uuid::nil(), &[a, b], now));
            }
        }
    }

    #[test]
    fn zero_time_repromotion_stops_until_prefix_fits_even_at_the_same_time() {
        let (mut g3, mut tier, registry) = fixture_with_read_bandwidth(2, 0.0);
        let [x, a, b] = [9, 1, 2].map(HostBlockKey::new);
        seed(&mut tier, x);
        tier.pin_external(&[x]);
        let now = seed_secondary(&registry, &mut tier, &[a, b]);
        assert!(g3.stage_new(&mut tier, Uuid::nil(), &[a, b], now));
        g3.advance(&mut tier, now);
        assert!(g3.stage_new(&mut tier, Uuid::nil(), &[a, b], now));
        g3.advance(&mut tier, now);
        assert!(!g3.stage_new(&mut tier, Uuid::nil(), &[a, b], now));
        assert_eq!(tier.lookup(a), Lookup::Miss); // no fabricated prefix hit.
        assert_eq!(registry.lock().unwrap().snapshot().read.completed_jobs, 2);
        tier.unpin_external(&[x]);
        assert!(g3.stage_new(&mut tier, Uuid::nil(), &[a, b], now));
        g3.advance(&mut tier, now);
        assert!(!g3.stage_new(&mut tier, Uuid::nil(), &[a, b], now));
        assert_eq!(tier.lookup(a), Lookup::Hit);
        assert_eq!(tier.lookup(b), Lookup::Hit);
    }

    #[test]
    fn prefix_feasibility_does_not_touch_or_evict_entries() {
        let (_, mut tier, _) = fixture(2);
        let [a, x, b] = [1, 9, 2].map(HostBlockKey::new);
        seed(&mut tier, a);
        seed(&mut tier, x);
        tier.pin_external(&[x]);
        assert!(!tier.can_reserve_external_prefix(&[a, b]));
        tier.unpin_external(&[x]);
        for _ in 0..3 {
            assert!(tier.can_reserve_external_prefix(&[a, b]));
        }
        assert_eq!(tier.lookup(a), Lookup::Hit);
        assert_eq!(tier.lookup(x), Lookup::Hit);
        assert!(matches!(
            tier.reserve_external(C, Uuid::nil(), &[b], None, 0.0),
            StoreOutcome::Prepared { .. }
        ));
        assert_eq!(tier.lookup(a), Lookup::Miss); // still older than X.
        assert_eq!(tier.lookup(x), Lookup::Hit);
    }

    #[test]
    fn true_missing_tail_allows_completed_partial_prefix_without_new_promotion() {
        let (mut g3, mut tier, registry) = fixture(1);
        let [a, missing] = [1, 2].map(HostBlockKey::new);
        let now = seed_secondary(&registry, &mut tier, &[a]);
        assert!(g3.stage_new(&mut tier, Uuid::nil(), &[a, missing], now));
        g3.advance(&mut tier, now + 1.0);
        assert!(!g3.stage_new(&mut tier, Uuid::nil(), &[a, missing], now + 1.0));
        assert_eq!(tier.lookup(a), Lookup::Hit);
        let crate::engine::host_offload::LoadOutcome::Queued(load) =
            tier.schedule_load(C, Uuid::nil(), &[a], now + 1.0, now + 1.0)
        else {
            panic!("the partial prefix must be available to H2D");
        };
        assert!(matches!(
            tier.prepare_store(C, Uuid::nil(), &[missing], None, now + 1.0),
            StoreOutcome::RetryCapacity { .. }
        ));
        assert!(tier.cancel_load(C, load, now + 1.0, now + 1.0));
        assert_eq!(registry.lock().unwrap().snapshot().read.submitted_jobs, 1);
    }

    #[test]
    fn reservation_rollback_preserves_resident_hits_and_foreign_pending_entries() {
        let (_, mut tier, _) = fixture(4);
        let [x, a, b, foreign] = [9, 1, 2, 3].map(HostBlockKey::new);
        seed(&mut tier, x);
        let reserve = |tier: &mut HostTier, owner, key| {
            let StoreOutcome::Prepared { transfer_id, .. } =
                tier.reserve_external(C, owner, &[key], None, 0.0)
            else {
                panic!("free slot")
            };
            transfer_id
        };
        let foreign_id = reserve(&mut tier, Uuid::from_u128(2), foreign);
        let own = [a, b].map(|k| reserve(&mut tier, Uuid::nil(), k));
        // Rollback before a read job is accepted is NOT request termination.
        for id in own {
            tier.cancel_external(id);
        }
        assert_eq!(tier.lookup(x), Lookup::Hit);
        for key in [a, b] {
            assert_eq!(tier.lookup(key), Lookup::Miss);
        }
        assert!(matches!(tier.lookup(foreign), Lookup::Pending { .. }));
        tier.complete_external(foreign_id);
        assert_eq!(tier.lookup(foreign), Lookup::Hit);
    }

    #[test]
    fn resident_hits_are_evictable_and_detached_promotions_still_complete() {
        for finish_before_cancel in [false, true] {
            let (mut g3, mut tier, registry) = fixture(2);
            let a = HostBlockKey::new(1);
            let b = HostBlockKey::new(2);
            let c = HostBlockKey::new(3);
            seed(&mut tier, a);
            registry
                .lock()
                .unwrap()
                .submit(0, Direction::Write, &[b], 0.0)
                .unwrap();
            registry.lock().unwrap().take_completed(0, 1.0);
            tier.tick(C, 1.0);
            let owner = Uuid::from_u128(1);
            assert!(g3.stage_new(&mut tier, owner, &[a, b], 1.0));
            assert!(matches!(tier.lookup(b), Lookup::Pending { .. }));
            assert!(matches!(
                tier.prepare_store(C, Uuid::nil(), &[c], None, 1.0),
                StoreOutcome::Prepared { .. }
            ));
            assert_eq!(tier.lookup(a), Lookup::Miss);
            if finish_before_cancel {
                registry.lock().unwrap().advance(50.0);
            }
            assert!(g3.release(owner));
            assert!(matches!(tier.lookup(b), Lookup::Pending { .. }));
            g3.advance(&mut tier, 50.0);
            assert_eq!(tier.lookup(b), Lookup::Hit);
            assert_eq!(registry.lock().unwrap().snapshot().read.cancelled_jobs, 0);
            assert!(g3.stages.is_empty());
        }
    }

    #[test]
    fn cascade_retains_g2_source_until_g3_completion() {
        let (mut g3, mut tier, _) = fixture(1);
        let a = HostBlockKey::new(1);
        let b = HostBlockKey::new(2);
        tier.hold_completed_sources(C);
        seed(&mut tier, a);
        g3.store(&mut tier, &[a], 0.0);
        assert!(matches!(
            tier.prepare_store(C, Uuid::nil(), &[b], None, 0.0),
            StoreOutcome::RetryCapacity { .. }
        ));
        assert!(g3.advance(&mut tier, 1.0));
        assert!(matches!(
            tier.prepare_store(C, Uuid::nil(), &[b], None, 1.0),
            StoreOutcome::Prepared { .. }
        ));
    }

    #[test]
    fn foreign_completion_retains_a_wakeup_after_its_owner_drains_it() {
        let (mut g3, mut tier, registry) = fixture(2);
        let key = HostBlockKey::new(1);
        registry
            .lock()
            .unwrap()
            .submit(0, Direction::Write, &[key], 0.0)
            .unwrap();
        assert!(g3.stage_new(&mut tier, Uuid::nil(), &[key], 0.0));
        assert!(
            !g3.has_work(),
            "foreign pending writes do not belong to this worker"
        );
        assert_eq!(
            g3.next_deadline(),
            Some(1.0),
            "dependent requests still wake"
        );
        registry.lock().unwrap().take_completed(0, 1.0);
        assert_eq!(g3.next_deadline(), Some(1.0));
        assert!(g3.advance(&mut tier, 1.0));
        assert!(g3.next_deadline().is_none());
        assert!(g3.stage_new(&mut tier, Uuid::nil(), &[key], 1.0));
        assert_eq!(g3.stages.len(), 1);
    }

    #[test]
    fn deadline_polls_leave_the_epoch_alone() {
        let (g3, _, registry) = fixture(2);
        let epoch = registry.epoch();
        assert!(g3.next_deadline().is_none() && !g3.has_work());
        assert!(g3.next_deadline().is_none());
        assert_eq!(registry.epoch(), epoch, "queries keep every kept deadline");
    }

    #[test]
    fn a_second_evicting_promotion_keeps_the_first_repeat() {
        // A block takes 10 s to read, so no completion comes first.
        let (mut g3, mut tier, registry) = fixture_with_read_bandwidth(2, 1e-4);
        let [x, y, a, b] = [8, 9, 1, 2].map(HostBlockKey::new);
        seed(&mut tier, x);
        seed(&mut tier, y);
        let now = seed_secondary(&registry, &mut tier, &[a, b]);
        g3.advance(&mut tier, now);
        // Each promotion evicts the block in front of it in its own prefix.
        assert!(g3.stage_new(&mut tier, Uuid::from_u128(1), &[x, a], now));
        assert_eq!(tier.lookup(x), Lookup::Miss);
        assert_eq!(g3.next_deadline(), Some(now + 1.0));
        assert!(g3.stage_new(&mut tier, Uuid::from_u128(2), &[y, b], now + 0.5));
        assert_eq!(tier.lookup(y), Lookup::Miss);
        assert_eq!(g3.next_deadline(), Some(now + 1.0));
        assert!(
            g3.advance(&mut tier, now + 1.0),
            "the waiting lookups repeat"
        );
        assert!(g3.next_deadline().is_some_and(|read| read > now + 1.0));
    }

    #[test]
    fn a_promotion_that_evicts_another_prefix_repeats_no_lookup() {
        let (mut g3, mut tier, registry) = fixture_with_read_bandwidth(2, 1e-4);
        let [x, y, a] = [8, 9, 1].map(HostBlockKey::new);
        seed(&mut tier, x);
        seed(&mut tier, y);
        let now = seed_secondary(&registry, &mut tier, &[a]);
        g3.advance(&mut tier, now);
        assert!(g3.stage_new(&mut tier, Uuid::from_u128(1), &[a], now));
        assert_eq!(tier.lookup(x), Lookup::Miss);
        // Only the read is left to wait for.
        assert!(g3.next_deadline().is_some_and(|read| read > now + 1.0));
    }

    #[test]
    fn a_promotion_evicting_a_mid_walk_hit_arms_a_repeat() {
        // One free slot absorbs A. The walk counts H as a G2 hit after
        // reserving A, then evicts H to promote B.
        let (mut g3, mut tier, registry) = fixture_with_read_bandwidth(2, 1e-4);
        let [a, h, b] = [1, 2, 3].map(HostBlockKey::new);
        seed(&mut tier, h);
        let now = seed_secondary(&registry, &mut tier, &[a, b]);
        g3.advance(&mut tier, now);
        assert!(g3.stage_new(&mut tier, Uuid::from_u128(1), &[a, h, b], now));
        assert_eq!(tier.lookup(h), Lookup::Miss);
        assert_eq!(g3.next_deadline(), Some(now + 1.0));
    }

    #[test]
    fn evicting_an_unwalked_or_pending_tail_repeats_no_lookup() {
        // Case 1: promoting A evicts H, which the walk then sees as Probe::Miss.
        let (mut g3, mut tier, registry) = fixture_with_read_bandwidth(2, 1e-4);
        let [a, h, x] = [1, 2, 9].map(HostBlockKey::new);
        seed(&mut tier, h);
        seed(&mut tier, x);
        let now = seed_secondary(&registry, &mut tier, &[a]);
        g3.advance(&mut tier, now);
        assert!(g3.stage_new(&mut tier, Uuid::from_u128(1), &[a, h], now));
        assert_eq!(tier.lookup(h), Lookup::Miss);
        assert!(g3.next_deadline().is_some_and(|read| read > now + 1.0));

        // Case 2: promoting A fills G2 and evicts H; H then hits no_room.
        let (mut g3, mut tier, registry) = fixture_with_read_bandwidth(1, 1e-4);
        seed(&mut tier, h);
        let now = seed_secondary(&registry, &mut tier, &[a, h]);
        g3.advance(&mut tier, now);
        assert!(g3.stage_new(&mut tier, Uuid::from_u128(2), &[a, h], now));
        assert_eq!(tier.lookup(h), Lookup::Miss);
        assert!(g3.next_deadline().is_some_and(|read| read > now + 1.0));

        // Case 3: promoting A evicts P, which a sibling rank is writing to G3
        // (`Probe::Pending`). P was never counted as a G2 hit.
        let (mut g3, mut tier, registry) = fixture_with_read_bandwidth(2, 1e-4);
        let [p, q, r] = [3, 4, 5].map(HostBlockKey::new);
        seed(&mut tier, p);
        seed(&mut tier, x);
        let now = seed_secondary(&registry, &mut tier, &[a]);
        g3.advance(&mut tier, now);
        // Submit 3 write blocks (3 ms at 1 GB/s) so the write deadline stays
        // past `now + 1.0` and cannot mask a spurious 1 ms repeat timer.
        registry
            .lock()
            .unwrap()
            .submit(0, Direction::Write, &[p, q, r], now)
            .unwrap();
        assert!(g3.stage_new(&mut tier, Uuid::from_u128(3), &[a, p], now));
        assert_eq!(tier.lookup(p), Lookup::Miss);
        assert_eq!(g3.relookup_at, None);
        assert_eq!(g3.next_deadline(), Some(now + 3.0));
    }

    #[test]
    fn clear_relookup_and_advance_pass_end_manage_the_repeat_timer() {
        let (mut g3, mut tier, registry) = fixture_with_read_bandwidth(2, 1e-4);
        let [x, y, a, b] = [8, 9, 1, 2].map(HostBlockKey::new);
        seed(&mut tier, x);
        seed(&mut tier, y);
        let now = seed_secondary(&registry, &mut tier, &[a, b]);
        g3.advance(&mut tier, now);

        // Clearing invalidates the cached 1 ms repeat without firing at `now + 1`.
        assert!(g3.stage_new(&mut tier, Uuid::from_u128(1), &[x, a], now));
        assert_eq!(g3.next_deadline(), Some(now + 1.0));
        g3.clear_relookup();
        assert!(g3.next_deadline().is_some_and(|read| read > now + 1.0));
        assert!(!g3.advance(&mut tier, now + 1.0));

        // A forward pass ending before 1 ms fires and clears the repeat timer.
        assert!(g3.stage_new(&mut tier, Uuid::from_u128(2), &[y, b], now + 1.0));
        assert_eq!(g3.next_deadline(), Some(now + 2.0));
        assert!(g3.advance_pass_end(&mut tier, now + 1.5));
        assert!(g3.next_deadline().is_some_and(|read| read > now + 2.0));
        assert!(!g3.advance_pass_end(&mut tier, now + 1.6));
        assert!(!g3.advance(&mut tier, now + 2.0));
    }

    #[test]
    fn owner_delivery_wakes_even_after_observing_a_future_foreign_epoch() {
        let (mut g3, mut tier, registry) = fixture(2);
        let key = HostBlockKey::new(1);
        registry
            .lock()
            .unwrap()
            .submit(0, Direction::Write, &[key], 0.0)
            .unwrap();
        registry.lock().unwrap().take_completed(0, 1.0);
        g3.advance(&mut tier, 1.0);
        assert!(g3.stage_new(&mut tier, Uuid::nil(), &[key], 1.0));
        registry.lock().unwrap().advance(50.0);
        assert!(g3.advance(&mut tier, 1.0));
        assert!(matches!(tier.lookup(key), Lookup::Pending { .. }));
        assert!(g3.advance(&mut tier, 2.0));
        assert_eq!(tier.lookup(key), Lookup::Hit);
    }

    #[test]
    fn declined_store_source_reenters_lru_after_same_tick_loads() {
        // Native vLLM keeps a completed CPU store pinned until its secondary
        // job completes, even when the file already exists; it then becomes
        // newest in LRU, after the H2D sources released in the same step.
        let (mut g3, mut tier, registry) = fixture(4);
        let [a0, a1, a2, b, c] = [1, 2, 3, 4, 5].map(HostBlockKey::new);
        for key in [a0, a1, a2] {
            seed(&mut tier, key);
        }
        seed_secondary(&registry, &mut tier, &[b]);
        tier.hold_completed_sources(C);
        let load = tier.schedule_load(C, Uuid::nil(), &[a0, a1, a2], 1.0, 1.0);
        assert!(matches!(
            load,
            crate::engine::host_offload::LoadOutcome::Queued(_)
        ));
        tier.prepare_store(C, Uuid::nil(), &[b], None, 1.0);
        tier.submit_prepared_stores(C, 1.0);
        // Zero-bandwidth lanes: the H2D and the held D2H finish together.
        let (completed, _) = tier.tick(C, 1.0);
        assert_eq!(completed.len(), 2);
        assert_eq!(tier.pins(b), 1, "held until the G3 handoff");
        g3.store(&mut tier, &[b], 1.0);
        assert_eq!(tier.pins(b), 0, "G3 already holds B and declines it");
        tier.prepare_store(C, Uuid::nil(), &[c], None, 1.0);
        assert_eq!(
            tier.lookup(a0),
            Lookup::Miss,
            "the oldest H2D source is the victim"
        );
        assert!(tier.is_resident(b));
    }

    #[test]
    fn restore_bypass_counts_rounds_while_the_rank_makes_no_progress() {
        // G2 holds one block, so promoting A and B evicts the other each round.
        let (mut g3, mut tier, registry) = fixture(1);
        let [a, b] = [1, 2].map(HostBlockKey::new);
        let mut now = seed_secondary(&registry, &mut tier, &[a, b]);
        let (mut restore, mut held) = (RestoreRounds::default(), HeldPrefix::default());
        let mut stage =
            |g3: &mut VllmG3OffloadAdapter, tier: &mut HostTier, restore: &mut _, now| {
                g3.stage(tier, C, Uuid::nil(), restore, &mut held, &[a, b], None, now)
            };
        // Rank progress before round 10 starts the count over.
        let rounds = 10 + MAX_RESTORE_ROUNDS_WITHOUT_PROGRESS;
        for round in 0..rounds {
            assert!(!restore.bypassed(), "round {round}");
            if round == 10 {
                g3.note_rank_progress();
            }
            assert!(stage(&mut g3, &mut tier, &mut restore, now));
            if round == 0 {
                // Waiting on the pending promotion is not another round.
                assert!(stage(&mut g3, &mut tier, &mut restore, now));
                assert_eq!(restore.rounds_without_progress, 1);
            }
            now += 1.0;
            g3.advance(&mut tier, now);
        }
        assert!(restore.bypassed());
        let stats = registry.lock().unwrap().snapshot();
        assert_eq!(
            (stats.bypassed_restores, stats.read.submitted_jobs),
            (1, rounds as u64)
        );
        restore.reset();
        assert!(!restore.bypassed());
    }
}
