// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// TensorRT-LLM KVCM V2 rules adapted from:
// https://github.com/NVIDIA/TensorRT-LLM/tree/4b604a2ad76358492413c6e04c6cb436a5d03d79/tensorrt_llm/_torch/pyexecutor/kv_cache
// See THIRD_PARTY_NOTICES.md.

//! TensorRT-LLM KVCM V2-specific admission and snapshot rules.

use rustc_hash::FxHashMap;
use uuid::Uuid;

use super::g1_manager::DecodeBlockReservation;
use crate::engine::{SparseKvOffloadConfig, SpecStateMode, TrtllmHybridSnapshotConfig};

pub(crate) fn intermediate_scratch_slots(
    mode: SpecStateMode,
    nextn: Option<usize>,
) -> Option<usize> {
    match (mode, nextn) {
        (SpecStateMode::IntermediatePromotion, Some(n)) if n > 0 => n.checked_add(1),
        _ => Some(0),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admission {
    Admit,
    Wait,
    Reject,
}

struct Lease {
    history: usize,
    slots: usize,
    arena: Option<DecodeBlockReservation>,
    restored: Option<u64>,
}

#[derive(Clone, Copy)]
struct Snapshot {
    last_used: u64,
    pins: usize,
}

pub(crate) struct TrtllmKvcmV2 {
    gpu_blocks: usize,
    state_slots: Option<usize>,
    scratch_slots: usize,
    sparse: Option<SparseKvOffloadConfig>,
    leases: FxHashMap<Uuid, Lease>,
    snapshots: FxHashMap<u64, Snapshot>,
    clock: u64,
}

impl TrtllmKvcmV2 {
    pub(crate) fn new(
        gpu_blocks: usize,
        state_slots: Option<usize>,
        scratch_slots: usize,
        sparse: Option<SparseKvOffloadConfig>,
    ) -> Self {
        Self {
            gpu_blocks,
            state_slots,
            scratch_slots,
            sparse,
            leases: FxHashMap::default(),
            snapshots: FxHashMap::default(),
            clock: 0,
        }
    }

    fn leased_slots(&self) -> usize {
        self.leases.values().map(|lease| lease.slots).sum()
    }

    pub(crate) fn active_host_history_blocks(&self) -> usize {
        self.leases.values().map(|lease| lease.history).sum()
    }

    pub(crate) fn has_state_pool(&self) -> bool {
        self.state_slots.is_some()
    }

    pub(crate) fn active_arena_blocks(&self) -> usize {
        self.sparse.as_ref().map_or(0, |sparse| {
            self.leases
                .len()
                .saturating_mul(sparse.arena_blocks_per_request)
        })
    }

    pub(crate) fn admission(
        &self,
        id: Uuid,
        completion_blocks: usize,
        committed_token_blocks: usize,
    ) -> Admission {
        if self.leases.contains_key(&id) {
            return Admission::Admit;
        }
        let arena = self
            .sparse
            .as_ref()
            .map_or(0, |s| s.arena_blocks_per_request);
        let needed_gpu = completion_blocks.saturating_add(arena);
        let slots = self
            .state_slots
            .map_or(0, |_| 1usize.saturating_add(self.scratch_slots));
        if needed_gpu > self.gpu_blocks
            || self.state_slots.is_some_and(|capacity| slots > capacity)
            || self
                .sparse
                .as_ref()
                .is_some_and(|s| completion_blocks > s.host_history_blocks)
        {
            return Admission::Reject;
        }
        if committed_token_blocks
            .saturating_add(self.active_arena_blocks())
            .saturating_add(needed_gpu)
            > self.gpu_blocks
            || self.sparse.as_ref().is_some_and(|s| {
                self.active_host_history_blocks()
                    .saturating_add(completion_blocks)
                    > s.host_history_blocks
            })
            || self.state_slots.is_some_and(|capacity| {
                self.leased_slots()
                    .saturating_add(self.snapshots.values().filter(|s| s.pins > 0).count())
                    .saturating_add(slots)
                    > capacity
            })
        {
            return Admission::Wait;
        }
        Admission::Admit
    }

    pub(crate) fn reserve(
        &mut self,
        id: Uuid,
        completion_blocks: usize,
        committed_token_blocks: usize,
    ) -> Admission {
        let decision = self.admission(id, completion_blocks, committed_token_blocks);
        if decision != Admission::Admit || self.leases.contains_key(&id) {
            return decision;
        }
        let slots = self.state_slots.map_or(0, |_| 1 + self.scratch_slots);
        self.evict_to_fit(slots);
        self.leases.insert(
            id,
            Lease {
                history: if self.sparse.is_some() {
                    completion_blocks
                } else {
                    0
                },
                slots,
                arena: None,
                restored: None,
            },
        );
        Admission::Admit
    }

    pub(crate) fn missing_arena_blocks(&self, id: Uuid) -> usize {
        self.leases
            .get(&id)
            .filter(|lease| lease.arena.is_none())
            .map_or(0, |_| {
                self.sparse
                    .as_ref()
                    .map_or(0, |sparse| sparse.arena_blocks_per_request)
            })
    }

    pub(crate) fn has_lease(&self, id: Uuid) -> bool {
        self.leases.contains_key(&id)
    }

    pub(crate) fn mark_restored(&mut self, id: Uuid, hash: u64) {
        self.leases
            .get_mut(&id)
            .expect("restored state has a lease")
            .restored = Some(hash);
        self.cache_snapshot(hash);
    }

    pub(crate) fn restored_snapshot(&self, id: Uuid) -> Option<u64> {
        self.leases.get(&id).and_then(|lease| lease.restored)
    }

    pub(crate) fn has_snapshot(&self, hash: u64) -> bool {
        self.snapshots.contains_key(&hash)
    }

    pub(crate) fn attach_arena(&mut self, id: Uuid, arena: DecodeBlockReservation) {
        let lease = self.leases.get_mut(&id).expect("arena owner has a lease");
        assert!(lease.arena.replace(arena).is_none());
    }

    pub(crate) fn release(&mut self, id: Uuid) -> Option<DecodeBlockReservation> {
        self.leases.remove(&id).and_then(|lease| lease.arena)
    }

    fn evict_to_fit(&mut self, needed: usize) {
        let Some(capacity) = self.state_slots else {
            return;
        };
        while self
            .leased_slots()
            .saturating_add(self.snapshots.len())
            .saturating_add(needed)
            > capacity
        {
            let victim = self
                .snapshots
                .iter()
                .filter(|(_, snapshot)| snapshot.pins == 0)
                .min_by_key(|(hash, snapshot)| (snapshot.last_used, **hash))
                .map(|(&hash, _)| hash);
            let Some(victim) = victim else { break };
            self.snapshots.remove(&victim);
        }
    }

    pub(crate) fn cache_snapshot(&mut self, hash: u64) -> bool {
        if self.state_slots.is_none() {
            return false;
        }
        self.clock = self.clock.saturating_add(1);
        if let Some(snapshot) = self.snapshots.get_mut(&hash) {
            snapshot.last_used = self.clock;
            return true;
        }
        self.evict_to_fit(1);
        if self.leased_slots().saturating_add(self.snapshots.len()) >= self.state_slots.unwrap() {
            return false;
        }
        self.snapshots.insert(
            hash,
            Snapshot {
                last_used: self.clock,
                pins: 0,
            },
        );
        true
    }

    pub(crate) fn deepest_snapshot(&mut self, candidates: &[(usize, u64)], limit: usize) -> usize {
        let Some((position, hash)) = candidates
            .iter()
            .filter(|(position, hash)| *position <= limit && self.snapshots.contains_key(hash))
            .max_by_key(|(position, _)| position)
            .copied()
        else {
            return 0;
        };
        self.clock = self.clock.saturating_add(1);
        self.snapshots.get_mut(&hash).unwrap().last_used = self.clock;
        position
    }

    pub(crate) fn peek_deepest_snapshot(&self, candidates: &[(usize, u64)], limit: usize) -> usize {
        candidates
            .iter()
            .filter(|(position, hash)| *position <= limit && self.snapshots.contains_key(hash))
            .map(|(position, _)| *position)
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn pin_snapshot(&mut self, hash: u64) -> bool {
        if let Some(snapshot) = self.snapshots.get_mut(&hash) {
            snapshot.pins += 1;
            true
        } else {
            false
        }
    }

    pub(crate) fn unpin_snapshot(&mut self, hash: u64) {
        if let Some(snapshot) = self.snapshots.get_mut(&hash) {
            snapshot.pins = snapshot.pins.saturating_sub(1);
        }
    }
}

pub(crate) fn force_chunk(
    config: &TrtllmHybridSnapshotConfig,
    start: usize,
    desired: usize,
    junction: Option<usize>,
) -> usize {
    if !config.force_chunk_at_snapshots {
        return desired;
    }
    let end = start.saturating_add(desired);
    let periodic = config.periodic_snapshot_interval.and_then(|interval| {
        (interval > 0)
            .then(|| start.checked_add(interval - start % interval))
            .flatten()
    });
    let branch = config.enable_branch_snapshot.then_some(junction).flatten();
    periodic
        .into_iter()
        .chain(branch)
        .filter(|&point| start < point && point < end)
        .min()
        .map_or(desired, |point| point - start)
}

pub(crate) fn rewind_position(
    computed: usize,
    is_recompute: bool,
    speculative: bool,
    mode: SpecStateMode,
) -> usize {
    if is_recompute && speculative && mode == SpecStateMode::IntermediatePromotion {
        0
    } else {
        computed
    }
}

// TODO(trtllm-tolist-fix): only applies to pre-fix 1.4.0rc7 masked MoE (counts.tolist() D2H sync at >128
// prefill tokens); retire or gate off once TRT-LLM merges fused variable-M NVFP4 MoE.
pub(crate) fn prefill_eager_sync_overhead_ms(
    config: Option<&TrtllmHybridSnapshotConfig>,
    has_large_prefill: bool,
) -> f64 {
    if has_large_prefill {
        config.map_or(0.0, |config| config.prefill_eager_sync_overhead_ms)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sparse(host: usize, arena: usize) -> SparseKvOffloadConfig {
        SparseKvOffloadConfig {
            host_history_blocks: host,
            arena_blocks_per_request: arena,
        }
    }

    #[test]
    fn independent_slots_scratch_and_sparse_leases_release() {
        let mut pool = TrtllmKvcmV2::new(32, Some(6), 2, Some(sparse(10, 3)));
        let a = Uuid::from_u128(1);
        let b = Uuid::from_u128(2);
        assert_eq!(pool.reserve(a, 6, 0), Admission::Admit);
        assert_eq!(pool.active_arena_blocks(), 3);
        assert_eq!(pool.active_host_history_blocks(), 6);
        assert_eq!(pool.admission(b, 11, 6), Admission::Reject);
        assert_eq!(pool.admission(b, 5, 6), Admission::Wait);
        drop(pool.release(a));
        assert_eq!(pool.active_host_history_blocks(), 0);
        assert_eq!(pool.active_arena_blocks(), 0);
        assert_eq!(pool.reserve(b, 5, 0), Admission::Admit);
        assert_eq!(pool.reserve(a, 5, 5), Admission::Admit);
        assert_eq!(pool.admission(Uuid::from_u128(3), 1, 10), Admission::Wait);
    }

    #[test]
    fn snapshots_are_lru_and_pins_prevent_eviction() {
        let mut pool = TrtllmKvcmV2::new(32, Some(3), 0, None);
        assert!(pool.cache_snapshot(1));
        assert!(pool.cache_snapshot(2));
        assert_eq!(pool.deepest_snapshot(&[(4, 1), (8, 2)], 8), 8);
        assert!(pool.pin_snapshot(1));
        assert!(pool.cache_snapshot(3));
        assert!(pool.cache_snapshot(4));
        assert_eq!(
            pool.deepest_snapshot(&[(4, 1), (8, 2), (12, 3), (16, 4)], 16),
            16
        );
        assert_eq!(pool.deepest_snapshot(&[(4, 1), (8, 2)], 8), 4);
        assert_eq!(pool.reserve(Uuid::from_u128(9), 1, 0), Admission::Admit);
        pool.unpin_snapshot(1);
    }

    #[test]
    fn boundary_and_rewind_rules() {
        let config = TrtllmHybridSnapshotConfig {
            periodic_snapshot_interval: Some(8),
            ..Default::default()
        };
        assert_eq!(force_chunk(&config, 2, 20, Some(6)), 4);
        assert_eq!(force_chunk(&config, 8, 16, Some(30)), 8);
        assert_eq!(force_chunk(&config, 8, 8, None), 8);
        assert_eq!(
            rewind_position(12, true, true, SpecStateMode::IntermediatePromotion),
            0
        );
        assert_eq!(
            rewind_position(12, true, true, SpecStateMode::StateReplay),
            12
        );
        assert_eq!(
            rewind_position(12, false, true, SpecStateMode::IntermediatePromotion),
            12
        );
    }
}
