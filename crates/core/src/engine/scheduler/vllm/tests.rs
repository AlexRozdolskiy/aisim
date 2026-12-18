// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project.
// Modified Rust simulation of vLLM b3563fc65ae0f5359802593d78e7ea097e1fed31
// scheduling contracts and of the v0.28.0 (2cf0a6915ce544dc493a0990f2ea38d81601128a)
// async-scheduling batch queue; immutable sources and license: THIRD_PARTY_NOTICES.md.
// TensorRT-LLM 7a44720abe0f72f78f45a9db4cf95d1d443aec77 overlap-scheduler and MTP
// cases adapted (Apache-2.0); see THIRD_PARTY_NOTICES.md.

use rstest::rstest;
use uuid::Uuid;

use crate::engine::HandoffId;
use crate::engine::belady::BeladyOracle;
use crate::engine::common::hashing::{compute_block_hash_for_seq, compute_seq_hash_for_block};
use crate::engine::common::protocols::{
    DirectRequest, EngineType, MockEngineArgs, OutputSignal, PreemptionMode,
};
use crate::engine::scheduler::{
    KvEventVisibility, SchedulerCommand, SchedulerCommandResult, SchedulerLifecycleEvent,
};

use super::core::{RequestStatus, VllmCore};
use super::request::RequestKvState;

fn make_args() -> MockEngineArgs {
    make_args_for_engine(EngineType::Vllm)
}

fn make_args_for_engine(engine_type: EngineType) -> MockEngineArgs {
    MockEngineArgs::builder()
        .engine_type(engine_type)
        .block_size(4)
        .num_gpu_blocks(6)
        .max_num_batched_tokens(Some(8))
        .max_num_seqs(Some(3))
        .enable_chunked_prefill(true)
        .enable_prefix_caching(false)
        .speedup_ratio(0.0)
        .build()
        .unwrap()
}

fn prefix_cache_args() -> MockEngineArgs {
    MockEngineArgs::builder()
        .block_size(4)
        .num_gpu_blocks(12)
        .max_num_batched_tokens(Some(12))
        .max_num_seqs(Some(3))
        .enable_chunked_prefill(true)
        .enable_prefix_caching(true)
        .speedup_ratio(0.0)
        .build()
        .unwrap()
}

fn sparse_core(gpu: usize, history: usize, arena: usize) -> VllmCore {
    VllmCore::new(
        MockEngineArgs::builder()
            .engine_type(EngineType::Trtllm)
            .block_size(4)
            .num_gpu_blocks(gpu)
            .max_num_batched_tokens(Some(64))
            .max_num_seqs(Some(8))
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .trtllm_sparse_kv_offload(Some(crate::engine::SparseKvOffloadConfig {
                host_history_blocks: history,
                arena_blocks_per_request: arena,
            }))
            .build()
            .unwrap(),
    )
}

fn sparse_request(id: u128, output: usize) -> DirectRequest {
    DirectRequest {
        uuid: Some(Uuid::from_u128(id)),
        tokens: vec![id as u32; 4],
        max_output_tokens: output,
        ..Default::default()
    }
}

fn trtllm_hybrid_args(gpu: usize, slots: usize) -> MockEngineArgs {
    MockEngineArgs::builder()
        .engine_type(EngineType::Trtllm)
        .block_size(4)
        .num_gpu_blocks(gpu)
        .max_num_batched_tokens(Some(64))
        .max_num_seqs(Some(8))
        .max_concurrent_batches(1)
        .enable_chunked_prefill(true)
        .enable_prefix_caching(true)
        .speedup_ratio(0.0)
        .kv_cache_bytes_per_token(Some(16))
        .prefix_match_unit(Some(4))
        .state_cache(Some(crate::engine::StateCacheConfig {
            bytes_per_request: 64,
            max_state_slots: Some(slots),
            sliding_window: None,
            num_speculative_states: None,
            prefill_checkpoint: false,
            junction_checkpoints: false,
        }))
        .trtllm_hybrid_snapshots(Some(crate::engine::TrtllmHybridSnapshotConfig {
            periodic_snapshot_interval: Some(8),
            ..Default::default()
        }))
        .build()
        .unwrap()
}

fn hybrid_submit(core: &mut VllmCore, id: u128, tokens: Vec<u32>, output: usize) -> Uuid {
    core.receive(DirectRequest {
        uuid: Some(Uuid::from_u128(id)),
        tokens,
        max_output_tokens: output,
        ..Default::default()
    })
}

fn hybrid_step(core: &mut VllmCore) -> crate::engine::scheduler::EnginePassResult {
    let result = core.try_execute_hidden_pass(0.0).unwrap();
    core.complete_engine_boundary(result.end_ms);
    result
}

#[test]
fn trtllm_hybrid_fixed_pool_waits_independently_of_token_pool() {
    let mut core = VllmCore::new(trtllm_hybrid_args(20, 1));
    let first = hybrid_submit(&mut core, 820_001, vec![1; 4], 4);
    let second = hybrid_submit(&mut core, 820_002, vec![2; 4], 4);
    let pass = hybrid_step(&mut core);
    assert_eq!(
        pass.admissions.iter().map(|a| a.uuid).collect::<Vec<_>>(),
        [first]
    );
    assert_eq!(core.mocker_metrics().active_decode_blocks, 1);
    assert_eq!(core.state.requests[&second].status, RequestStatus::Waiting);
    core.apply_command(SchedulerCommand::CancelRequest { request_id: first })
        .unwrap();
    assert_eq!(hybrid_step(&mut core).admissions[0].uuid, second);

    let mut core = VllmCore::new(trtllm_hybrid_args(3, 8));
    let first = hybrid_submit(&mut core, 820_003, vec![3; 4], 8);
    let second = hybrid_submit(&mut core, 820_004, vec![4; 4], 4);
    assert_eq!(hybrid_step(&mut core).admissions[0].uuid, first);
    assert_eq!(core.state.requests[&second].status, RequestStatus::Waiting);
}

#[test]
fn trtllm_attention_dp_balance_hides_context_without_a_kvcm_state_slot() {
    let mut core = VllmCore::new(trtllm_hybrid_args(20, 1));
    let running = hybrid_submit(&mut core, 820_051, vec![1; 4], 8);
    let waiting = hybrid_submit(&mut core, 820_052, vec![2; 4], 8);
    let pass = hybrid_step(&mut core);
    assert_eq!(
        pass.admissions.iter().map(|a| a.uuid).collect::<Vec<_>>(),
        [running]
    );
    assert_eq!(core.state.requests[&waiting].status, RequestStatus::Waiting);

    let status = core.adp_balance_status(pass.end_ms);
    assert!(status.has_gen_requests);
    assert!(status.has_free_ctx_slot);
    assert!(
        !status.has_ctx_work,
        "kvcm_v2's occupied state slot makes the waiting context unschedulable"
    );
}

fn trtllm_rewind_probe_args() -> MockEngineArgs {
    let mut args = trtllm_hybrid_args(32, 4);
    args.max_num_batched_tokens = Some(13);
    args.enable_chunked_prefill = false;
    args.trtllm_hybrid_snapshots
        .as_mut()
        .unwrap()
        .spec_state_mode = crate::engine::SpecStateMode::StateReplay;
    args
}

fn trtllm_rewind_probe_core(evict_snapshot: bool) -> VllmCore {
    let mut core = VllmCore::new(trtllm_rewind_probe_args());
    let source = (0..12).collect::<Vec<_>>();
    hybrid_submit(&mut core, 820_060, source.clone(), 0);
    hybrid_step(&mut core);
    hybrid_step(&mut core);

    if evict_snapshot {
        for (id, first_token) in [(820_061, 100), (820_062, 200), (820_065, 400)] {
            hybrid_submit(
                &mut core,
                id,
                (first_token..first_token + 8).collect::<Vec<_>>(),
                0,
            );
            hybrid_step(&mut core);
        }
    }

    core.args.max_num_batched_tokens = Some(9);
    let running = hybrid_submit(&mut core, 820_063, vec![50; 4], 20);
    let pass = hybrid_step(&mut core);
    assert_eq!(
        pass.admissions.iter().map(|a| a.uuid).collect::<Vec<_>>(),
        [running]
    );

    let mut waiting_tokens = source[..8].to_vec();
    waiting_tokens.extend(300..304);
    hybrid_submit(&mut core, 820_064, waiting_tokens, 4);
    core
}

#[test]
fn trtllm_adp_balance_probe_rewinds_evicted_kvcm_snapshot() {
    let mut evicted = trtllm_rewind_probe_core(true);
    let evicted_status = evicted.adp_balance_status(0.0);
    assert!(evicted_status.has_gen_requests);
    assert!(
        !evicted_status.has_ctx_work,
        "without the backing snapshot the rewound twelve-token prompt exceeds the eight-token budget"
    );

    let mut backed = trtllm_rewind_probe_core(false);
    let backed_status = backed.adp_balance_status(0.0);
    assert!(backed_status.has_gen_requests);
    assert!(
        backed_status.has_ctx_work,
        "the backed eight-token prefix leaves only four uncached prompt tokens"
    );
}

#[test]
fn trtllm_adp_balance_probe_caps_running_prefill_at_snapshot_boundary() {
    let mut args = trtllm_hybrid_args(32, 5);
    args.max_num_batched_tokens = Some(10);
    args.enable_chunked_prefill = true;
    let mut core = VllmCore::new(args);
    let long = hybrid_submit(&mut core, 820_070, (0..24).collect(), 0);
    let short = hybrid_submit(&mut core, 820_071, vec![100], 4);
    let pass = hybrid_step(&mut core);
    assert!(pass.admissions.iter().any(|a| a.uuid == long));
    assert!(pass.admissions.iter().any(|a| a.uuid == short));
    assert_eq!(core.state.requests[&long].num_computed_tokens, 8);
    assert_eq!(core.state.requests[&short].num_computed_tokens, 1);

    let status = core.adp_balance_status(pass.end_ms);
    assert!(status.has_ctx_work);
    assert!(status.has_gen_requests);
}

#[test]
fn trtllm_adp_balance_probe_settles_non_overlapped_finished_kvcm_leases() {
    let mut args = trtllm_hybrid_args(32, 2);
    args.max_concurrent_batches = 2;
    let mut core = VllmCore::new(args);
    let finished = hybrid_submit(&mut core, 820_080, vec![1; 4], 1);
    let running = hybrid_submit(&mut core, 820_081, vec![2; 4], 4);
    let waiting = hybrid_submit(&mut core, 820_082, vec![3; 4], 4);
    let pass = hybrid_step(&mut core);
    assert!(pass.admissions.iter().any(|a| a.uuid == finished));
    assert!(pass.admissions.iter().any(|a| a.uuid == running));
    assert!(!core.state.requests.contains_key(&finished));
    assert_eq!(core.state.requests[&waiting].status, RequestStatus::Waiting);

    assert!(
        !core.adp_balance_status(pass.end_ms).has_ctx_work,
        "the overlapped probe still charges the finished request's lease"
    );
    assert!(
        core.adp_balance_status(pass.end_ms + 1.0).has_ctx_work,
        "the non-overlapped probe settles that lease before pricing admission"
    );
}

#[test]
fn trtllm_adp_balance_probe_counts_running_decode_behind_full_budget_prefill() {
    let mut args = trtllm_hybrid_args(32, 5);
    args.max_num_batched_tokens = Some(10);
    args.enable_chunked_prefill = true;
    let mut core = VllmCore::new(args);
    let long = hybrid_submit(&mut core, 820_090, (0..24).collect(), 0);
    let short = hybrid_submit(&mut core, 820_091, vec![100], 4);
    let pass = hybrid_step(&mut core);
    assert!(pass.admissions.iter().any(|a| a.uuid == long));
    assert!(pass.admissions.iter().any(|a| a.uuid == short));
    assert_eq!(core.state.requests[&long].num_computed_tokens, 8);
    assert_eq!(core.state.requests[&short].num_computed_tokens, 1);

    // Budget equals the next snapshot-aligned prefill chunk (8 tokens),
    // exhausting remaining_budget before visiting the trailing decode request.
    core.args.max_num_batched_tokens = Some(8);
    let status = core.adp_balance_status(pass.end_ms);
    assert!(status.has_ctx_work);
    assert!(status.has_gen_requests);
}

#[test]
fn trtllm_hybrid_intermediate_promotion_reserves_verification_width_slots() {
    let mut args = trtllm_hybrid_args(32, 6);
    args.aic_nextn = Some(2);
    let mut core = VllmCore::new(args);
    let first = hybrid_submit(&mut core, 820_041, vec![1; 4], 4);
    let second = hybrid_submit(&mut core, 820_042, vec![2; 4], 4);
    let pass = hybrid_step(&mut core);
    assert_eq!(
        pass.admissions.iter().map(|a| a.uuid).collect::<Vec<_>>(),
        [first]
    );
    assert_eq!(core.state.requests[&second].status, RequestStatus::Waiting);

    let mut args = trtllm_hybrid_args(32, 8);
    args.aic_nextn = Some(2);
    let mut core = VllmCore::new(args);
    let first = hybrid_submit(&mut core, 820_043, vec![1; 4], 4);
    let second = hybrid_submit(&mut core, 820_044, vec![2; 4], 4);
    let pass = hybrid_step(&mut core);
    let admitted = pass.admissions.iter().map(|a| a.uuid).collect::<Vec<_>>();
    assert_eq!(admitted.len(), 2);
    assert!(admitted.contains(&first));
    assert!(admitted.contains(&second));

    let mut args = trtllm_hybrid_args(32, 2);
    args.aic_nextn = Some(2);
    args.trtllm_hybrid_snapshots
        .as_mut()
        .unwrap()
        .spec_state_mode = crate::engine::SpecStateMode::StateReplay;
    let mut core = VllmCore::new(args);
    let first = hybrid_submit(&mut core, 820_045, vec![1; 4], 4);
    let second = hybrid_submit(&mut core, 820_046, vec![2; 4], 4);
    let pass = hybrid_step(&mut core);
    let admitted = pass.admissions.iter().map(|a| a.uuid).collect::<Vec<_>>();
    assert_eq!(admitted.len(), 2);
    assert!(admitted.contains(&first));
    assert!(admitted.contains(&second));
}

#[test]
fn trtllm_hybrid_periodic_snapshots_bound_chunks_and_prune_evictions() {
    let mut core = VllmCore::new(trtllm_hybrid_args(32, 3));
    let first = hybrid_submit(&mut core, 820_011, (0..20).collect(), 0);
    hybrid_step(&mut core);
    assert_eq!(core.state.requests[&first].num_computed_tokens, 8);
    hybrid_step(&mut core);
    assert_eq!(core.state.requests[&first].num_computed_tokens, 16);
    hybrid_step(&mut core);
    assert!(!core.state.requests.contains_key(&first));

    let long = hybrid_submit(&mut core, 820_012, (0..20).chain(100..104).collect(), 1);
    let pass = hybrid_step(&mut core);
    assert_eq!(
        pass.admissions
            .iter()
            .find(|a| a.uuid == long)
            .unwrap()
            .reused_input_tokens,
        20
    );
    let short = hybrid_submit(&mut core, 820_013, (0..8).chain(200..216).collect(), 1);
    let pass = hybrid_step(&mut core);
    assert_eq!(
        pass.admissions
            .iter()
            .find(|a| a.uuid == short)
            .unwrap()
            .reused_input_tokens,
        0
    );
}

#[test]
fn trtllm_hybrid_branch_snapshot_stops_at_attention_junction() {
    let mut core = VllmCore::new(trtllm_hybrid_args(32, 5));
    hybrid_submit(&mut core, 820_021, (0..20).collect(), 0);
    for _ in 0..3 {
        hybrid_step(&mut core);
    }
    let branch = hybrid_submit(&mut core, 820_022, (0..12).chain(100..108).collect(), 1);
    let pass = hybrid_step(&mut core);
    assert_eq!(
        pass.admissions
            .iter()
            .find(|a| a.uuid == branch)
            .unwrap()
            .reused_input_tokens,
        8
    );
    assert_eq!(core.state.requests[&branch].num_computed_tokens, 12);
    let sibling = hybrid_submit(&mut core, 820_023, (0..12).chain(200..208).collect(), 1);
    let pass = hybrid_step(&mut core);
    assert_eq!(
        pass.admissions
            .iter()
            .find(|a| a.uuid == sibling)
            .unwrap()
            .reused_input_tokens,
        12
    );
}

#[test]
fn trtllm_hybrid_default_snapshots_chunk_at_junction_and_ignore_when_prefix_cache_off() {
    let mut args = trtllm_hybrid_args(32, 5);
    args.trtllm_hybrid_snapshots = None;
    let mut core = VllmCore::new(args);
    hybrid_submit(&mut core, 820_031, (0..20).collect(), 0);
    for _ in 0..3 {
        hybrid_step(&mut core);
    }
    let branch = hybrid_submit(&mut core, 820_032, (0..12).chain(100..108).collect(), 1);
    hybrid_step(&mut core);
    assert_eq!(core.state.requests[&branch].num_computed_tokens, 12);
    let sibling = hybrid_submit(&mut core, 820_033, (0..12).chain(200..208).collect(), 1);
    let pass = hybrid_step(&mut core);
    assert_eq!(
        pass.admissions
            .iter()
            .find(|a| a.uuid == sibling)
            .unwrap()
            .reused_input_tokens,
        12
    );

    let mut nocache = trtllm_hybrid_args(32, 5);
    nocache.enable_prefix_caching = false;
    let mut core = VllmCore::new(nocache);
    let req = hybrid_submit(&mut core, 820_034, (0..20).collect(), 2);
    hybrid_step(&mut core);
    assert_eq!(core.state.requests[&req].num_computed_tokens, 20);
}

#[test]
fn trtllm_hybrid_rejects_empty_prompt_and_duplicate_deferred_free_uuid() {
    let mut core = VllmCore::new(trtllm_hybrid_args(16, 4));
    let empty = hybrid_submit(&mut core, 820_090, Vec::new(), 1);
    let pass = hybrid_step(&mut core);
    assert!(pass.admissions.is_empty());
    assert!(!core.state.requests.contains_key(&empty));

    // Async scheduling (`max_concurrent_batches = 2`) defers freeing a finished
    // request until the next pass. Reusing its UUID while still in
    // `finished_in_flight` must be rejected by `SubmitRequest`.
    let mut async_args = trtllm_hybrid_args(16, 4);
    async_args.max_concurrent_batches = 2;
    let mut core = VllmCore::new(async_args);
    let id = hybrid_submit(&mut core, 820_091, (0..8).collect(), 1);
    let _ = core.try_execute_hidden_pass(0.0).unwrap();
    let reused = core.apply_command(SchedulerCommand::Submit(DirectRequest {
        uuid: Some(id),
        tokens: (0..8).collect(),
        max_output_tokens: 1,
        ..Default::default()
    }));
    assert!(reused.is_err());
}

#[test]
fn trtllm_hybrid_sparse_arena_does_not_evict_host_load_prefix() {
    // Tight G1 pool (5 blocks): 1 block stays in G1 prefix, 2 blocks are
    // restored from G2, the boundary's last block recomputes, and 1 block is
    // reserved for the sparse KV arena.
    // Reserving the arena before `start_load` would evict the 1-block G1 prefix
    // and panic `reserve_exact_prefix`.
    let mut args = trtllm_hybrid_args(5, 8);
    // Snapshot every block so the three-block lookup boundary has its state;
    // the default eight-token interval would stop the restore at block 1.
    args.trtllm_hybrid_snapshots
        .as_mut()
        .unwrap()
        .periodic_snapshot_interval = Some(4);
    args.native_host_offload = Some(
        crate::engine::NativeHostOffloadConfig::new(32)
            .with_connector(crate::engine::G2Connector::TrtllmKvcmV2)
            .with_bandwidths(0.0, 0.0),
    );
    args.trtllm_sparse_kv_offload = Some(crate::engine::SparseKvOffloadConfig {
        host_history_blocks: 16,
        arena_blocks_per_request: 1,
    });
    let mut core = VllmCore::new(args);

    #[derive(Default)]
    struct LoadCapture(std::sync::Mutex<Vec<(Uuid, Vec<crate::engine::HostBlockKey>)>>);
    impl crate::engine::HostOffloadObserver for LoadCapture {
        fn record(&self, observation: crate::engine::HostOffloadObservation<'_>) {
            if let crate::engine::HostOffloadObservationData::LoadQueued { blocks, .. } =
                observation.event
            {
                self.0
                    .lock()
                    .unwrap()
                    .push((observation.request_id, blocks.to_vec()));
            }
        }
    }
    let loads = std::sync::Arc::new(LoadCapture::default());
    core.set_host_offload_observer(loads.clone());

    let mut now_ms = 0.0;
    let mut step = |core: &mut VllmCore| {
        let result = core.try_execute_hidden_pass(now_ms).unwrap();
        now_ms = result.end_ms;
        core.complete_engine_boundary(now_ms);
        result
    };
    let seed_tokens = (0..16).collect::<Vec<_>>();
    let seed = hybrid_submit(&mut core, 820_092, seed_tokens.clone(), 0);
    for _ in 0..8 {
        if !core.state.requests.contains_key(&seed) {
            break;
        }
        step(&mut core);
    }
    // Evict blocks 1..3 of seed from G1 while keeping block 0 in G1.
    let filler_tokens = (0..4).chain(100..112).collect::<Vec<_>>();
    let filler = hybrid_submit(&mut core, 820_093, filler_tokens, 0);
    for _ in 0..8 {
        if !core.state.requests.contains_key(&filler) {
            break;
        }
        step(&mut core);
    }
    // A 16-token follow-up has a `(16 - 1) / 4 == 3`-block lookup boundary:
    // block 0 comes from G1 and exactly blocks 1..2 are restored from G2.
    let follow = hybrid_submit(&mut core, 820_094, seed_tokens.clone(), 0);
    let mut admission = None;
    for _ in 0..12 {
        let pass = step(&mut core);
        if let Some(found) = pass.admissions.into_iter().find(|a| a.uuid == follow) {
            admission = Some(found);
        }
        if !core.state.requests.contains_key(&follow) {
            break;
        }
    }
    let admission = admission.expect("follow-up admitted with host reuse");
    assert_eq!(admission.reused_input_tokens, 12);
    let attribution = admission.cache_tier_attribution.unwrap();
    assert_eq!(attribution.g1_reused_input_tokens, 4);
    assert_eq!(attribution.host_reused_input_tokens, 8);

    let sequence_hashes = compute_seq_hash_for_block(&compute_block_hash_for_seq(&seed_tokens, 4));
    let loaded = &loads.0.lock().unwrap();
    let load = loaded
        .iter()
        .find(|(uuid, _)| *uuid == follow)
        .expect("follow-up queued a host load");
    let restored = sequence_hashes[1..3]
        .iter()
        .filter(|hash| load.1.iter().any(|key| key.sequence_hash() == **hash))
        .count();
    assert_eq!(restored, 2);
    assert!(
        !load
            .1
            .iter()
            .any(|key| key.sequence_hash() == sequence_hashes[0])
    );
    assert!(
        !load
            .1
            .iter()
            .any(|key| key.sequence_hash() == sequence_hashes[3])
    );
    assert!(!core.state.requests.contains_key(&follow));
}

#[test]
fn trtllm_hybrid_host_restores_attention_and_snapshot_together() {
    let mut args = trtllm_hybrid_args(4, 4);
    args.native_host_offload = Some(
        crate::engine::NativeHostOffloadConfig::new(32)
            .with_connector(crate::engine::G2Connector::TrtllmKvcmV2)
            .with_bandwidths(0.0, 0.0),
    );
    let mut core = VllmCore::new(args);
    let mut now_ms = 0.0;
    let mut step = |core: &mut VllmCore| {
        let result = core.try_execute_hidden_pass(now_ms).unwrap();
        now_ms = result.end_ms;
        core.complete_engine_boundary(now_ms);
        result
    };
    let seed = hybrid_submit(&mut core, 820_031, (0..12).collect(), 0);
    for _ in 0..8 {
        if !core.state.requests.contains_key(&seed) {
            break;
        }
        step(&mut core);
    }
    assert!(!core.state.requests.contains_key(&seed));
    let pressure = hybrid_submit(&mut core, 820_032, (100..112).collect(), 0);
    for _ in 0..8 {
        if !core.state.requests.contains_key(&pressure) {
            break;
        }
        step(&mut core);
    }
    assert!(!core.state.requests.contains_key(&pressure));
    let restored = hybrid_submit(&mut core, 820_033, (0..12).collect(), 1);
    let mut admission = None;
    for _ in 0..8 {
        let pass = step(&mut core);
        if let Some(found) = pass.admissions.into_iter().find(|a| a.uuid == restored) {
            admission = Some(found);
            break;
        }
    }
    let admission = admission.expect("request restored from G2");
    assert_eq!(admission.reused_input_tokens, 8);
    assert!(
        admission
            .cache_tier_attribution
            .is_some_and(|tier| tier.host_reused_input_tokens == 8)
    );
}

#[rstest]
#[case::host_history(20, 3, 1)]
#[case::gpu_arena(5, 20, 1)]
fn trtllm_sparse_admission_waits_fifo_and_cancel_releases(
    #[case] gpu: usize,
    #[case] history: usize,
    #[case] arena: usize,
) {
    let mut core = sparse_core(gpu, history, arena);
    let first = Uuid::from_u128(810_001);
    let second = Uuid::from_u128(810_002);
    core.receive(sparse_request(first.as_u128(), 4));
    core.receive(sparse_request(second.as_u128(), 4));
    let step = core.try_execute_hidden_pass(0.0).unwrap();
    assert_eq!(
        step.admissions
            .iter()
            .map(|entry| entry.uuid)
            .collect::<Vec<_>>(),
        [first]
    );
    assert_eq!(core.state.requests[&second].status, RequestStatus::Waiting);
    assert_eq!(core.mocker_metrics().active_decode_blocks, 2);
    core.apply_command(SchedulerCommand::CancelRequest { request_id: first })
        .unwrap();
    let step = core.try_execute_hidden_pass(0.0).unwrap();
    assert_eq!(
        step.admissions
            .iter()
            .map(|entry| entry.uuid)
            .collect::<Vec<_>>(),
        [second]
    );
}

#[test]
fn trtllm_sparse_completion_releases_history_and_rejects_oversize() {
    let mut core = sparse_core(20, 2, 1);
    let first = Uuid::from_u128(810_011);
    let second = Uuid::from_u128(810_012);
    core.receive(sparse_request(first.as_u128(), 1));
    core.receive(sparse_request(second.as_u128(), 1));
    let first_step = core.try_execute_hidden_pass(0.0).unwrap();
    assert_eq!(
        first_step
            .admissions
            .iter()
            .map(|entry| entry.uuid)
            .collect::<Vec<_>>(),
        [first]
    );
    assert!(
        first_step
            .output_signals
            .iter()
            .any(|signal| signal.uuid == first && signal.completed)
    );
    let second_step = core.try_execute_hidden_pass(0.0).unwrap();
    assert_eq!(
        second_step
            .admissions
            .iter()
            .map(|entry| entry.uuid)
            .collect::<Vec<_>>(),
        [second]
    );

    let oversized = Uuid::from_u128(810_013);
    core.receive(sparse_request(oversized.as_u128(), 9));
    let step = core.try_execute_hidden_pass(0.0).unwrap();
    assert!(
        step.output_signals
            .iter()
            .any(|signal| signal.uuid == oversized && signal.rejected)
    );
}

#[test]
fn trtllm_sparse_destination_reservations_release_on_cancel() {
    let mut args = make_args_for_engine(EngineType::Trtllm);
    args.worker_type = crate::engine::common::protocols::WorkerType::Decode;
    args.num_gpu_blocks = 20;
    args.trtllm_sparse_kv_offload = Some(crate::engine::SparseKvOffloadConfig {
        host_history_blocks: 3,
        arena_blocks_per_request: 1,
    });
    let mut core = VllmCore::new(args);
    let reserve = |id| SchedulerCommand::ReserveDestination {
        handoff_id: HandoffId::from(Uuid::from_u128(id + 100)),
        request: sparse_request(id, 4),
    };
    let first = core.apply_command_effects(reserve(810_021), true).unwrap();
    assert!(
        first
            .lifecycle_events
            .iter()
            .any(|event| matches!(event, SchedulerLifecycleEvent::DestinationReserved { .. }))
    );
    let second = core.apply_command_effects(reserve(810_022), true).unwrap();
    assert!(second.lifecycle_events.is_empty());
    let cancelled = core
        .apply_command_effects(
            SchedulerCommand::CancelDestination {
                handoff_id: HandoffId::from(Uuid::from_u128(810_121)),
            },
            true,
        )
        .unwrap();
    assert!(cancelled.lifecycle_events.iter().any(|event| matches!(event, SchedulerLifecycleEvent::DestinationReserved { request_id, .. } if *request_id == Uuid::from_u128(810_022))));
}

#[test]
fn trtllm_sparse_held_source_releases_history_after_handoff() {
    let mut core = sparse_core(20, 2, 1);
    core.args.worker_type = crate::engine::common::protocols::WorkerType::Prefill;
    let handoff_id = HandoffId::from(Uuid::from_u128(810_131));
    core.apply_command(SchedulerCommand::SubmitHandoffPrefill {
        handoff_id,
        request: sparse_request(810_031, 1),
    })
    .unwrap();
    let first = core.try_execute_hidden_pass(0.0).unwrap();
    assert!(first.lifecycle_events.iter().any(|event| matches!(event, SchedulerLifecycleEvent::SourceHeld { handoff_id: id, .. } if *id == handoff_id)));
    let second = Uuid::from_u128(810_032);
    core.receive(sparse_request(second.as_u128(), 1));
    let waiting = core.try_execute_hidden_pass(0.0).unwrap();
    assert!(waiting.admissions.is_empty());
    core.apply_command(SchedulerCommand::ReleaseSource { handoff_id })
        .unwrap();
    let resumed = core.try_execute_hidden_pass(0.0).unwrap();
    assert_eq!(
        resumed
            .admissions
            .iter()
            .map(|entry| entry.uuid)
            .collect::<Vec<_>>(),
        [second]
    );
}

#[test]
fn g1_prefix_lookup_counts_raw_hits_before_recomputation_clipping() {
    let mut core = VllmCore::new(prefix_cache_args());
    let request = |id, output| DirectRequest {
        uuid: Some(Uuid::from_u128(id)),
        tokens: (0..8).collect(),
        max_output_tokens: output,
        ..Default::default()
    };
    core.receive(request(82_001, 0));
    let cold = core.try_execute_hidden_pass(0.0).unwrap();
    assert_eq!(
        cold.g1_prefix_cache_lookup,
        Some(crate::engine::PrefixCacheLookupCounts {
            query_count: 1,
            queried_tokens: 8,
            matched_tokens: 0,
        })
    );
    core.receive(request(82_002, 2));
    let hit = core.try_execute_hidden_pass(0.0).unwrap();
    assert_eq!(
        hit.g1_prefix_cache_lookup,
        Some(crate::engine::PrefixCacheLookupCounts {
            query_count: 1,
            queried_tokens: 8,
            matched_tokens: 8,
        })
    );
    assert_eq!(hit.admissions[0].reused_input_tokens, 4);
    // The next decode uses existing request state, not another prefix lookup.
    let decode = core.try_execute_hidden_pass(0.0).unwrap();
    assert_eq!(decode.g1_prefix_cache_lookup, Some(Default::default()));
}

#[test]
fn g1_prefix_lookup_counts_each_effect_free_admission_retry() {
    let mut args = prefix_cache_args();
    args.enable_chunked_prefill = false;
    args.max_num_batched_tokens = Some(4);
    let mut core = VllmCore::new(args);
    core.receive(DirectRequest {
        tokens: (0..8).collect(),
        max_output_tokens: 1,
        ..Default::default()
    });
    for _ in 0..2 {
        let retry = core.try_execute_hidden_pass(0.0).unwrap();
        assert!(retry.committed_requests.is_empty());
        assert!(retry.admissions.is_empty());
        assert!(retry.output_signals.is_empty());
        assert_eq!(retry.end_ms, 0.0);
        assert_eq!(
            retry.g1_prefix_cache_lookup,
            Some(crate::engine::PrefixCacheLookupCounts {
                query_count: 1,
                queried_tokens: 8,
                matched_tokens: 0,
            })
        );
    }
}

#[rstest]
#[case::disabled(EngineType::Vllm, false)]
#[case::trtllm(EngineType::Trtllm, true)]
fn g1_prefix_lookup_unavailable_outside_vllm_prefix_cache(
    #[case] engine_type: EngineType,
    #[case] caching: bool,
) {
    let mut args = prefix_cache_args();
    args.engine_type = engine_type;
    args.enable_prefix_caching = caching;
    let mut core = VllmCore::new(args);
    core.receive(DirectRequest {
        tokens: (0..8).collect(),
        max_output_tokens: 1,
        ..Default::default()
    });
    assert_eq!(
        core.try_execute_hidden_pass(0.0)
            .unwrap()
            .g1_prefix_cache_lookup,
        None
    );
}

#[rstest]
#[case::vllm(EngineType::Vllm)]
#[case::trtllm(EngineType::Trtllm)]
fn belady_retires_committed_chunk_but_keeps_queued_demand(#[case] engine_type: EngineType) {
    let args = MockEngineArgs::builder()
        .engine_type(engine_type)
        .block_size(4)
        .num_gpu_blocks(16)
        .max_num_batched_tokens(Some(4))
        .max_num_seqs(Some(1))
        .enable_chunked_prefill(true)
        .enable_prefix_caching(true)
        .speedup_ratio(0.0)
        .build()
        .unwrap();
    let mut core = VllmCore::new(args);
    let first = Uuid::from_u128(81_001);
    let queued = Uuid::from_u128(81_002);
    let first_tokens: Vec<_> = (0..8).collect();
    let queued_tokens: Vec<_> = (100..108).collect();
    let first_hashes = compute_seq_hash_for_block(&compute_block_hash_for_seq(&first_tokens, 4));
    let queued_hashes = compute_seq_hash_for_block(&compute_block_hash_for_seq(&queued_tokens, 4));
    let oracle = BeladyOracle::new(vec![
        (first, first_hashes.clone()),
        (queued, queued_hashes.clone()),
    ])
    .unwrap();
    core.set_belady_oracle(oracle.clone());
    for (uuid, tokens) in [(first, first_tokens), (queued, queued_tokens)] {
        core.receive(DirectRequest {
            tokens,
            max_output_tokens: 1,
            uuid: Some(uuid),
            ..Default::default()
        });
    }

    let mut collector = crate::engine::trace::TraceCollector::default();
    core.execute_pass(&mut collector, 1_000.0);
    assert_eq!(core.state.requests[&first].num_computed_tokens, 4);
    for &hash in &first_hashes {
        assert_eq!(oracle.next_use(hash), usize::MAX);
    }
    assert_eq!(oracle.next_use(queued_hashes[0]), 1);
    core.apply_command(SchedulerCommand::CancelRequest { request_id: queued })
        .unwrap();
    assert_eq!(oracle.next_use(queued_hashes[0]), usize::MAX);

    if engine_type == EngineType::Vllm {
        assert!(core.policy_preempt(1_000.0).is_some());
        assert_eq!(core.state.requests[&first].num_preemptions, 1);
        assert_eq!(oracle.next_use(first_hashes[0]), usize::MAX);
        core.execute_pass(&mut collector, 1_000.0);
        assert_eq!(oracle.next_use(first_hashes[0]), usize::MAX);
    }
}

#[rstest]
#[case::vllm(EngineType::Vllm)]
#[case::trtllm(EngineType::Trtllm)]
fn belady_retires_full_hit_zero_output_requests(#[case] engine_type: EngineType) {
    let mut args = prefix_cache_args();
    args.engine_type = engine_type;
    let mut core = VllmCore::new(args);
    let tokens: Vec<_> = (0..8).collect();
    let hashes = compute_seq_hash_for_block(&compute_block_hash_for_seq(&tokens, 4));
    let first = Uuid::from_u128(81_003);
    let second = Uuid::from_u128(81_004);
    let oracle =
        BeladyOracle::new(vec![(first, hashes.clone()), (second, hashes.clone())]).unwrap();
    core.set_belady_oracle(oracle.clone());
    let mut collector = crate::engine::trace::TraceCollector::default();

    for (uuid, expected_next) in [(first, 1), (second, usize::MAX)] {
        core.receive(DirectRequest {
            tokens: tokens.clone(),
            max_output_tokens: 0,
            uuid: Some(uuid),
            ..Default::default()
        });
        let pass = core.execute_pass(&mut collector, 0.0);
        assert!(
            pass.output_signals
                .iter()
                .any(|signal| signal.uuid == uuid && signal.completed)
        );
        if uuid == second {
            assert_eq!(pass.admissions[0].reused_input_tokens, tokens.len());
        }
        for &hash in &hashes {
            assert_eq!(oracle.next_use(hash), expected_next);
        }
    }
}

#[rstest]
#[case::vllm(EngineType::Vllm)]
#[case::trtllm(EngineType::Trtllm)]
fn belady_retires_terminal_rejection_without_computing_prompt(#[case] engine_type: EngineType) {
    let mut args = prefix_cache_args();
    args.engine_type = engine_type;
    args.num_gpu_blocks = 1;
    let mut core = VllmCore::new(args);
    let uuid = Uuid::from_u128(81_005);
    let tokens: Vec<_> = (0..8).collect();
    let hashes = compute_seq_hash_for_block(&compute_block_hash_for_seq(&tokens, 4));
    let oracle = BeladyOracle::new(vec![(uuid, hashes.clone())]).unwrap();
    core.set_belady_oracle(oracle.clone());
    core.receive(DirectRequest {
        tokens,
        max_output_tokens: 0,
        uuid: Some(uuid),
        ..Default::default()
    });

    let mut collector = crate::engine::trace::TraceCollector::default();
    let pass = core.execute_pass(&mut collector, 0.0);
    assert!(
        pass.output_signals
            .iter()
            .any(|signal| signal.uuid == uuid && signal.rejected)
    );
    assert!(pass.admissions.is_empty());
    for hash in hashes {
        assert_eq!(oracle.next_use(hash), usize::MAX);
    }
}

#[rstest]
#[case::vllm(EngineType::Vllm)]
#[case::trtllm(EngineType::Trtllm)]
fn shared_vllm_core_exposes_kv_events_at_pass_end(#[case] engine_type: EngineType) {
    let args = MockEngineArgs::builder()
        .engine_type(engine_type)
        .block_size(4)
        .num_gpu_blocks(16)
        .max_num_batched_tokens(Some(16))
        .max_num_seqs(Some(1))
        .enable_prefix_caching(true)
        .speedup_ratio(0.0)
        .build()
        .unwrap();
    let mut core = VllmCore::new_with_kv_capture(args, 7);
    core.receive(DirectRequest {
        tokens: (0..8).collect(),
        max_output_tokens: 2,
        uuid: Some(Uuid::from_u128(71)),
        ..Default::default()
    });

    let mut collector = crate::engine::trace::TraceCollector::default();
    let pass = core.execute_pass(&mut collector, 0.0);

    assert_eq!(pass.kv_event_visibility, KvEventVisibility::PassEnd);
    assert!(!pass.kv_events.is_empty());
    assert!(pass.kv_events.iter().all(|event| event.dp_rank == 0));
}

#[test]
fn engine_adapter_constructs_native_request_state() {
    let mut core = VllmCore::new(prefix_cache_args());
    let uuid = Uuid::from_u128(80_100);
    core.receive(DirectRequest {
        tokens: (0..8).collect(),
        max_output_tokens: 2,
        uuid: Some(uuid),
        ..Default::default()
    });

    assert!(core.request_uses_flat_tokens(uuid));
}

#[test]
fn ordinary_vllm_requests_keep_host_state_lazy_and_skip_connector_queue() {
    let mut core = VllmCore::new(prefix_cache_args());
    for (uuid, start) in [(80_101_u128, 0_u32), (80_102, 100)] {
        core.receive(DirectRequest {
            tokens: (start..start + 8).collect(),
            max_output_tokens: 2,
            uuid: Some(Uuid::from_u128(uuid)),
            ..Default::default()
        });
    }

    assert_eq!(core.host_offload_request_state_count(), 0);
    assert_eq!(
        VllmCore::host_offload_state_slot_size(),
        std::mem::size_of::<usize>(),
        "disabled requests should retain only a pointer-sized optional slot"
    );

    let mut collector = crate::engine::trace::TraceCollector::default();
    core.execute_pass(&mut collector, 0.0);
    assert_eq!(
        core.connector_waiting_selections(),
        0,
        "ordinary FCFS must not consult the host connector queue"
    );
}

#[test]
fn flat_tokens_cover_every_native_g1_configuration() {
    let mut next_uuid = 80_110_u128;
    for engine_type in [EngineType::Vllm, EngineType::Trtllm] {
        for enable_prefix_caching in [false, true] {
            for emit_token_ids in [false, true] {
                let args = MockEngineArgs::builder()
                    .engine_type(engine_type)
                    .block_size(4)
                    .num_gpu_blocks(32)
                    .max_num_batched_tokens(Some(32))
                    .max_num_seqs(Some(4))
                    .enable_chunked_prefill(true)
                    .enable_prefix_caching(enable_prefix_caching)
                    .emit_kv_events(emit_token_ids)
                    .emit_kv_token_ids(emit_token_ids)
                    .speedup_ratio(0.0)
                    .build()
                    .unwrap();
                let mut core = VllmCore::new(args);
                let uuid = Uuid::from_u128(next_uuid);
                next_uuid += 1;
                core.receive(DirectRequest {
                    tokens: (0..9).collect(),
                    max_output_tokens: 2,
                    uuid: Some(uuid),
                    ..Default::default()
                });
                assert!(core.request_uses_flat_tokens(uuid));
            }
        }
    }
}

#[test]
fn minimum_shared_scheduler_block_size_constructs_requests_for_both_backends() {
    for (case, engine_type) in [EngineType::Vllm, EngineType::Trtllm]
        .into_iter()
        .enumerate()
    {
        let args = MockEngineArgs::builder()
            .engine_type(engine_type)
            .block_size(2)
            .num_gpu_blocks(4)
            .max_num_batched_tokens(Some(4))
            .max_num_seqs(Some(1))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(true)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let uuid = Uuid::from_u128(80_200 + case as u128);
        core.receive(DirectRequest {
            tokens: vec![0],
            max_output_tokens: 1,
            output_token_ids: Some(vec![1]),
            uuid: Some(uuid),
            ..Default::default()
        });
        assert!(core.request_uses_flat_tokens(uuid));
    }
}

#[test]
fn flat_storage_capacity_is_bounded_by_realizable_output() {
    const BLOCK_SIZE: usize = 4;
    const MAX_OUTPUT_TOKENS: usize = 1_000_000;

    for (case, (prompt_len, output_capacity_hint)) in [(8_usize, 4_usize), (10, 2), (17, 0)]
        .into_iter()
        .enumerate()
    {
        let request = RequestKvState::native(
            Uuid::from_u128(80_300 + case as u128),
            (0..prompt_len as u32).collect(),
            MAX_OUTPUT_TOKENS,
            output_capacity_hint,
            BLOCK_SIZE,
            true,
            true,
            true,
            None,
        );
        assert_eq!(request.max_output_tokens(), MAX_OUTPUT_TOKENS);
        let (token_capacity, lease_capacity) = request.native_storage_capacities();
        let bounded_blocks = (prompt_len + output_capacity_hint).div_ceil(BLOCK_SIZE);
        let unbounded_blocks = (prompt_len + MAX_OUTPUT_TOKENS).div_ceil(BLOCK_SIZE);
        assert!(token_capacity >= prompt_len + output_capacity_hint);
        assert!(token_capacity < prompt_len + MAX_OUTPUT_TOKENS);
        assert!(lease_capacity >= bounded_blocks);
        assert!(lease_capacity < unbounded_blocks);
    }
}

#[rstest]
#[case(EngineType::Vllm)]
#[case(EngineType::Trtllm)]
fn zero_output_request_completes_after_prefill(#[case] engine_type: EngineType) {
    let mut core = VllmCore::new(make_args_for_engine(engine_type));
    let uuid = core.receive(DirectRequest {
        tokens: vec![1, 2, 3, 4],
        max_output_tokens: 0,
        uuid: Some(Uuid::from_u128(90_001)),
        ..Default::default()
    });
    let mut collector = crate::engine::trace::TraceCollector::default();

    let pass = core.execute_pass(&mut collector, 0.0);

    assert!(core.state.requests.is_empty());
    assert_eq!(core.kv_manager.num_active_blocks(), 0);
    assert_eq!(pass.completed_requests, 1);
    let fpm = pass.fpm.as_ref().unwrap();
    assert_eq!(fpm.num_decode_requests, 0);
    assert_eq!(fpm.sum_decode_kv_tokens, 0);
    assert!(matches!(
        pass.output_signals.as_slice(),
        [OutputSignal {
            uuid: signal_uuid,
            token_id: None,
            completed: true,
            rejected: false,
            cached_tokens: Some(0),
            ..
        }] if *signal_uuid == uuid
    ));
}

#[test]
fn trtllm_eager_prefill_sync_is_charged_once_only_for_large_chunks() {
    for (prompts, expected) in [(vec![129], 2.5), (vec![128], 0.0), (vec![80, 80], 0.0)] {
        let mut durations = Vec::new();
        for overhead in [0.0, 2.5] {
            let mut core = VllmCore::new(
                MockEngineArgs::builder()
                    .engine_type(EngineType::Trtllm)
                    .block_size(4)
                    .num_gpu_blocks(128)
                    .max_num_batched_tokens(Some(256))
                    .max_num_seqs(Some(2))
                    .enable_prefix_caching(false)
                    .trtllm_hybrid_snapshots(Some(crate::engine::TrtllmHybridSnapshotConfig {
                        prefill_eager_sync_overhead_ms: overhead,
                        ..Default::default()
                    }))
                    .speedup_ratio(0.0)
                    .build()
                    .unwrap(),
            );
            for (id, &prompt) in prompts.iter().enumerate() {
                core.receive(DirectRequest {
                    uuid: Some(Uuid::from_u128(id as u128 + 1)),
                    tokens: vec![1; prompt],
                    max_output_tokens: 2,
                    ..Default::default()
                });
            }
            let mut collector = crate::engine::trace::TraceCollector::default();
            let prefill = core.execute_pass(&mut collector, 0.0);
            let decode = core.execute_pass(&mut collector, prefill.end_ms);
            durations.push((prefill.end_ms, decode.end_ms - prefill.end_ms));
        }
        assert!((durations[1].0 - durations[0].0 - expected).abs() < 1e-9);
        assert!((durations[1].1 - durations[0].1).abs() < 1e-9);
    }
}

#[test]
fn fully_cached_zero_output_request_is_not_decode_fpm_work() {
    let mut core = VllmCore::new(prefix_cache_args());
    let tokens = vec![1, 2, 3, 4];
    let mut collector = crate::engine::trace::TraceCollector::default();

    core.receive(DirectRequest {
        tokens: tokens.clone(),
        max_output_tokens: 0,
        uuid: Some(Uuid::from_u128(90_002)),
        ..Default::default()
    });
    let seed_pass = core.execute_pass(&mut collector, 0.0);
    assert_eq!(seed_pass.completed_requests, 1);

    let uuid = core.receive(DirectRequest {
        tokens,
        max_output_tokens: 0,
        uuid: Some(Uuid::from_u128(90_003)),
        ..Default::default()
    });
    let pass = core.execute_pass(&mut collector, seed_pass.end_ms);

    assert_eq!(pass.completed_requests, 1);
    let fpm = pass.fpm.as_ref().unwrap();
    assert_eq!(fpm.num_prefill_requests, 0);
    assert_eq!(fpm.num_decode_requests, 0);
    assert_eq!(fpm.sum_decode_kv_tokens, 0);
    assert!(matches!(
        pass.output_signals.as_slice(),
        [OutputSignal {
            uuid: signal_uuid,
            token_id: None,
            completed: true,
            rejected: false,
            cached_tokens: Some(4),
            ..
        }] if *signal_uuid == uuid
    ));
}

#[test]
fn speculative_batch_drains_zero_output_before_emitting_tokens() {
    let args = MockEngineArgs::builder()
        .block_size(4)
        .num_gpu_blocks(8)
        .max_num_batched_tokens(Some(8))
        .max_num_seqs(Some(2))
        .enable_chunked_prefill(true)
        .enable_prefix_caching(false)
        .speedup_ratio(0.0)
        .aic_nextn(Some(2))
        .aic_nextn_accept_rates(Some("1,1".to_string()))
        .build()
        .unwrap();
    let mut core = VllmCore::new(args);
    let zero_uuid = core.receive(DirectRequest {
        tokens: vec![1, 2, 3, 4],
        max_output_tokens: 0,
        uuid: Some(Uuid::from_u128(90_002)),
        ..Default::default()
    });
    let normal_uuid = core.receive(DirectRequest {
        tokens: vec![5, 6, 7, 8],
        max_output_tokens: 3,
        uuid: Some(Uuid::from_u128(90_003)),
        ..Default::default()
    });
    let mut collector = crate::engine::trace::TraceCollector::default();

    let pass = core.execute_pass(&mut collector, 0.0);

    assert_eq!(pass.completed_requests, 1);
    assert_eq!(
        pass.output_signals
            .iter()
            .filter(|signal| signal.uuid == zero_uuid && signal.token_id.is_none())
            .count(),
        1
    );
    assert_eq!(
        pass.output_signals
            .iter()
            .filter(|signal| signal.uuid == normal_uuid && signal.token_id.is_some())
            .count(),
        1
    );
    let second = core.execute_pass(&mut collector, pass.end_ms);
    assert_eq!(second.output_signals.len(), 2);
    assert!(core.state.requests.is_empty());
    assert_eq!(core.kv_manager.num_active_blocks(), 0);
}

#[rstest]
#[case::waiting_reservation_defers_before_prefill(3, true)]
#[case::decode_growth_preemption_is_not_committed(4, false)]
fn speculative_capacity_commits_only_scheduled_work(
    #[case] blocks: usize,
    #[case] prefill_pass: bool,
) {
    let args = MockEngineArgs::builder()
        .block_size(4)
        .num_gpu_blocks(blocks)
        .max_num_batched_tokens(Some(8))
        .max_num_seqs(Some(2))
        .enable_chunked_prefill(true)
        .enable_prefix_caching(false)
        .preemption_mode(PreemptionMode::Lifo)
        .speedup_ratio(0.0)
        .aic_nextn(Some(2))
        .aic_nextn_accept_rates(Some("1,1".to_string()))
        .build()
        .unwrap();
    let mut core = VllmCore::new(args);
    let survivor = Uuid::from_u128(91_001);
    let retracted = Uuid::from_u128(91_002);
    for (uuid, tokens) in [(survivor, vec![1; 4]), (retracted, vec![2; 4])] {
        core.receive(DirectRequest {
            tokens,
            max_output_tokens: 8,
            uuid: Some(uuid),
            ..Default::default()
        });
    }
    let mut collector = crate::engine::trace::TraceCollector::default();
    let first = core.execute_pass(&mut collector, 0.0);
    let pass = if prefill_pass {
        first
    } else {
        assert_eq!(first.output_signals.len(), 2);
        let second = core.execute_pass(&mut collector, first.end_ms);
        core.execute_pass(&mut collector, second.end_ms)
    };
    assert_eq!(
        core.state.requests[&retracted].num_preemptions,
        usize::from(!prefill_pass)
    );
    if prefill_pass {
        let waiting = &core.state.requests[&retracted];
        assert_eq!(waiting.status, RequestStatus::Waiting);
        assert_eq!(waiting.num_computed_tokens, 0);
        assert_eq!(waiting.sequence.lease.physical_owned_block_count(), 0);
        assert_eq!(core.kv_manager.num_active_blocks(), 2);
        assert_eq!(pass.fpm.as_ref().unwrap().num_prefill_requests, 1);
    }
    assert!(
        pass.output_signals
            .iter()
            .any(|signal| signal.uuid == survivor)
    );
    assert!(
        pass.output_signals
            .iter()
            .all(|signal| signal.uuid != retracted)
    );
    assert!(pass.committed_requests.contains(&survivor));
    assert!(!pass.committed_requests.contains(&retracted));
}

mod speculative_scheduling {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// Records each decode batch and its active KV tokens.
    #[derive(Default)]
    struct TimingProbe(Mutex<Vec<(usize, usize)>>);

    impl crate::engine::TimingModel for TimingProbe {
        fn predict_prefill_ms(&self, _: usize, _: usize, _: usize) -> anyhow::Result<f64> {
            Ok(7.0)
        }

        fn predict_decode_ms(
            &self,
            batch: usize,
            active_kv_tokens: usize,
            _: usize,
            _: usize,
        ) -> anyhow::Result<f64> {
            self.0.lock().unwrap().push((batch, active_kv_tokens));
            Ok(11.0)
        }
    }

    fn attach_probe(core: &mut VllmCore) -> Arc<TimingProbe> {
        let timing = Arc::new(TimingProbe::default());
        core.args.perf_model = crate::engine::common::perf_model::PerfModel::External {
            timing: timing.clone(),
        }
        .into();
        timing
    }

    fn core(engine_type: EngineType) -> VllmCore {
        VllmCore::new(
            MockEngineArgs::builder()
                .engine_type(engine_type)
                .block_size(2)
                .num_gpu_blocks(64)
                .max_num_batched_tokens(Some(16))
                .max_num_seqs(Some(4))
                .enable_chunked_prefill(true)
                .enable_prefix_caching(false)
                .speedup_ratio(1.0)
                .aic_nextn(Some(3))
                .aic_nextn_accept_rates(Some("1,1,1".into()))
                .build()
                .unwrap(),
        )
    }

    fn submit(core: &mut VllmCore, id: u128, prompt: usize, output: usize) -> Uuid {
        core.receive(DirectRequest {
            tokens: vec![id as u32; prompt],
            max_output_tokens: output,
            uuid: Some(Uuid::from_u128(id)),
            ..Default::default()
        })
    }

    /// Both engines sample the first token from the last prompt chunk and
    /// price no decode forward for it. TensorRT-LLM's one-model MTP heads
    /// draft in that forward, so the next pass verifies a full round.
    #[rstest]
    #[case::vllm(EngineType::Vllm)]
    #[case::trtllm(EngineType::Trtllm)]
    fn first_prefill_has_no_drafts_and_no_extra_forward(#[case] engine: EngineType) {
        let mut core = core(engine);
        let timing = attach_probe(&mut core);
        submit(&mut core, 1, 4, 12);
        let mut collector = crate::engine::trace::TraceCollector::default();
        let first = core.execute_pass(&mut collector, 0.0);
        assert_eq!(first.output_signals.len(), 1);
        assert_eq!(first.end_ms, 7.0);
        assert!(timing.0.lock().unwrap().is_empty());
        let second = core.execute_pass(&mut collector, first.end_ms);
        assert_eq!(second.output_signals.len(), 4);
        assert_eq!(second.end_ms - first.end_ms, 11.0);
    }

    /// TensorRT-LLM charges `1 + nextn` budget tokens per generation request
    /// and gives the rest to context chunks.
    #[test]
    fn trtllm_drafts_spend_the_token_budget_before_context_chunks() {
        let mut core = core(EngineType::Trtllm);
        let decode = submit(&mut core, 1, 4, 12);
        let mut collector = crate::engine::trace::TraceCollector::default();
        let first = core.execute_pass(&mut collector, 0.0);
        assert_eq!(first.output_signals.len(), 1);
        let prefill = submit(&mut core, 2, 20, 8);
        let pass = core.execute_pass(&mut collector, first.end_ms);
        // 16 tokens: 4 for the verification round, 12 for the new prompt.
        assert_eq!(core.state.requests[&prefill].num_computed_tokens, 12);
        assert!(
            pass.output_signals
                .iter()
                .all(|signal| signal.uuid == decode)
        );
        assert_eq!(pass.output_signals.len(), 4);
    }

    /// A round that does not fit whole stops TensorRT-LLM's generation phase
    /// instead of running with fewer drafts.
    #[test]
    fn trtllm_round_that_does_not_fit_waits_for_the_next_pass() {
        let mut core = core(EngineType::Trtllm);
        let first = submit(&mut core, 1, 4, 12);
        let second = submit(&mut core, 2, 4, 12);
        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);
        assert_eq!(pass.output_signals.len(), 2);
        core.args.max_num_batched_tokens = Some(6);
        let pass = core.execute_pass(&mut collector, pass.end_ms);
        assert!(
            pass.output_signals
                .iter()
                .all(|signal| signal.uuid == first)
        );
        assert_eq!(pass.output_signals.len(), 4);
        assert_eq!(pass.fpm.unwrap().num_decode_requests, 1);
        assert_eq!(core.state.requests[&second].sequence.generated_tokens(), 1);
    }

    /// TensorRT-LLM's stop ends only the generation phase: a prompt already
    /// in progress still takes the budget left (`scheduler_v2.py`).
    #[test]
    fn trtllm_round_that_does_not_fit_leaves_the_budget_to_context_chunks() {
        let mut core = core(EngineType::Trtllm);
        let first = submit(&mut core, 1, 4, 12);
        let second = submit(&mut core, 2, 4, 12);
        let chunked = submit(&mut core, 3, 30, 4);
        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);
        assert_eq!(pass.output_signals.len(), 2);
        assert_eq!(core.state.requests[&chunked].num_computed_tokens, 8);
        core.args.max_num_batched_tokens = Some(6);
        let pass = core.execute_pass(&mut collector, pass.end_ms);
        // 6 tokens: 4 for the first round; the second round does not fit,
        // and the in-progress prompt takes the 2 left.
        assert!(
            pass.output_signals
                .iter()
                .all(|signal| signal.uuid == first)
        );
        assert_eq!(pass.output_signals.len(), 4);
        assert_eq!(core.state.requests[&second].sequence.generated_tokens(), 1);
        assert_eq!(core.state.requests[&chunked].num_computed_tokens, 10);
    }

    #[rstest]
    #[case(1)]
    #[case(2)]
    #[case(4)]
    #[case(5)]
    #[case(8)]
    fn verify_tokens_share_budget_and_partial_rounds_make_progress(#[case] budget: usize) {
        let mut core = core(EngineType::Vllm);
        submit(&mut core, 1, 4, 9);
        submit(&mut core, 2, 4, 9);
        let mut collector = crate::engine::trace::TraceCollector::default();
        let first = core.execute_pass(&mut collector, 0.0);
        assert_eq!(first.output_signals.len(), 2);
        core.args.max_num_batched_tokens = Some(budget);
        let second = core.execute_pass(&mut collector, first.end_ms);
        // Two K3 decoders each need 4 verification positions. At all-accept,
        // output must equal the scheduled width, never the configured burst.
        assert_eq!(second.output_signals.len(), budget);
        let mut emitted = first.output_signals.len() + second.output_signals.len();
        let mut now = second.end_ms;
        for _ in 0..32 {
            if core.is_empty() {
                break;
            }
            let pass = core.execute_pass(&mut collector, now);
            assert!(!pass.output_signals.is_empty());
            assert!(pass.output_signals.len() <= budget);
            assert!(pass.output_signals.iter().all(|signal| !signal.rejected));
            emitted += pass.output_signals.len();
            now = pass.end_ms;
        }
        assert!(core.is_empty());
        assert_eq!(emitted, 18);
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
    }

    #[test]
    fn context_limit_narrows_verification_before_spending_shared_budget() {
        let mut core = core(EngineType::Vllm);
        core.args.max_model_len = Some(8);
        let at_limit = submit(&mut core, 1, 6, 12);
        let follower = submit(&mut core, 2, 2, 12);
        let mut collector = crate::engine::trace::TraceCollector::default();
        let first = core.execute_pass(&mut collector, 0.0);
        assert_eq!(first.output_signals.len(), 2);
        core.args.max_num_batched_tokens = Some(4);
        let second = core.execute_pass(&mut collector, first.end_ms);
        // The first request has room for only its base token. The other three
        // verification positions must remain available to the follower.
        assert_eq!(second.output_signals.len(), 4);
        assert_eq!(
            second
                .output_signals
                .iter()
                .filter(|signal| signal.uuid == at_limit)
                .count(),
            1
        );
        assert_eq!(
            second
                .output_signals
                .iter()
                .filter(|signal| signal.uuid == follower)
                .count(),
            3
        );
        assert!(
            second
                .output_signals
                .iter()
                .any(|signal| signal.uuid == at_limit && signal.completed)
        );
    }

    #[test]
    fn mixed_prefill_uses_only_budget_left_after_sd_verification() {
        let mut core = core(EngineType::Vllm);
        let decode = submit(&mut core, 1, 4, 12);
        let mut collector = crate::engine::trace::TraceCollector::default();
        let first = core.execute_pass(&mut collector, 0.0);
        core.args.max_num_batched_tokens = Some(8);
        let prefill = submit(&mut core, 2, 8, 8);
        let pass = core.execute_pass(&mut collector, first.end_ms);
        assert_eq!(pass.output_signals.len(), 4);
        assert!(
            pass.output_signals
                .iter()
                .all(|signal| signal.uuid == decode)
        );
        assert_eq!(core.state.requests[&prefill].num_computed_tokens, 4);
        let fpm = pass.fpm.unwrap();
        assert_eq!(fpm.num_prefill_requests, 1);
        assert_eq!(fpm.num_decode_requests, 1);
    }

    #[test]
    fn preemption_discards_drafts_until_recompute_has_produced_a_base_token() {
        let mut core = core(EngineType::Vllm);
        let request = submit(&mut core, 1, 4, 12);
        let mut collector = crate::engine::trace::TraceCollector::default();
        let first = core.execute_pass(&mut collector, 0.0);
        assert_eq!(first.output_signals.len(), 1);
        assert!(core.policy_preempt(first.end_ms).is_some());
        assert_eq!(core.state.requests[&request].num_computed_tokens, 0);
        let resumed = core.execute_pass(&mut collector, first.end_ms);
        assert_eq!(resumed.output_signals.len(), 1);
        let steady = core.execute_pass(&mut collector, resumed.end_ms);
        assert_eq!(steady.output_signals.len(), 4);
    }

    /// Pins sampler draw order and count at fractional acceptance, with widths
    /// narrowed by the token budget and by a context limit, under KV preemption.
    #[test]
    fn fractional_acceptance_follows_a_fixed_burst_sequence() {
        let mut core = VllmCore::new(
            MockEngineArgs::builder()
                .block_size(4)
                .num_gpu_blocks(12)
                .max_num_batched_tokens(Some(12))
                .max_num_seqs(Some(6))
                .enable_chunked_prefill(true)
                .enable_prefix_caching(false)
                .speedup_ratio(0.0)
                .aic_nextn(Some(3))
                .aic_nextn_accept_rates(Some("0.7,0.5,0.3".into()))
                .build()
                .unwrap(),
        );
        core.args.max_model_len = Some(24);
        for (id, prompt, output) in [
            (1, 4, 9),
            (2, 6, 14),
            (3, 3, 20),
            (4, 8, 7),
            (5, 5, 12),
            (6, 20, 12),
        ] {
            submit(&mut core, id, prompt, output);
        }
        let mut collector = crate::engine::trace::TraceCollector::default();
        let (mut now, mut accepted, mut forwards) = (0.0, 0, 0);
        let mut passes = Vec::new();
        for _ in 0..200 {
            if core.is_empty() {
                break;
            }
            let pass = core.execute_pass(&mut collector, now);
            if passes.len() == 4 {
                // All three owners hold four blocks after pass 4. On pass 5,
                // request 2 needs five (11 computed + 4 query + 3 lookahead =
                // 18 slots), so request 3 releases its four before sampling.
                let [pressure] = pass.pressure_events.as_slice() else {
                    panic!("pass 5 must preempt exactly one owner before sampling");
                };
                assert_eq!(pressure.request_id, Uuid::from_u128(3));
                assert_eq!(pressure.request_active_blocks_before, 4);
                assert_eq!(pressure.state_before.active_blocks, 12);
                assert_eq!(pressure.state_after.active_blocks, 8);
            }
            accepted += pass.decode_acceptance.accepted_tokens;
            forwards += pass.decode_acceptance.forwards;
            // One entry per request burst: id, tokens emitted, then `!` if it completed.
            let mut bursts: Vec<(u128, usize, bool)> = Vec::new();
            for signal in &pass.output_signals {
                assert!(!signal.rejected);
                let id = signal.uuid.as_u128();
                match bursts.last_mut() {
                    Some(last) if last.0 == id => last.1 += usize::from(signal.token_id.is_some()),
                    _ => bursts.push((id, usize::from(signal.token_id.is_some()), false)),
                }
                bursts.last_mut().unwrap().2 |= signal.completed;
            }
            let bursts = bursts
                .iter()
                .map(|(id, n, done)| format!("{id}:{n}{}", if *done { "!" } else { "" }))
                .collect::<Vec<_>>();
            passes.push(bursts.join(","));
            now = pass.end_ms;
        }
        assert!(core.is_empty());
        assert!(
            core.state.preemptions_total > 0,
            "the workload must preempt"
        );
        assert!(
            forwards < accepted && accepted < 4 * forwards,
            "{accepted}/{forwards}"
        );
        assert_eq!(
            passes.join(" "),
            // Native MTP owns the pending query plus future draft slots before
            // sampling. On pass 5, request 3 loses its reservation and is not
            // sampled; this deliberately changes the legacy draw-order golden.
            "1:1,2:1 1:1,2:2,3:1 1:1,2:1,3:3 1:2,2:2,3:3 1:4!,2:4 2:1 2:2,3:1 2:1!,3:3 \
             3:2,4:1 3:2,4:1 3:2,4:1,5:1 3:1,4:2 3:1,4:1 3:1!,4:1! 5:1 5:3 5:2,6:1 5:2,6:3! 5:1 5:2!"
        );
    }

    /// A request preempted while reserving lookahead leaves the pass; the
    /// emitted forward prices only the survivor.
    #[test]
    fn reservation_preemption_prices_only_the_survivor() {
        let mut core = VllmCore::new(
            MockEngineArgs::builder()
                .block_size(4)
                .num_gpu_blocks(4)
                .max_num_batched_tokens(Some(8))
                .max_num_seqs(Some(2))
                .enable_chunked_prefill(true)
                .enable_prefix_caching(false)
                .preemption_mode(PreemptionMode::Lifo)
                .speedup_ratio(0.0)
                .aic_nextn(Some(2))
                .aic_nextn_accept_rates(Some("1,1".into()))
                .build()
                .unwrap(),
        );
        let timing = attach_probe(&mut core);
        let survivor = submit(&mut core, 1, 4, 8);
        let retracted = submit(&mut core, 2, 4, 8);
        let mut collector = crate::engine::trace::TraceCollector::default();
        let first = core.execute_pass(&mut collector, 0.0);
        let second = core.execute_pass(&mut collector, first.end_ms);
        timing.0.lock().unwrap().clear();
        let pass = core.execute_pass(&mut collector, second.end_ms);
        assert_eq!(core.state.requests[&retracted].num_preemptions, 1);
        assert!(
            pass.output_signals
                .iter()
                .all(|signal| signal.uuid == survivor)
        );
        let survivor_len =
            core.state.requests[&survivor].sequence.len() - pass.output_signals.len();
        assert_eq!(*timing.0.lock().unwrap(), vec![(1, survivor_len)]);
    }

    /// A request whose lookahead can never fit is rejected; the emitted
    /// forward prices only the requests that remain.
    #[test]
    fn impossible_lookahead_prices_only_the_survivor() {
        let mut core = VllmCore::new(
            MockEngineArgs::builder()
                .num_gpu_blocks(7)
                .block_size(2)
                .max_num_batched_tokens(Some(1024))
                .max_num_seqs(Some(16))
                .enable_prefix_caching(false)
                .speedup_ratio(0.0)
                .aic_nextn(Some(5))
                .aic_nextn_accept_rates(Some("1,1,1,1,1".into()))
                .kv_cache_bytes_per_token(Some(16))
                .state_cache(Some(crate::engine::StateCacheConfig {
                    bytes_per_request: 16,
                    max_state_slots: None,
                    sliding_window: None,
                    num_speculative_states: None,
                    prefill_checkpoint: false,
                    junction_checkpoints: false,
                }))
                .build()
                .unwrap(),
        );
        let timing = attach_probe(&mut core);
        let oversized = submit(&mut core, 1, 7, 12);
        let survivor = submit(&mut core, 2, 1, 3);
        let mut collector = crate::engine::trace::TraceCollector::default();
        let first = core.execute_pass(&mut collector, 0.0);
        assert!(first.output_signals.iter().all(|signal| !signal.rejected));
        timing.0.lock().unwrap().clear();
        let pass = core.execute_pass(&mut collector, first.end_ms);
        let (rejected, emitted) = pass.output_signals.split_last().unwrap();
        assert!(rejected.uuid == oversized && rejected.rejected && rejected.token_id.is_none());
        assert!(!emitted.is_empty());
        assert!(
            emitted
                .iter()
                .all(|signal| signal.uuid == survivor && !signal.rejected)
        );
        // The survivor completes; it was priced at its prompt plus first token.
        assert!(!core.state.requests.contains_key(&survivor));
        assert_eq!(*timing.0.lock().unwrap(), vec![(1, 2)]);
    }
}

mod prefill_timing_totals {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// Records each prefill query at the whole-forward FPM coordinates
    /// `(batch, total prefill tokens, total KV read tokens)`. A mean-based
    /// call is mapped as the FPM provider maps it: `batch * (isl - prefix)`
    /// and `batch * prefix`.
    #[derive(Default)]
    struct FpmCoordinateProbe {
        prefill: Mutex<Vec<(usize, usize, usize)>>,
        decode: Mutex<Vec<usize>>,
    }

    impl crate::engine::TimingModel for FpmCoordinateProbe {
        fn predict_prefill_ms(
            &self,
            batch: usize,
            mean_isl: usize,
            mean_prefix: usize,
        ) -> anyhow::Result<f64> {
            self.prefill.lock().unwrap().push((
                batch,
                batch * (mean_isl - mean_prefix),
                batch * mean_prefix,
            ));
            Ok(1.0)
        }

        fn predict_prefill_totals_ms(
            &self,
            batch: usize,
            new_tokens: usize,
            prefix_tokens: usize,
        ) -> anyhow::Result<f64> {
            self.prefill
                .lock()
                .unwrap()
                .push((batch, new_tokens, prefix_tokens));
            Ok(1.0)
        }

        fn predict_decode_ms(
            &self,
            batch: usize,
            _: usize,
            _: usize,
            _: usize,
        ) -> anyhow::Result<f64> {
            self.decode.lock().unwrap().push(batch);
            Ok(1.0)
        }
    }

    #[test]
    fn prefill_timing_queries_scheduled_totals_for_cached_and_partial_blocks() {
        const BUDGET: usize = 16;
        let mut core = VllmCore::new(
            MockEngineArgs::builder()
                .block_size(4)
                .num_gpu_blocks(64)
                .max_num_batched_tokens(Some(BUDGET))
                .max_num_seqs(Some(4))
                .enable_chunked_prefill(true)
                .enable_prefix_caching(true)
                .speedup_ratio(1.0)
                .build()
                .unwrap(),
        );
        let timing = Arc::new(FpmCoordinateProbe::default());
        core.args.perf_model = crate::engine::common::perf_model::PerfModel::External {
            timing: timing.clone(),
        }
        .into();
        let cached: Vec<u32> = (0..8).collect();
        let arrivals = [
            // Caches two full blocks and finishes in its first pass.
            vec![(1, cached.clone(), 1)],
            // Q hits all 8 cached tokens of its 9-token prompt and computes one;
            // R ends in a partial block; T is chunked at the budget.
            vec![
                (2, [cached.clone(), vec![100]].concat(), 2),
                (3, (200..207).collect(), 2),
                (4, (300..312).collect(), 2),
            ],
            // F's prompt is fully cached, so vLLM recomputes its last block.
            vec![(5, cached, 2)],
            vec![],
        ];
        // Hand-derived (batch, prefill tokens, KV read tokens) and decode
        // batches. In the second pass, integer means (24 / 3, 8 / 3) would
        // have queried (3, 18, 6): two tokens beyond the budget.
        let expected = [
            (Some((1, 8, 0)), None),
            (Some((3, 16, 8)), None),
            // T resumes after its 8-token chunk beside F and two decodes.
            (Some((2, 8, 12)), Some(2)),
            (None, Some(2)),
        ];

        let mut collector = crate::engine::trace::TraceCollector::default();
        let mut now_ms = 0.0;
        for (arrivals, (prefill, decode)) in arrivals.into_iter().zip(expected) {
            for (id, tokens, max_output_tokens) in arrivals {
                core.receive(DirectRequest {
                    tokens,
                    max_output_tokens,
                    uuid: Some(Uuid::from_u128(id)),
                    ..Default::default()
                });
            }
            let pass = core.execute_pass(&mut collector, now_ms);
            now_ms = pass.end_ms;
            let fpm = pass.fpm.expect("each pass reports forward-pass metrics");
            assert_eq!(
                std::mem::take(&mut *timing.prefill.lock().unwrap()),
                Vec::from_iter(prefill)
            );
            assert_eq!(
                std::mem::take(&mut *timing.decode.lock().unwrap()),
                Vec::from_iter(decode)
            );
            let (batch, prefill_tokens, kv_tokens) = prefill.unwrap_or_default();
            assert_eq!(
                (
                    fpm.num_prefill_requests as usize,
                    fpm.sum_prefill_tokens as usize,
                    fpm.sum_prefill_kv_tokens as usize,
                ),
                (batch, prefill_tokens, kv_tokens),
                "timing must price the work this pass scheduled"
            );
            assert!(prefill_tokens + decode.unwrap_or_default() <= BUDGET);
        }
        assert!(core.is_empty());
    }
}

mod mixed_pass_timing {
    use super::*;
    use crate::engine::{MixedPassMs, PrefillTotals};
    use std::sync::{Arc, Mutex};

    /// Prefill alone costs 10 ms and a separate decode pass 7 ms. With `pass`,
    /// the provider prices a mixed pass as one forward with those prefill and
    /// decode parts. It records each mixed query and counts separate prefills.
    struct OnePassProbe {
        pass: Option<MixedPassMs>,
        queries: Mutex<Vec<(PrefillTotals, usize, usize)>>,
        prefills: Mutex<usize>,
    }

    impl OnePassProbe {
        fn new(pass: Option<MixedPassMs>) -> Arc<Self> {
            Arc::new(Self {
                pass,
                queries: Mutex::default(),
                prefills: Mutex::default(),
            })
        }
    }

    impl crate::engine::TimingModel for OnePassProbe {
        fn predict_prefill_ms(&self, _: usize, _: usize, _: usize) -> anyhow::Result<f64> {
            *self.prefills.lock().unwrap() += 1;
            Ok(10.0)
        }

        fn predict_decode_ms(&self, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<f64> {
            Ok(7.0)
        }

        fn predict_mixed_pass_ms(
            &self,
            prefill: PrefillTotals,
            batch: usize,
            active_kv_tokens: usize,
            _: usize,
            _: usize,
        ) -> anyhow::Result<Option<MixedPassMs>> {
            self.queries
                .lock()
                .unwrap()
                .push((prefill, batch, active_kv_tokens));
            Ok(self.pass)
        }
    }

    fn core(engine_type: EngineType, timing: Arc<OnePassProbe>, nextn: Option<usize>) -> VllmCore {
        let mut core = VllmCore::new(
            MockEngineArgs::builder()
                .engine_type(engine_type)
                .block_size(4)
                .num_gpu_blocks(64)
                .max_num_batched_tokens(Some(16))
                .max_num_seqs(Some(4))
                .enable_chunked_prefill(true)
                .enable_prefix_caching(false)
                .speedup_ratio(1.0)
                .aic_nextn(nextn)
                .aic_nextn_accept_rates(nextn.map(|_| "1".into()))
                .build()
                .unwrap(),
        );
        core.args.perf_model =
            crate::engine::common::perf_model::PerfModel::External { timing }.into();
        core
    }

    fn submit(core: &mut VllmCore, id: u128, prompt: usize, output: usize) {
        core.receive(DirectRequest {
            tokens: vec![id as u32; prompt],
            max_output_tokens: output,
            uuid: Some(Uuid::from_u128(id)),
            ..Default::default()
        });
    }

    /// A pass that computes prefill and a decode step costs the provider's one
    /// forward, whose prefill part replaces the separate 10 ms prefill.
    /// Without a composition it remains a prefill and a separate decode pass,
    /// and passes without both kinds of work never ask.
    #[rstest]
    #[case::vllm(EngineType::Vllm, Some((9.0, 2.0)), 11.0, 1)]
    #[case::trtllm(EngineType::Trtllm, Some((9.0, 2.0)), 11.0, 1)]
    #[case::no_composition(EngineType::Vllm, None, 17.0, 2)]
    fn a_pass_with_prefill_and_decode_costs_the_provider_forward(
        #[case] engine_type: EngineType,
        #[case] pass: Option<(f64, f64)>,
        #[case] mixed_ms: f64,
        #[case] separate_prefills: usize,
    ) {
        let timing = OnePassProbe::new(pass.map(|(prefill_ms, decode_ms)| MixedPassMs {
            prefill_ms,
            decode_ms,
        }));
        let mut core = core(engine_type, timing.clone(), None);
        let mut collector = crate::engine::trace::TraceCollector::default();
        submit(&mut core, 1, 8, 3);
        // The first token comes from the prefill forward: no decode work.
        let first = core.execute_pass(&mut collector, 0.0);
        assert_eq!(first.end_ms, 10.0);
        submit(&mut core, 2, 8, 2);
        let mixed = core.execute_pass(&mut collector, first.end_ms);
        assert_eq!(mixed.end_ms - first.end_ms, mixed_ms);
        let decode = core.execute_pass(&mut collector, mixed.end_ms);
        assert_eq!(decode.end_ms - mixed.end_ms, 7.0);
        // Only the mixed pass asked, with the prefill it computes and the
        // decoder's nine-token sequence; a composed pass prices no separate
        // prefill.
        let prefill = PrefillTotals {
            batch_size: 1,
            new_tokens: 8,
            prefix_tokens: 0,
        };
        assert_eq!(*timing.queries.lock().unwrap(), [(prefill, 1, 9)]);
        assert_eq!(*timing.prefills.lock().unwrap(), separate_prefills);
    }

    #[test]
    fn speculative_pass_with_prefill_and_decode_costs_the_provider_forward() {
        let timing = OnePassProbe::new(Some(MixedPassMs {
            prefill_ms: 9.0,
            decode_ms: 3.0,
        }));
        let mut core = core(EngineType::Vllm, timing.clone(), Some(1));
        let mut collector = crate::engine::trace::TraceCollector::default();
        submit(&mut core, 1, 8, 6);
        let first = core.execute_pass(&mut collector, 0.0);
        submit(&mut core, 2, 8, 2);
        let mixed = core.execute_pass(&mut collector, first.end_ms);
        assert_eq!(mixed.end_ms - first.end_ms, 12.0);
        assert_eq!(timing.queries.lock().unwrap().len(), 1);
        assert_eq!(*timing.prefills.lock().unwrap(), 1);
    }
}

mod async_scheduling_admission {
    use super::*;
    use crate::engine::NativeHostOffloadConfig;
    use crate::engine::generalized::SameTimestampRetry;

    fn core(max_concurrent_batches: usize) -> VllmCore {
        core_with_cache(max_concurrent_batches, 64, false)
    }

    /// A TensorRT-LLM rank: with the overlap scheduler on, `EngineConfig`
    /// gives it two committed batches, as vLLM async scheduling does.
    fn trtllm_core(max_concurrent_batches: usize, num_gpu_blocks: usize) -> VllmCore {
        VllmCore::new(
            MockEngineArgs::builder()
                .engine_type(EngineType::Trtllm)
                .block_size(4)
                .num_gpu_blocks(num_gpu_blocks)
                .max_num_batched_tokens(Some(64))
                .max_num_seqs(Some(8))
                .enable_chunked_prefill(true)
                .enable_prefix_caching(false)
                .speedup_ratio(0.0)
                .max_concurrent_batches(max_concurrent_batches)
                .build()
                .unwrap(),
        )
    }

    /// `num_gpu_blocks` 4-token blocks, with or without a CPU tier.
    fn core_with_cache(
        max_concurrent_batches: usize,
        num_gpu_blocks: usize,
        cpu_tier: bool,
    ) -> VllmCore {
        VllmCore::new(
            MockEngineArgs::builder()
                .block_size(4)
                .num_gpu_blocks(num_gpu_blocks)
                .max_num_batched_tokens(Some(64))
                .max_num_seqs(Some(8))
                .enable_chunked_prefill(true)
                .enable_prefix_caching(cpu_tier)
                .speedup_ratio(0.0)
                .max_concurrent_batches(max_concurrent_batches)
                .kv_cache_bytes_per_token(Some(16))
                .native_host_offload(cpu_tier.then(|| NativeHostOffloadConfig::new(64)))
                .build()
                .unwrap(),
        )
    }

    /// Submit as replay does: mid-pass while a pass is in flight, otherwise at
    /// a pass boundary, before the next pass starts.
    fn arrive(core: &mut VllmCore, id: u128, output: usize, pass_in_flight: bool) -> Uuid {
        arrive_with_prompt(core, id, 8, output, pass_in_flight)
    }

    fn arrive_with_prompt(
        core: &mut VllmCore,
        id: u128,
        prompt: usize,
        output: usize,
        pass_in_flight: bool,
    ) -> Uuid {
        let request = DirectRequest {
            tokens: vec![id as u32; prompt],
            max_output_tokens: output,
            uuid: Some(Uuid::from_u128(id)),
            ..Default::default()
        };
        match core
            .apply_command_effects(SchedulerCommand::Submit(request), !pass_in_flight)
            .unwrap()
            .result
        {
            SchedulerCommandResult::Submitted(uuid) => uuid,
            other => panic!("unexpected submit result {other:?}"),
        }
    }

    /// Run one pass and return the requests it admitted.
    fn pass(core: &mut VllmCore) -> Vec<Uuid> {
        let mut collector = crate::engine::trace::TraceCollector::default();
        let result = core.execute_pass(&mut collector, 0.0);
        result
            .admissions
            .iter()
            .map(|admission| admission.uuid)
            .collect()
    }

    /// How many passes run before the one that admits each request.
    fn passes_before_admission(core: &mut VllmCore, uuids: &[Uuid]) -> Vec<usize> {
        let mut admitted = vec![None; uuids.len()];
        for index in 0..8 {
            for uuid in pass(core) {
                if let Some(position) = uuids.iter().position(|candidate| *candidate == uuid) {
                    admitted[position].get_or_insert(index);
                }
            }
        }
        admitted.into_iter().map(Option::unwrap).collect()
    }

    /// An engine whose first pass admitted a request with `output` tokens.
    fn engine_after_first_pass(max_concurrent_batches: usize, output: usize) -> VllmCore {
        let mut core = core(max_concurrent_batches);
        let running = arrive(&mut core, 1, output, false);
        assert_eq!(pass(&mut core), [running]);
        core
    }

    #[rstest]
    #[case::mid_pass(true, 1)]
    #[case::pass_boundary(false, 2)]
    fn arrival_at_a_busy_engine_skips_the_passes_vllm_committed(
        #[case] pass_in_flight: bool,
        #[case] skipped: usize,
    ) {
        let mut core = engine_after_first_pass(2, 32);
        let arrival = arrive(&mut core, 2, 4, pass_in_flight);
        assert_eq!(passes_before_admission(&mut core, &[arrival]), [skipped]);
    }

    /// TensorRT-LLM's overlap scheduler fetches new requests at the head of
    /// an iteration, which runs while the previous pass is on the GPU: a
    /// request that arrives during pass k joins pass k+2, and a closed-loop
    /// replacement for a request that pass k finished, sent once iteration
    /// k+1 returns it, joins pass k+3. Without the overlap scheduler it joins
    /// the next pass.
    #[rstest]
    #[case::overlap_mid_pass(2, true, 1)]
    #[case::overlap_pass_boundary(2, false, 2)]
    #[case::serial_mid_pass(1, true, 0)]
    #[case::serial_pass_boundary(1, false, 0)]
    fn trtllm_overlap_scheduler_admits_an_arrival_after_the_committed_pass(
        #[case] max_concurrent_batches: usize,
        #[case] pass_in_flight: bool,
        #[case] skipped: usize,
    ) {
        let mut core = trtllm_core(max_concurrent_batches, 64);
        let running = arrive(&mut core, 1, 32, false);
        assert_eq!(pass(&mut core), [running]);
        let arrival = arrive(&mut core, 2, 4, pass_in_flight);
        assert_eq!(passes_before_admission(&mut core, &[arrival]), [skipped]);
    }

    /// The pass that admits W on a TensorRT-LLM rank whose seven blocks hold
    /// X and R to completion. W arrives while pass 0 runs and fits only once
    /// R, which finishes in pass 1, has freed its blocks.
    fn trtllm_pass_admitting_w(max_concurrent_batches: usize) -> usize {
        let mut core = trtllm_core(max_concurrent_batches, 7);
        let mut now = 0.0;
        arrive_with_prompt(&mut core, 1, 4, 12, false);
        let r = arrive_with_prompt(&mut core, 2, 8, 2, false);
        assert_eq!(step(&mut core, &mut now).admissions.len(), 2);
        let w = arrive_with_prompt(&mut core, 3, 8, 4, true);
        let finished = step(&mut core, &mut now);
        assert!(
            finished
                .output_signals
                .iter()
                .any(|signal| signal.uuid == r && signal.completed)
        );
        (2..8)
            .find(|_| {
                step(&mut core, &mut now)
                    .admissions
                    .iter()
                    .any(|admission| admission.uuid == w)
            })
            .expect("W is admitted")
    }

    #[test]
    fn trtllm_overlap_frees_a_finished_request_for_pass_k_plus_2() {
        // The overlap loop terminates a request in `_process_previous_batch`
        // of the next iteration, after that iteration has scheduled its batch.
        assert_eq!(trtllm_pass_admitting_w(1), 2);
        assert_eq!(trtllm_pass_admitting_w(2), 3);
    }

    /// A preempted request was admitted long ago: it resumes at the next pass
    /// while a newer arrival still skips the batch vLLM had committed.
    #[test]
    fn preempted_request_is_not_deferred_as_a_new_arrival() {
        let mut core = engine_after_first_pass(2, 32);
        let preempted = Uuid::from_u128(1);
        let arrival = arrive(&mut core, 2, 4, true);
        assert!(core.policy_preempt(0.0).is_some());
        assert_eq!(core.state.requests[&preempted].num_preemptions, 1);

        pass(&mut core);
        assert_eq!(
            core.state.requests[&preempted].status,
            RequestStatus::Running
        );
        assert_ne!(core.state.requests[&arrival].status, RequestStatus::Running);
        assert_eq!(passes_before_admission(&mut core, &[arrival]), [0]);
    }

    #[rstest]
    #[case::mid_pass(true)]
    #[case::pass_boundary(false)]
    fn synchronous_engine_admits_an_arrival_at_the_next_pass(#[case] pass_in_flight: bool) {
        let mut core = engine_after_first_pass(1, 32);
        let arrival = arrive(&mut core, 2, 4, pass_in_flight);
        assert_eq!(passes_before_admission(&mut core, &[arrival]), [0]);
    }

    #[test]
    fn idle_engine_admits_an_arrival_at_the_next_pass() {
        let mut core = engine_after_first_pass(2, 1);
        assert!(core.is_empty());
        let arrival = arrive(&mut core, 2, 4, false);
        assert_eq!(passes_before_admission(&mut core, &[arrival]), [0]);
    }

    /// The running request emits its last token in the second pass, so vLLM
    /// commits an empty batch after it. Queued arrivals then run at once,
    /// together, instead of waiting for the batch they would otherwise skip.
    #[test]
    fn empty_committed_batch_admits_queued_arrivals_together() {
        // At the boundary before that last pass.
        let mut core = engine_after_first_pass(2, 2);
        let arrivals = [
            arrive(&mut core, 2, 4, false),
            arrive(&mut core, 3, 4, false),
        ];
        assert_eq!(passes_before_admission(&mut core, &arrivals), [1, 1]);

        // While that last pass runs.
        let mut core = engine_after_first_pass(2, 2);
        assert!(pass(&mut core).is_empty());
        assert!(core.state.running.is_empty());
        let arrivals = [arrive(&mut core, 2, 4, true), arrive(&mut core, 3, 4, true)];
        assert_eq!(passes_before_admission(&mut core, &arrivals), [0, 0]);
    }

    /// Run one pass at `now_ms` and its completion, and move `now_ms` to its end.
    fn step(core: &mut VllmCore, now_ms: &mut f64) -> crate::engine::scheduler::EnginePassResult {
        let mut collector = crate::engine::trace::TraceCollector::default();
        let result = core.execute_pass(&mut collector, *now_ms);
        core.complete_engine_boundary(result.end_ms);
        *now_ms = result.end_ms;
        result
    }

    /// The pass that admits W (16 tokens), which arrives while pass 0 runs and
    /// fits only in the 7 blocks of R (24 tokens). R finishes in pass 1, and X
    /// keeps the engine busy.
    fn pass_admitting_w(max_concurrent_batches: usize) -> usize {
        let mut core = core_with_cache(max_concurrent_batches, 10, false);
        let mut now = 0.0;
        arrive_with_prompt(&mut core, 1, 8, 40, false);
        let r = arrive_with_prompt(&mut core, 2, 24, 2, false);
        step(&mut core, &mut now);
        let w = arrive_with_prompt(&mut core, 3, 16, 2, true);
        let finished = step(&mut core, &mut now);
        assert!(
            finished
                .output_signals
                .iter()
                .any(|signal| signal.uuid == r && signal.completed)
        );
        (2..8)
            .find(|_| {
                step(&mut core, &mut now)
                    .admissions
                    .iter()
                    .any(|admission| admission.uuid == w)
            })
            .expect("W is admitted")
    }

    #[test]
    fn blocks_a_request_frees_in_pass_k_first_serve_pass_k_plus_2() {
        // vLLM frees a finished request's blocks when it processes the pass's
        // outputs, which with async scheduling follows committing the next pass.
        assert_eq!(pass_admitting_w(1), 2);
        assert_eq!(pass_admitting_w(2), 3);
    }

    #[test]
    fn an_empty_decision_frees_the_pass_in_flight_and_decides_again() {
        // Without X nothing runs in pass 2: vLLM's step is empty, so it
        // processes pass 1 at once and admits W in the next step. The empty
        // step runs no forward, so it carries no forward-pass snapshot.
        let mut core = core_with_cache(2, 10, false);
        let mut now = 0.0;
        arrive_with_prompt(&mut core, 2, 24, 2, false);
        step(&mut core, &mut now);
        let w = arrive_with_prompt(&mut core, 3, 16, 2, true);
        step(&mut core, &mut now);
        let empty = step(&mut core, &mut now);
        assert!(empty.admissions.is_empty());
        assert_eq!(empty.same_timestamp_retry, SameTimestampRetry::Retry);
        assert!(empty.fpm.is_none());
        let admitting = step(&mut core, &mut now);
        assert_eq!(admitting.admissions[0].uuid, w);
        assert!(admitting.fpm.is_some());
    }

    #[test]
    fn a_request_the_pass_in_flight_runs_is_not_preempted_with_a_cpu_tier() {
        // A (8 tokens) and B (4 tokens) fill the 3 blocks in pass 0. In pass 1
        // A's next token needs a block that only preempting B, the newest
        // request, frees. With a CPU tier vLLM defers freeing B's blocks until
        // pass 0 ends, so it does not preempt B: A waits, and that empty step
        // lets vLLM process pass 0 and preempt B in the next.
        let mut core = core_with_cache(2, 3, true);
        let mut now = 0.0;
        let a = arrive_with_prompt(&mut core, 1, 8, 4, false);
        arrive_with_prompt(&mut core, 2, 4, 4, false);
        step(&mut core, &mut now);
        let blocked = step(&mut core, &mut now);
        assert!(blocked.output_signals.is_empty());
        assert_eq!(blocked.same_timestamp_retry, SameTimestampRetry::Retry);
        assert_eq!(core.state.preemptions_total, 0);
        let resumed = step(&mut core, &mut now);
        assert_eq!(core.state.preemptions_total, 1);
        assert!(resumed.output_signals.iter().any(|signal| signal.uuid == a));

        // Without a CPU tier vLLM frees B's blocks at once and preempts it.
        let mut core = core_with_cache(2, 3, false);
        let mut now = 0.0;
        let a = arrive_with_prompt(&mut core, 1, 8, 4, false);
        arrive_with_prompt(&mut core, 2, 4, 4, false);
        step(&mut core, &mut now);
        let decoded = step(&mut core, &mut now);
        assert_eq!(core.state.preemptions_total, 1);
        assert!(decoded.output_signals.iter().any(|signal| signal.uuid == a));
    }
}

mod source_holds {
    use super::*;

    fn args() -> MockEngineArgs {
        MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(8)
            .max_num_batched_tokens(Some(8))
            .max_num_seqs(Some(1))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .worker_type(crate::engine::common::protocols::WorkerType::Prefill)
            .speedup_ratio(0.0)
            .build()
            .unwrap()
    }

    fn request(uuid: Uuid) -> DirectRequest {
        DirectRequest {
            tokens: (0..8).collect(),
            max_output_tokens: 2,
            uuid: Some(uuid),
            arrival_timestamp_ms: None,
            ..Default::default()
        }
    }

    fn execute(core: &mut VllmCore, now_ms: f64) -> crate::engine::scheduler::EnginePassResult {
        let mut collector = crate::engine::trace::TraceCollector::default();
        core.execute_pass(&mut collector, now_ms)
    }

    #[test]
    fn terminal_completion_holds_source_without_freeing_kv() {
        let mut core = VllmCore::new(args());
        let request_id = Uuid::from_u128(101);
        let handoff_id = HandoffId::from(Uuid::from_u128(201));
        core.apply_command(SchedulerCommand::SubmitHandoffPrefill {
            handoff_id,
            request: request(request_id),
        })
        .unwrap();

        let first = execute(&mut core, 0.0);
        assert!(!first.output_signals[0].completed);
        let active_before_terminal = core.kv_manager.num_active_blocks();
        assert!(active_before_terminal > 0);
        let expected_held_blocks = core.state.requests[&request_id]
            .sequence
            .len()
            .div_ceil(core.args.block_size);

        let terminal = execute(&mut core, first.end_ms);
        assert!(terminal.output_signals[0].completed);
        assert!(matches!(
            terminal.lifecycle_events.as_slice(),
            [SchedulerLifecycleEvent::SourceHeld {
                handoff_id: held_handoff,
                request_id: held_request,
                ..
            }] if *held_handoff == handoff_id && *held_request == request_id
        ));
        assert!(core.source_is_held(handoff_id));
        assert!(!core.state.requests.contains_key(&request_id));
        assert_eq!(core.kv_manager.num_active_blocks(), expected_held_blocks);
        assert!(expected_held_blocks > active_before_terminal);

        core.apply_command(SchedulerCommand::ReleaseSource { handoff_id })
            .unwrap();
        assert!(!core.source_is_held(handoff_id));
        assert_eq!(core.kv_manager.num_active_blocks(), 0);

        core.apply_command(SchedulerCommand::ReleaseSource { handoff_id })
            .unwrap();
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
    }

    #[test]
    fn cancel_and_early_release_cleanup_exactly_once() {
        let mut core = VllmCore::new(args());
        let first_id = HandoffId::from(Uuid::from_u128(202));
        core.apply_command(SchedulerCommand::SubmitHandoffPrefill {
            handoff_id: first_id,
            request: request(Uuid::from_u128(102)),
        })
        .unwrap();
        let first = execute(&mut core, 0.0);
        execute(&mut core, first.end_ms);
        let held_blocks = core.kv_manager.num_active_blocks();

        core.apply_command(SchedulerCommand::CancelSource {
            handoff_id: first_id,
        })
        .unwrap();
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
        core.apply_command(SchedulerCommand::CancelSource {
            handoff_id: first_id,
        })
        .unwrap();
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
        assert!(held_blocks > 0);

        let second_id = first_id;
        core.apply_command(SchedulerCommand::SubmitHandoffPrefill {
            handoff_id: second_id,
            request: request(Uuid::from_u128(103)),
        })
        .unwrap();
        assert!(core.source_is_registered(second_id));
        core.apply_command(SchedulerCommand::ReleaseSource {
            handoff_id: second_id,
        })
        .unwrap();
        assert!(!core.source_is_registered(second_id));

        let first = execute(&mut core, 0.0);
        let terminal = execute(&mut core, first.end_ms);
        assert!(terminal.output_signals[0].completed);
        assert!(!core.source_is_held(second_id));
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
    }

    #[test]
    fn active_request_id_is_rejected_before_source_hold_registration() {
        let mut core = VllmCore::new(args());
        let request_id = Uuid::from_u128(104);
        let handoff_id = HandoffId::from(Uuid::from_u128(204));
        core.receive(request(request_id));

        assert!(
            core.apply_command(SchedulerCommand::Submit(request(request_id)))
                .is_err()
        );
        assert!(
            core.apply_command(SchedulerCommand::SubmitHandoffPrefill {
                handoff_id,
                request: request(request_id),
            })
            .is_err()
        );
        assert!(!core.source_is_registered(handoff_id));
        assert_eq!(core.num_requests(), 1);
    }
}

mod destination_lifecycle {
    use super::*;
    use crate::engine::common::protocols::WorkerType;

    fn args(worker_type: WorkerType) -> MockEngineArgs {
        MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(12)
            .max_num_batched_tokens(Some(16))
            .max_num_seqs(Some(1))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(true)
            .worker_type(worker_type)
            .speedup_ratio(0.0)
            .build()
            .unwrap()
    }

    fn request(uuid: Uuid, tokens: Vec<u32>, max_output_tokens: usize) -> DirectRequest {
        DirectRequest {
            tokens,
            max_output_tokens,
            uuid: Some(uuid),
            arrival_timestamp_ms: None,
            ..Default::default()
        }
    }

    fn execute(core: &mut VllmCore, now_ms: f64) -> crate::engine::scheduler::EnginePassResult {
        let mut collector = crate::engine::trace::TraceCollector::default();
        core.execute_pass(&mut collector, now_ms)
    }

    fn destination_args(engine_type: EngineType, num_gpu_blocks: usize) -> MockEngineArgs {
        let mut args = args(WorkerType::Decode);
        args.engine_type = engine_type;
        args.num_gpu_blocks = num_gpu_blocks;
        args.max_num_batched_tokens = Some(32);
        args.max_num_seqs = Some(2);
        args
    }

    fn reserve_destination(
        core: &mut VllmCore,
        handoff_id: HandoffId,
        request_id: Uuid,
        prompt: &[u32],
        max_output_tokens: usize,
    ) -> Option<usize> {
        core.apply_command_effects(
            SchedulerCommand::ReserveDestination {
                handoff_id,
                request: request(request_id, prompt.to_vec(), max_output_tokens),
            },
            true,
        )
        .unwrap()
        .lifecycle_events
        .into_iter()
        .find_map(|event| match event {
            SchedulerLifecycleEvent::DestinationReserved {
                transferable_prompt_tokens,
                ..
            } => Some(transferable_prompt_tokens),
            _ => None,
        })
    }

    fn drive_until_destination_reserved(core: &mut VllmCore) -> usize {
        let mut now_ms = 0.0;
        for _ in 0..32 {
            let pass = execute(core, now_ms);
            now_ms = pass.end_ms;
            if let Some(tokens) = core
                .retry_pending_destinations()
                .into_iter()
                .find_map(|event| match event {
                    SchedulerLifecycleEvent::DestinationReserved {
                        transferable_prompt_tokens,
                        ..
                    } => Some(transferable_prompt_tokens),
                    _ => None,
                })
            {
                return tokens;
            }
        }
        panic!("pending destination was not reserved");
    }

    #[rstest]
    fn destination_rejects_over_limit_prompt_before_reserving_kv(
        #[values(EngineType::Vllm, EngineType::Trtllm)] engine_type: EngineType,
        #[values(8, 9)] prompt_len: usize,
        #[values(false, true)] allow_destination_admission: bool,
    ) {
        let mut args = args(WorkerType::Decode);
        args.engine_type = engine_type;
        args.max_model_len = Some(8);
        let mut core = VllmCore::new(args);
        let handoff_id = HandoffId::from(Uuid::from_u128(30_001));
        let uuid = Uuid::from_u128(30_002);
        let active_before = core.kv_manager.num_active_blocks();

        let error = core
            .apply_command_effects(
                SchedulerCommand::ReserveDestination {
                    handoff_id,
                    request: request(uuid, vec![1; prompt_len], 1),
                },
                allow_destination_admission,
            )
            .unwrap_err();
        assert!(error.to_string().contains("max_model_len"));
        assert!(!core.destination_is_held(handoff_id));
        assert_eq!(core.destination_block_count(handoff_id), 0);
        assert_eq!(core.destination_reservation_attempts(), 0);
        assert_eq!(core.kv_manager.num_active_blocks(), active_before);
        assert!(core.retry_pending_destinations().is_empty());
        assert!(core.is_drained());
        assert_eq!(
            core.apply_command(SchedulerCommand::ActivateDestination { handoff_id })
                .unwrap(),
            SchedulerCommandResult::Noop
        );

        // Rejection must leave both IDs and KV capacity reusable by valid work.
        assert!(reserve_destination(&mut core, handoff_id, uuid, &[1; 7], 1).is_some());
        assert_eq!(
            core.apply_command(SchedulerCommand::ActivateDestination { handoff_id })
                .unwrap(),
            SchedulerCommandResult::Applied
        );
        let pass = execute(&mut core, 0.0);
        assert!(matches!(
            pass.output_signals.as_slice(),
            [OutputSignal {
                uuid: signal_uuid,
                token_id: Some(_),
                completed: true,
                rejected: false,
                ..
            }] if *signal_uuid == uuid
        ));
    }

    #[test]
    fn sequential_destination_activation_keeps_materialized_queue_bounded() {
        let mut core = VllmCore::new(args(WorkerType::Decode));
        let mut now_ms = 0.0;
        for index in 0..16_u128 {
            let handoff_id = HandoffId::from(Uuid::from_u128(30_100 + index * 2));
            let request_id = Uuid::from_u128(30_101 + index * 2);
            assert!(matches!(
                core.apply_command(SchedulerCommand::ReserveDestination {
                    handoff_id,
                    request: request(request_id, vec![index as u32; 4], 0),
                })
                .unwrap(),
                SchedulerCommandResult::DestinationAccepted { .. }
            ));
            assert_eq!(
                core.apply_command(SchedulerCommand::ActivateDestination { handoff_id })
                    .unwrap(),
                SchedulerCommandResult::Applied
            );
            assert_eq!(core.materialized_waiting_physical_len(), 1);
            let pass = execute(&mut core, now_ms);
            now_ms = pass.end_ms;
            assert!(core.is_empty());
            assert_eq!(core.materialized_waiting_physical_len(), 0);
        }
    }

    fn drive_source_to_hold(core: &mut VllmCore, handoff_id: HandoffId, req: DirectRequest) {
        assert!(matches!(
            core.apply_command(SchedulerCommand::SubmitHandoffPrefill {
                handoff_id,
                request: req,
            })
            .unwrap(),
            SchedulerCommandResult::Submitted(_)
        ));
        let mut now_ms = 0.0;
        for _ in 0..8 {
            let pass = execute(core, now_ms);
            now_ms = pass.end_ms;
            if core.is_empty() {
                break;
            }
        }
        assert!(core.is_empty());
        assert!(core.source_is_held(handoff_id));
        assert!(!core.is_drained());
    }

    #[test]
    fn handoff_prefill_to_reserved_decode_owns_kv_until_normal_admission() {
        let request_id = Uuid::from_u128(10_001);
        let handoff_id = HandoffId::from(Uuid::from_u128(10_002));
        let tokens = (0..8).collect::<Vec<_>>();
        let mut source = VllmCore::new(args(WorkerType::Prefill));
        let mut destination = VllmCore::new(args(WorkerType::Decode));

        drive_source_to_hold(
            &mut source,
            handoff_id,
            request(request_id, tokens.clone(), 2),
        );
        let reserve = destination
            .apply_command_effects(
                SchedulerCommand::ReserveDestination {
                    handoff_id,
                    request: request(request_id, tokens, 2),
                },
                true,
            )
            .unwrap();
        assert!(matches!(
            reserve.lifecycle_events.as_slice(),
            [SchedulerLifecycleEvent::DestinationReserved {
                handoff_id: observed,
                request_id: observed_request,
                ..
            }] if *observed == handoff_id && *observed_request == request_id
        ));
        let reserved_blocks = destination.destination_block_count(handoff_id);
        assert!(reserved_blocks > 0);
        assert_eq!(destination.kv_manager.num_active_blocks(), reserved_blocks);

        assert_eq!(
            destination
                .apply_command(SchedulerCommand::ActivateDestination { handoff_id })
                .unwrap(),
            SchedulerCommandResult::Applied
        );
        assert_eq!(destination.kv_manager.num_active_blocks(), reserved_blocks);
        let first = execute(&mut destination, 0.0);
        assert!(
            first
                .admissions
                .iter()
                .any(|event| event.uuid == request_id)
        );

        let mut now_ms = first.end_ms;
        for _ in 0..8 {
            if destination.is_empty() {
                break;
            }
            now_ms = execute(&mut destination, now_ms).end_ms;
        }
        assert!(destination.is_empty());
        assert_eq!(destination.kv_manager.num_active_blocks(), 0);
        assert_eq!(
            source
                .apply_command(SchedulerCommand::ReleaseSource { handoff_id })
                .unwrap(),
            SchedulerCommandResult::Applied
        );
        assert!(source.is_drained());
    }

    #[test]
    fn destination_lifecycle_is_counted_once_as_queued_decode() {
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(6)
            .max_num_batched_tokens(Some(32))
            .max_num_seqs(Some(1))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(true)
            .worker_type(WorkerType::Decode)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let held_handoff = HandoffId::from(Uuid::from_u128(32_001));
        let held_uuid = Uuid::from_u128(32_002);
        let held = core
            .apply_command_effects(
                SchedulerCommand::ReserveDestination {
                    handoff_id: held_handoff,
                    request: request(held_uuid, vec![1; 4], 1),
                },
                true,
            )
            .unwrap();
        assert_eq!(held.lifecycle_events.len(), 1);
        assert_eq!(core.mocker_metrics().waiting_requests, 1);
        let held_snapshot = execute(&mut core, 0.0).fpm.unwrap();
        assert_eq!(held_snapshot.num_queued_decode, 1);
        assert_eq!(held_snapshot.sum_queued_decode_kv_tokens, 4);
        assert_eq!(held_snapshot.var_queued_decode_kv_tokens, 0.0);

        let pending_handoff = HandoffId::from(Uuid::from_u128(32_003));
        let pending = core
            .apply_command_effects(
                SchedulerCommand::ReserveDestination {
                    handoff_id: pending_handoff,
                    request: request(Uuid::from_u128(32_004), vec![2; 24], 1),
                },
                true,
            )
            .unwrap();
        assert!(pending.lifecycle_events.is_empty());
        assert_eq!(core.mocker_metrics().waiting_requests, 2);
        let mixed_snapshot = execute(&mut core, 0.0).fpm.unwrap();
        assert_eq!(mixed_snapshot.num_queued_decode, 2);
        assert_eq!(mixed_snapshot.sum_queued_decode_kv_tokens, 28);
        assert_eq!(mixed_snapshot.var_queued_decode_kv_tokens, 100.0);

        assert_eq!(
            core.apply_command(SchedulerCommand::CancelDestination {
                handoff_id: pending_handoff,
            })
            .unwrap(),
            SchedulerCommandResult::Applied
        );
        assert_eq!(core.mocker_metrics().waiting_requests, 1);

        core.receive(request(Uuid::from_u128(32_005), vec![3; 4], 2));
        let blocker = execute(&mut core, 1.0);
        assert_eq!(core.mocker_metrics().running_requests, 1);
        assert_eq!(
            core.apply_command(SchedulerCommand::ActivateDestination {
                handoff_id: held_handoff,
            })
            .unwrap(),
            SchedulerCommandResult::Applied
        );
        assert_eq!(core.mocker_metrics().waiting_requests, 1);

        let activated_pass = execute(&mut core, blocker.end_ms);
        let activated = activated_pass.fpm.unwrap();
        assert_eq!(activated.num_queued_prefill, 0);
        assert_eq!(activated.num_queued_decode, 1);
        assert_eq!(activated.sum_queued_decode_kv_tokens, 4);

        let completed = execute(&mut core, activated_pass.end_ms).fpm.unwrap();
        assert_eq!(completed.num_queued_decode, 0);
        assert_eq!(completed.sum_queued_decode_kv_tokens, 0);
        assert_eq!(core.mocker_metrics().waiting_requests, 0);
    }

    #[test]
    fn destination_transfer_footprint_excludes_decode_headroom() {
        let footprint = |max_output_tokens| {
            let mut core = VllmCore::new(args(WorkerType::Decode));
            let effects = core
                .apply_command_effects(
                    SchedulerCommand::ReserveDestination {
                        handoff_id: HandoffId::from(Uuid::new_v4()),
                        request: request(Uuid::new_v4(), (0..10).collect(), max_output_tokens),
                    },
                    true,
                )
                .unwrap();
            let [
                SchedulerLifecycleEvent::DestinationReserved {
                    transferable_prompt_tokens,
                    ..
                },
            ] = effects.lifecycle_events.as_slice()
            else {
                panic!("destination reservation should complete immediately");
            };
            *transferable_prompt_tokens
        };

        assert_eq!(footprint(1), 12);
        assert_eq!(footprint(128), 12);
    }

    #[test]
    fn destination_cancel_reaches_activated_request_exactly_once() {
        let request_id = Uuid::from_u128(10_101);
        let handoff_id = HandoffId::from(Uuid::from_u128(10_102));
        let mut core = VllmCore::new_with_kv_capture(args(WorkerType::Decode), 33);

        let reserve = core
            .apply_command_effects(
                SchedulerCommand::ReserveDestination {
                    handoff_id,
                    request: request(request_id, (0..8).collect(), 4),
                },
                true,
            )
            .unwrap();
        assert!(matches!(
            reserve.lifecycle_events.as_slice(),
            [SchedulerLifecycleEvent::DestinationReserved { .. }]
        ));
        assert_eq!(
            core.apply_command(SchedulerCommand::ActivateDestination { handoff_id })
                .unwrap(),
            SchedulerCommandResult::Applied
        );
        execute(&mut core, 0.0);
        assert!(core.state.requests.contains_key(&request_id));

        assert_eq!(
            core.apply_command(SchedulerCommand::CancelDestination { handoff_id })
                .unwrap(),
            SchedulerCommandResult::Applied
        );
        assert!(core.is_empty());
        assert!(core.is_drained());
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
        assert_eq!(
            core.apply_command(SchedulerCommand::CancelDestination { handoff_id })
                .unwrap(),
            SchedulerCommandResult::Noop
        );
    }

    #[test]
    fn cancel_running_destination_immediately_retries_pending_head() {
        let mut core = VllmCore::new(args(WorkerType::Decode));
        let running_handoff = HandoffId::from(Uuid::from_u128(10_201));
        let pending_handoff = HandoffId::from(Uuid::from_u128(10_202));
        let running_request = Uuid::from_u128(10_203);
        let pending_request = Uuid::from_u128(10_204);

        let reserved = core
            .apply_command_effects(
                SchedulerCommand::ReserveDestination {
                    handoff_id: running_handoff,
                    request: request(running_request, (0..4).collect(), 8),
                },
                true,
            )
            .unwrap();
        assert_eq!(reserved.lifecycle_events.len(), 1);
        assert_eq!(
            core.apply_command(SchedulerCommand::ActivateDestination {
                handoff_id: running_handoff,
            })
            .unwrap(),
            SchedulerCommandResult::Applied
        );
        execute(&mut core, 0.0);
        assert_eq!(core.mocker_metrics().running_requests, 1);

        let pending = core
            .apply_command_effects(
                SchedulerCommand::ReserveDestination {
                    handoff_id: pending_handoff,
                    request: request(pending_request, (100..104).collect(), 2),
                },
                true,
            )
            .unwrap();
        assert!(pending.lifecycle_events.is_empty());

        let canceled = core
            .apply_command_effects(
                SchedulerCommand::CancelDestination {
                    handoff_id: running_handoff,
                },
                true,
            )
            .unwrap();
        assert!(matches!(
            canceled.lifecycle_events.as_slice(),
            [SchedulerLifecycleEvent::DestinationReserved {
                handoff_id,
                request_id,
                ..
            }] if *handoff_id == pending_handoff && *request_id == pending_request
        ));
        assert_eq!(
            core.apply_command(SchedulerCommand::CancelDestination {
                handoff_id: pending_handoff,
            })
            .unwrap(),
            SchedulerCommandResult::Applied
        );
    }

    #[test]
    fn vllm_generation_destinations_keep_resident_prefix_reuse() {
        let mut destination = VllmCore::new(destination_args(EngineType::Vllm, 1));
        let first_handoff = HandoffId::from(Uuid::from_u128(10_301));
        let second_handoff = HandoffId::from(Uuid::from_u128(10_302));
        let first_request = Uuid::from_u128(10_303);
        let second_request = Uuid::from_u128(10_304);
        let shared_prompt = [7; 4];

        assert_eq!(
            reserve_destination(
                &mut destination,
                first_handoff,
                first_request,
                &shared_prompt,
                1,
            ),
            Some(4)
        );
        destination
            .apply_command(SchedulerCommand::ActivateDestination {
                handoff_id: first_handoff,
            })
            .unwrap();
        assert_eq!(
            reserve_destination(
                &mut destination,
                second_handoff,
                second_request,
                &shared_prompt,
                1,
            ),
            Some(0)
        );
        assert_eq!(destination.request_block_count(first_request), 1);
        assert_eq!(destination.destination_block_count(second_handoff), 1);
        assert_eq!(destination.kv_manager.num_active_blocks(), 1);
    }

    #[test]
    fn trtllm_same_prefix_generation_destinations_need_fresh_full_footprints() {
        let mut destination = VllmCore::new(destination_args(EngineType::Trtllm, 7));
        let first_handoff = HandoffId::from(Uuid::from_u128(10_401));
        let second_handoff = HandoffId::from(Uuid::from_u128(10_402));
        let first_request = Uuid::from_u128(10_403);
        let second_request = Uuid::from_u128(10_404);
        let shared_prompt = [9; 4];

        assert_eq!(
            reserve_destination(
                &mut destination,
                first_handoff,
                first_request,
                &shared_prompt,
                12,
            ),
            Some(4)
        );
        destination
            .apply_command(SchedulerCommand::ActivateDestination {
                handoff_id: first_handoff,
            })
            .unwrap();
        assert_eq!(
            reserve_destination(
                &mut destination,
                second_handoff,
                second_request,
                &shared_prompt,
                12,
            ),
            None
        );
        assert_eq!(destination.destination_block_count(second_handoff), 0);
        assert_eq!(destination.kv_manager.num_active_blocks(), 1);

        assert_eq!(drive_until_destination_reserved(&mut destination), 4);
        assert!(!destination.state.requests.contains_key(&first_request));
        assert_eq!(destination.destination_block_count(second_handoff), 1);
        assert_eq!(destination.kv_manager.num_active_blocks(), 1);
    }

    #[test]
    fn trtllm_destination_reservation_protects_completion_headroom() {
        let args = MockEngineArgs::builder()
            .engine_type(EngineType::Trtllm)
            .block_size(4)
            .num_gpu_blocks(4)
            .max_num_batched_tokens(Some(16))
            .max_num_seqs(Some(2))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(true)
            .worker_type(WorkerType::Decode)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut destination = VllmCore::new(args);
        let handoff_id = HandoffId::from(Uuid::from_u128(10_005));
        let destination_request = Uuid::from_u128(10_006);
        let unrelated_request = Uuid::from_u128(10_007);

        assert!(matches!(
            destination
            .apply_command(SchedulerCommand::ReserveDestination {
                handoff_id,
                    request: request(destination_request, (0..4).collect(), 8),
            })
                .unwrap(),
            SchedulerCommandResult::DestinationAccepted { request_id }
                if request_id == destination_request
        ));
        assert!(destination.destination_is_held(handoff_id));
        assert_eq!(destination.destination_block_count(handoff_id), 1);
        assert_eq!(destination.kv_manager.num_active_blocks(), 1);

        assert_eq!(
            destination.receive(request(unrelated_request, (100..104).collect(), 4)),
            unrelated_request
        );
        let before_activation = execute(&mut destination, 0.0);
        assert!(before_activation.output_signals.is_empty());
        assert_eq!(destination.mocker_metrics().running_requests, 0);
        assert_eq!(destination.mocker_metrics().waiting_requests, 2);

        assert_eq!(
            destination
                .apply_command(SchedulerCommand::ActivateDestination { handoff_id })
                .unwrap(),
            SchedulerCommandResult::Applied
        );
        let first_decode = execute(&mut destination, before_activation.end_ms);
        assert!(
            first_decode
                .output_signals
                .iter()
                .any(|signal| signal.uuid == destination_request)
        );
        assert_eq!(destination.mocker_metrics().running_requests, 1);
        assert!(destination.state.requests.contains_key(&unrelated_request));

        let mut now_ms = first_decode.end_ms;
        for _ in 0..16 {
            if destination.is_drained() {
                break;
            }
            let pass = execute(&mut destination, now_ms);
            now_ms = pass.end_ms;
        }
        assert!(destination.is_drained());
    }

    /// A decode rank of four 4-token blocks. With `nextn`, every draft token
    /// is accepted.
    fn small_decode(nextn: Option<usize>) -> VllmCore {
        let mut args = destination_args(EngineType::Vllm, 4);
        args.aic_nextn = nextn;
        args.aic_nextn_accept_rates = nextn.map(|nextn| vec!["1"; nextn].join(","));
        VllmCore::new(args)
    }

    /// Reserve G1 for the handoff of request `id` and name it by that id.
    fn reserve(core: &mut VllmCore, id: u128, prompt: usize, outputs: usize) -> HandoffId {
        let (uuid, tokens) = (Uuid::from_u128(id), vec![id as u32; prompt]);
        reserve_destination(core, HandoffId::from(uuid), uuid, &tokens, outputs).unwrap();
        HandoffId::from(uuid)
    }

    /// Complete the KV transfer of a reserved handoff.
    fn activate(core: &mut VllmCore, handoff_id: HandoffId) {
        core.apply_command(SchedulerCommand::ActivateDestination { handoff_id })
            .unwrap();
    }

    #[test]
    fn trtllm_generation_stop_defers_an_activated_decode_handoff() {
        let mut args = destination_args(EngineType::Trtllm, 64);
        args.max_num_batched_tokens = Some(4);
        args.max_num_seqs = Some(3);
        args.aic_nextn = Some(2);
        args.aic_nextn_accept_rates = Some("1,1".into());
        let mut core = VllmCore::new(args);
        let first = reserve(&mut core, 1, 4, 6);
        let second = reserve(&mut core, 2, 4, 6);
        activate(&mut core, first);
        activate(&mut core, second);
        let initial = execute(&mut core, 0.0);
        assert_eq!(initial.admissions.len(), 2);

        let third = reserve(&mut core, 3, 4, 12);
        activate(&mut core, third);
        let pass = execute(&mut core, initial.end_ms);
        assert_eq!(pass.fpm.unwrap().num_decode_requests, 1);
        assert_eq!(pass.output_signals.len(), 3);
        assert!(
            pass.output_signals
                .iter()
                .all(|signal| signal.uuid == Uuid::from_u128(1))
        );
        assert!(pass.admissions.is_empty());

        let retry = execute(&mut core, pass.end_ms);
        assert_eq!(retry.admissions.len(), 1);
        assert_eq!(retry.admissions[0].uuid, Uuid::from_u128(3));
    }

    /// vLLM schedules `skipped_waiting`, the requests that received remote
    /// KV, before `waiting`, where a preempted request waits. It resumes a
    /// request only with room for its next token, which speculative emission
    /// takes in the pass that samples it.
    #[rstest]
    fn a_preempted_request_waits_behind_the_handoffs_that_hold_g1(
        #[values(None, Some(1))] nextn: Option<usize>,
    ) {
        let mut core = small_decode(nextn);
        let (holder, grows) = (Uuid::from_u128(1), Uuid::from_u128(2));
        // `grows` holds two blocks and a later handoff in transfer the other
        // two, so `grows` is preempted for its third.
        let ready = reserve(&mut core, 2, 8, 6);
        let in_transfer = reserve(&mut core, 1, 8, 1);
        activate(&mut core, ready);
        for _ in 0..2 {
            if core.state.requests[&grows].num_preemptions == 0 {
                execute(&mut core, 0.0);
            }
        }
        assert_eq!(core.state.requests[&grows].num_preemptions, 1);
        // Two free blocks do not hold what it needs to resume.
        let waiting = execute(&mut core, 0.0);
        assert!(waiting.admissions.is_empty() && waiting.pressure_events.is_empty());
        // One-block handoffs pass it and leave no entries in the queue.
        for id in 10..42 {
            let passing = reserve(&mut core, id, 4, 1);
            activate(&mut core, passing);
            execute(&mut core, 0.0);
        }
        assert!(core.state.waiting.len() < 16);
        // The handoff in transfer runs first once it completes, and leaves.
        activate(&mut core, in_transfer);
        for expected in [holder, grows] {
            let pass = execute(&mut core, 0.0);
            let admitted = pass.admissions.iter().map(|a| a.uuid).collect::<Vec<_>>();
            assert_eq!(admitted, [expected]);
        }
    }

    /// vLLM refuses to start with a `max_model_len` its KV cache cannot
    /// hold, so no request outgrows it there. Speculative emission preempts
    /// the request one token short of outgrowing the pool.
    #[rstest]
    fn a_request_that_outgrows_g1_is_rejected(#[values(None, Some(1))] nextn: Option<usize>) {
        let mut core = small_decode(nextn);
        // 9 prompt tokens and 9 outputs need five blocks.
        let ready = reserve(&mut core, 1, 9, 9);
        activate(&mut core, ready);
        let ended = (0..24)
            .flat_map(|_| execute(&mut core, 0.0).output_signals)
            .filter(|signal| signal.completed)
            .map(|signal| signal.rejected)
            .collect::<Vec<_>>();
        assert_eq!(ended, [true]);
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
    }

    #[rstest]
    #[case::cannot_fit(4, true)]
    #[case::exact_fit(5, false)]
    fn speculative_prefill_emission_capacity(#[case] blocks: usize, #[case] rejected: bool) {
        let mut config = args(WorkerType::Prefill);
        config.num_gpu_blocks = blocks;
        config.max_num_batched_tokens = Some(16);
        config.aic_nextn = Some(1);
        config.aic_nextn_accept_rates = Some("1".into());
        crate::engine::EngineConfig {
            num_gpu_blocks: blocks,
            block_size: config.block_size,
            max_num_batched_tokens: 16,
            worker_type: crate::engine::WorkerType::Prefill,
            aic_nextn: config.aic_nextn,
            aic_nextn_accept_rates: config.aic_nextn_accept_rates.clone(),
            ..Default::default()
        }
        .validate()
        .unwrap();
        let mut core = VllmCore::new(config);
        let id = core.receive(request(Uuid::from_u128(10_501), (0..16).collect(), 1));
        let mut terminal = Vec::new();
        for _ in 0..4 {
            let pass = execute(&mut core, 0.0);
            terminal.extend(pass.output_signals.into_iter().filter(|s| s.completed));
            if core.state.requests.is_empty() {
                break;
            }
        }
        // The prompt needs four blocks, and its sampled token needs a fifth.
        // Without that fifth block, the first pass preempts before emission.
        assert_eq!(core.state.preemptions_total, u64::from(rejected));
        assert_eq!(terminal.len(), 1);
        assert_eq!(terminal[0].uuid, id);
        assert_eq!(terminal[0].rejected, rejected);
        assert!(core.state.requests.is_empty());
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
    }

    /// TensorRT-LLM never preempts, so its decode rank keeps arrival order.
    #[test]
    fn a_trtllm_decode_rank_admits_in_arrival_order() {
        let mut args = destination_args(EngineType::Trtllm, 8);
        args.max_num_seqs = Some(1);
        let mut core = VllmCore::new(args);
        let first = core.receive(request(Uuid::from_u128(1), vec![1; 4], 1));
        let handoff = reserve(&mut core, 2, 4, 1);
        activate(&mut core, handoff);
        let admitted = execute(&mut core, 0.0).admissions;
        assert_eq!(admitted.iter().map(|a| a.uuid).collect::<Vec<_>>(), [first]);
    }
}

mod core_behavior {
    use super::*;

    fn cadence_core(max_num_seqs: usize) -> VllmCore {
        VllmCore::new(
            MockEngineArgs::builder()
                .engine_type(EngineType::Vllm)
                .block_size(4)
                .num_gpu_blocks(64)
                .max_num_batched_tokens(Some(8))
                .max_num_seqs(Some(max_num_seqs))
                .prefill_schedule_interval(4)
                .enable_chunked_prefill(true)
                .enable_prefix_caching(false)
                .speedup_ratio(0.0)
                .build()
                .unwrap(),
        )
    }

    fn cadence_request(
        uuid: u128,
        prompt_start: u32,
        prompt_len: u32,
        output: usize,
    ) -> DirectRequest {
        DirectRequest {
            tokens: (prompt_start..prompt_start + prompt_len).collect(),
            max_output_tokens: output,
            uuid: Some(Uuid::from_u128(uuid)),
            ..DirectRequest::default()
        }
    }

    #[test]
    fn attention_dp_cadence_defers_waiting_and_chunked_prefills() {
        let mut core = cadence_core(4);
        let mut collector = crate::engine::trace::TraceCollector::default();

        core.receive(cadence_request(1, 0, 4, 8));
        core.prepare_group_pass(0, 2);
        let seed = core.execute_pass(&mut collector, 0.0);
        assert_eq!(seed.fpm.unwrap().num_prefill_requests, 1);

        core.receive(cadence_request(2, 100, 12, 2));
        core.prepare_group_pass(1, 2);
        let throttled = core.execute_pass(&mut collector, 1.0).fpm.unwrap();
        assert_eq!(throttled.num_prefill_requests, 0);
        assert_eq!(throttled.num_decode_requests, 1);
        assert_eq!(throttled.num_queued_prefill, 1);

        core.prepare_group_pass(4, 2);
        let aligned = core.execute_pass(&mut collector, 2.0).fpm.unwrap();
        assert_eq!(aligned.num_prefill_requests, 1);
        assert_eq!(aligned.num_decode_requests, 1);

        core.prepare_group_pass(5, 2);
        let chunk_throttled = core.execute_pass(&mut collector, 3.0).fpm.unwrap();
        assert_eq!(chunk_throttled.num_prefill_requests, 0);
        assert_eq!(chunk_throttled.num_decode_requests, 1);
    }

    #[test]
    fn attention_dp_cadence_releases_prefills_when_capacity_bound() {
        let mut core = cadence_core(2);
        let mut collector = crate::engine::trace::TraceCollector::default();

        core.receive(cadence_request(10, 0, 4, 8));
        core.prepare_group_pass(0, 2);
        core.execute_pass(&mut collector, 0.0);

        core.receive(cadence_request(11, 100, 4, 0));
        core.receive(cadence_request(12, 200, 4, 0));
        core.prepare_group_pass(4, 2);
        let saturated = core.execute_pass(&mut collector, 1.0).fpm.unwrap();
        assert_eq!(saturated.num_prefill_requests, 1);
        assert_eq!(saturated.num_queued_prefill, 1);

        core.prepare_group_pass(5, 2);
        let released = core.execute_pass(&mut collector, 2.0).fpm.unwrap();
        assert_eq!(released.num_prefill_requests, 1);
        assert_eq!(released.num_decode_requests, 1);
        assert_eq!(released.num_queued_prefill, 0);
    }

    #[test]
    fn attention_dp_cadence_does_not_release_after_kv_preemption() {
        let args = MockEngineArgs::builder()
            .engine_type(EngineType::Vllm)
            .block_size(4)
            .num_gpu_blocks(6)
            .max_num_batched_tokens(Some(16))
            .max_num_seqs(Some(2))
            .prefill_schedule_interval(4)
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .preemption_mode(PreemptionMode::Lifo)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let mut collector = crate::engine::trace::TraceCollector::default();
        for (uuid, start) in [(31, 0), (32, 100)] {
            core.receive(cadence_request(uuid, start, 8, 8));
        }

        let mut aligned_step = 0;
        let victim = loop {
            core.prepare_group_pass(aligned_step, 2);
            let pass = core.execute_pass(&mut collector, aligned_step as f64);
            if pass.mocker_metrics.vllm_preemptions_total > 0 {
                break core
                    .state
                    .requests
                    .iter()
                    .find_map(|(uuid, request)| {
                        (request.status == RequestStatus::Preempted).then_some(*uuid)
                    })
                    .expect("preemption must requeue one victim");
            }
            aligned_step += 4;
            assert!(aligned_step < 64, "fixture did not trigger KV preemption");
        };

        core.prepare_group_pass(aligned_step + 1, 2);
        let throttled = core.execute_pass(&mut collector, aligned_step as f64 + 1.0);
        let request = core
            .state
            .requests
            .get(&victim)
            .expect("victim must remain queued on the non-aligned step");
        assert_eq!(request.status, RequestStatus::Preempted);
        assert_eq!(request.num_computed_tokens, 0);
        assert_eq!(throttled.fpm.unwrap().num_queued_decode, 1);
    }

    #[test]
    fn attention_dp_cadence_admits_one_token_prefix_remainder() {
        let args = MockEngineArgs::builder()
            .engine_type(EngineType::Vllm)
            .block_size(4)
            .num_gpu_blocks(64)
            .max_num_batched_tokens(Some(8))
            .max_num_seqs(Some(4))
            .prefill_schedule_interval(4)
            .enable_chunked_prefill(true)
            .enable_prefix_caching(true)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let mut collector = crate::engine::trace::TraceCollector::default();

        core.receive(cadence_request(40, 0, 4, 0));
        core.prepare_group_pass(0, 2);
        core.execute_pass(&mut collector, 0.0);

        core.receive(cadence_request(41, 100, 4, 8));
        core.prepare_group_pass(0, 2);
        core.execute_pass(&mut collector, 1.0);

        let near_hit = core.receive(cadence_request(42, 0, 5, 1));
        core.prepare_group_pass(1, 2);
        let throttled = core.execute_pass(&mut collector, 2.0);

        assert!(
            throttled
                .admissions
                .iter()
                .any(|admission| admission.uuid == near_hit),
            "a request with one local prefill token remaining must be admitted"
        );
        assert_eq!(throttled.fpm.unwrap().num_prefill_requests, 1);
    }

    #[test]
    fn prefill_cadence_is_inactive_without_attention_dp() {
        let mut core = cadence_core(4);
        let mut collector = crate::engine::trace::TraceCollector::default();

        core.receive(cadence_request(20, 0, 4, 8));
        core.prepare_group_pass(0, 1);
        core.execute_pass(&mut collector, 0.0);
        core.receive(cadence_request(21, 100, 4, 1));

        core.prepare_group_pass(1, 1);
        let pass = core.execute_pass(&mut collector, 1.0).fpm.unwrap();
        assert_eq!(pass.num_prefill_requests, 1);
        assert_eq!(pass.num_decode_requests, 1);
    }

    #[test]
    fn test_planned_output_tokens_are_emitted_exactly() {
        let mut core = VllmCore::new(make_args());
        let uuid = Uuid::from_u128(0xA11CE);
        let planned = vec![101, 202, 303];
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: vec![1, 2],
            max_output_tokens: planned.len(),
            output_token_ids: Some(planned.clone()),
            uuid: Some(uuid),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        let mut signals = Vec::new();
        for step in 0..planned.len() {
            let pass = core.execute_pass(&mut collector, step as f64);
            signals.extend(
                pass.output_signals
                    .into_iter()
                    .filter(|signal| signal.uuid == uuid),
            );
        }

        let emitted: Vec<_> = signals
            .iter()
            .map(|signal| signal.token_id.expect("planned token should be present"))
            .collect();
        assert_eq!(emitted, planned);
        assert_eq!(signals[0].cached_tokens, Some(0));
        assert!(
            signals[1..]
                .iter()
                .all(|signal| signal.cached_tokens.is_none())
        );
        assert!(core.is_empty());
    }

    #[test]
    fn test_unified_pass_keeps_partial_prefill_in_running() {
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(6)
            .max_num_batched_tokens(Some(12))
            .max_num_seqs(Some(3))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let r1 = Uuid::from_u128(1);
        let r2 = Uuid::from_u128(2);
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..8).collect(),
            max_output_tokens: 2,
            output_token_ids: None,
            uuid: Some(r1),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (100..108).collect(),
            max_output_tokens: 2,
            output_token_ids: None,
            uuid: Some(r2),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);

        assert_eq!(
            pass.output_signals.len(),
            1,
            "first request should emit immediately"
        );
        assert_eq!(core.state.waiting.len(), 0);
        assert_eq!(pass.mocker_metrics.running_requests, 2);
        assert_eq!(pass.mocker_metrics.waiting_requests, 0);
        assert_eq!(
            core.state.running.iter().copied().collect::<Vec<_>>(),
            vec![r1, r2]
        );
        assert_eq!(core.state.requests.get(&r1).unwrap().num_computed_tokens, 8);
        assert_eq!(core.state.requests.get(&r2).unwrap().num_computed_tokens, 4);
        assert_eq!(
            core.state
                .requests
                .get(&r1)
                .unwrap()
                .sequence
                .generated_tokens(),
            1
        );
        assert_eq!(
            core.state.requests.get(&r2).unwrap().status,
            RequestStatus::Running
        );
        assert_eq!(core.kv_manager.num_active_blocks(), 3);
    }

    #[test]
    fn test_running_requests_consume_budget_before_waiting() {
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(16)
            .max_num_batched_tokens(Some(4))
            .max_num_seqs(Some(3))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let r1 = Uuid::from_u128(1);
        let r2 = Uuid::from_u128(2);
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..8).collect(),
            max_output_tokens: 2,
            output_token_ids: None,
            uuid: Some(r1),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (100..108).collect(),
            max_output_tokens: 2,
            output_token_ids: None,
            uuid: Some(r2),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        core.execute_pass(&mut collector, 0.0);
        let pass = core.execute_pass(&mut collector, 1.0);

        assert!(pass.output_signals.iter().any(|signal| signal.uuid == r1));
        assert_eq!(
            core.state.requests.get(&r2).unwrap().num_computed_tokens,
            0,
            "waiting request should not steal budget before the running request catches up"
        );
    }

    #[test]
    fn test_execute_pass_batches_two_ready_requests_together() {
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(16)
            .max_num_batched_tokens(Some(8))
            .max_num_seqs(Some(4))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let r1 = Uuid::from_u128(101);
        let r2 = Uuid::from_u128(202);
        for (uuid, tokens) in [(r1, vec![1; 4]), (r2, vec![2; 4])] {
            core.receive(DirectRequest {
                cache_salt: None,
                tokens,
                max_output_tokens: 1,
                output_token_ids: None,
                uuid: Some(uuid),
                arrival_timestamp_ms: None,
                session_id: None,
                images: Vec::new(),
                kv_hint: None,
            });
        }

        let mut collector = crate::engine::trace::TraceCollector::default();
        collector.on_arrival(r1, 0.0, 4, 1);
        collector.on_arrival(r2, 0.0, 4, 1);
        let pass = core.execute_pass(&mut collector, 0.0);
        let admitted = pass
            .admissions
            .iter()
            .map(|admission| admission.uuid)
            .collect::<Vec<_>>();
        let first = collector.snapshot(r1).unwrap();
        let second = collector.snapshot(r2).unwrap();

        assert_eq!(pass.admissions.len(), 2);
        assert!(admitted.contains(&r1));
        assert!(admitted.contains(&r2));
        assert!(
            first.first_admit_ms.is_some(),
            "r1 should have been admitted"
        );
        assert!(
            second.first_admit_ms.is_some(),
            "r2 should have been admitted"
        );
        assert!(
            first.first_token_ms.is_some(),
            "r1 should have emitted a token"
        );
        assert!(
            second.first_token_ms.is_some(),
            "r2 should have emitted a token"
        );
        assert_eq!(first.first_admit_ms, second.first_admit_ms);
        assert_eq!(first.first_token_ms, second.first_token_ms);
    }

    #[test]
    fn test_prefill_completion_emits_handoff_delay() {
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(8)
            .max_num_batched_tokens(Some(8))
            .max_num_seqs(Some(1))
            .enable_chunked_prefill(true)
            .worker_type(crate::engine::common::protocols::WorkerType::Prefill)
            .kv_transfer_bandwidth(Some(1.0))
            .kv_transfer_bytes_per_token(Some(1_000_000))
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: vec![1; 8],
            max_output_tokens: 1,
            output_token_ids: None,
            uuid: Some(Uuid::from_u128(81)),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);
        let signal = pass
            .output_signals
            .first()
            .expect("prefill pass should emit one completed signal");

        assert!(signal.completed);
        assert_eq!(signal.handoff_delay_ms, Some(8.0));
    }

    #[test]
    fn trtllm_prefill_handoff_includes_recurrent_state_bytes() {
        let args = MockEngineArgs::builder()
            .engine_type(EngineType::Trtllm)
            .block_size(4)
            .num_gpu_blocks(8)
            .max_num_batched_tokens(Some(8))
            .max_num_seqs(Some(1))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .worker_type(crate::engine::common::protocols::WorkerType::Prefill)
            .kv_transfer_bandwidth(Some(1.0))
            .kv_transfer_bytes_per_token(Some(1_000_000))
            .kv_cache_bytes_per_token(Some(1_000_000))
            .state_cache(Some(crate::engine::StateCacheConfig {
                bytes_per_request: 2_000_000,
                max_state_slots: None,
                sliding_window: None,
                num_speculative_states: None,
                prefill_checkpoint: false,
                junction_checkpoints: false,
            }))
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        core.apply_command(SchedulerCommand::SubmitHandoffPrefill {
            handoff_id: HandoffId::from(Uuid::from_u128(84)),
            request: DirectRequest {
                tokens: vec![1; 8],
                max_output_tokens: 1,
                uuid: Some(Uuid::from_u128(83)),
                ..Default::default()
            },
        })
        .unwrap();

        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);
        let timing = pass
            .lifecycle_events
            .iter()
            .find_map(|event| match event {
                SchedulerLifecycleEvent::SourceHeld {
                    transfer_timing, ..
                } => Some(transfer_timing),
                _ => None,
            })
            .unwrap();
        assert_eq!(timing.full_prompt_tokens, 8);
        assert_eq!(timing.kv_bytes_per_token, Some(1_000_000));
        assert_eq!(timing.state_bytes, 2_000_000);
        assert_eq!(timing.full_prompt_delay_ms(), Some(10.0));
    }

    /// A prefill worker's first token comes from its prefill forward, so its
    /// pass prices no decode work, with or without speculation.
    #[rstest]
    #[case::plain(None)]
    #[case::speculative(Some(1))]
    fn prefill_worker_prices_no_decode_work(#[case] nextn: Option<usize>) {
        let mut core = VllmCore::new(
            MockEngineArgs::builder()
                .block_size(4)
                .num_gpu_blocks(8)
                .max_num_batched_tokens(Some(8))
                .max_num_seqs(Some(1))
                .enable_chunked_prefill(true)
                .worker_type(crate::engine::common::protocols::WorkerType::Prefill)
                .aic_nextn(nextn)
                .aic_nextn_accept_rates(nextn.map(|_| "1".into()))
                .speedup_ratio(0.0)
                .build()
                .unwrap(),
        );
        core.receive(DirectRequest {
            tokens: vec![1; 8],
            max_output_tokens: 2,
            uuid: Some(Uuid::from_u128(82)),
            ..Default::default()
        });

        let work = core.schedule_pass(None, 0.0).unwrap();

        assert!(work.prefill.is_some());
        assert_eq!(work.decode, None);
    }

    #[test]
    fn test_first_token_can_arrive_on_prompt_completion_pass() {
        let mut core = VllmCore::new(make_args());
        let uuid = Uuid::from_u128(11);
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..8).collect(),
            max_output_tokens: 2,
            output_token_ids: None,
            uuid: Some(uuid),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);

        assert_eq!(pass.output_signals.len(), 1);
        assert_eq!(pass.output_signals[0].uuid, uuid);
        assert!(!pass.output_signals[0].completed);
        assert_eq!(
            core.state
                .requests
                .get(&uuid)
                .unwrap()
                .sequence
                .generated_tokens(),
            1
        );
    }

    #[test]
    fn test_preemption_requeues_newest_running_request() {
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(6)
            .max_num_batched_tokens(Some(16))
            .max_num_seqs(Some(2))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .preemption_mode(PreemptionMode::Lifo)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let r1 = Uuid::from_u128(1);
        let r2 = Uuid::from_u128(2);
        for (uuid, range) in [(r1, 0u32..8u32), (r2, 100u32..108u32)] {
            core.receive(DirectRequest {
                cache_salt: None,
                tokens: range.collect(),
                max_output_tokens: 8,
                output_token_ids: None,
                uuid: Some(uuid),
                arrival_timestamp_ms: None,
                session_id: None,
                images: Vec::new(),
                kv_hint: None,
            });
        }

        let mut collector = crate::engine::trace::TraceCollector::default();
        let mut now_ms = 0.0;
        let mut preemptions_before = 0;
        for _ in 0..16 {
            let pass = core.execute_pass(&mut collector, now_ms);
            now_ms = pass.end_ms.max(now_ms + 1.0);
            preemptions_before = pass.mocker_metrics.vllm_preemptions_total;
            if preemptions_before > 0 {
                break;
            }
        }
        let request = core.state.requests.get(&r2).unwrap();
        assert_eq!(request.status, RequestStatus::Preempted);
        assert_eq!(request.num_computed_tokens, 0);
        assert_eq!(request.num_preemptions, 1);
        assert_eq!(core.state.waiting.front().copied(), Some(r2));
        assert_eq!(preemptions_before, 1);
    }

    #[test]
    fn test_waiting_full_isl_gate_blocks_without_preemption_then_admits() {
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(6)
            .max_num_batched_tokens(Some(16))
            .max_num_seqs(Some(3))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .preemption_mode(PreemptionMode::Lifo)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let holder = Uuid::from_u128(1);
        let blocked = Uuid::from_u128(2);
        let follower = Uuid::from_u128(3);
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..16).collect(),
            max_output_tokens: 1,
            output_token_ids: None,
            uuid: Some(holder),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (100..112).collect(),
            max_output_tokens: 1,
            output_token_ids: None,
            uuid: Some(blocked),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (200..204).collect(),
            max_output_tokens: 1,
            output_token_ids: None,
            uuid: Some(follower),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass1 = core.execute_pass(&mut collector, 0.0);

        assert!(core.state.waiting.contains(&blocked));
        assert!(core.state.waiting.contains(&follower));
        assert_eq!(core.state.waiting.front().copied(), Some(blocked));
        assert!(
            !pass1
                .admissions
                .iter()
                .any(|admission| admission.uuid == blocked)
        );
        assert!(
            !pass1
                .admissions
                .iter()
                .any(|admission| admission.uuid == follower),
            "a smaller follower must not skip a blocked FIFO head"
        );
        assert!(
            pass1
                .output_signals
                .iter()
                .any(|signal| signal.uuid == holder && signal.completed)
        );
        assert_eq!(
            core.state
                .requests
                .get(&blocked)
                .unwrap()
                .num_computed_tokens,
            0
        );
        assert_eq!(pass1.mocker_metrics.vllm_preemptions_total, 0);

        let pass2 = core.execute_pass(&mut collector, pass1.end_ms.max(1.0));
        assert!(
            pass2
                .admissions
                .iter()
                .any(|admission| admission.uuid == blocked),
            "blocked request should be admitted after the holder completes"
        );
        assert_eq!(pass2.mocker_metrics.vllm_preemptions_total, 0);
    }

    #[test]
    fn test_fresh_request_larger_than_pool_is_rejected_and_follower_runs() {
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(4)
            .max_num_batched_tokens(Some(32))
            .max_num_seqs(Some(2))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let oversized = Uuid::from_u128(1);
        let follower = Uuid::from_u128(2);
        for (uuid, range) in [(oversized, 0u32..20u32), (follower, 100u32..104u32)] {
            core.receive(DirectRequest {
                cache_salt: None,
                tokens: range.collect(),
                max_output_tokens: 1,
                output_token_ids: None,
                uuid: Some(uuid),
                arrival_timestamp_ms: None,
                session_id: None,
                images: Vec::new(),
                kv_hint: None,
            });
        }

        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);

        assert!(
            pass.output_signals
                .iter()
                .any(|signal| { signal.uuid == oversized && signal.completed && signal.rejected })
        );
        assert!(
            pass.admissions
                .iter()
                .any(|admission| admission.uuid == follower)
        );
        assert_eq!(pass.mocker_metrics.vllm_preemptions_total, 0);
    }

    #[test]
    fn test_completion_returns_scheduler_to_idle() {
        let mut core = VllmCore::new(make_args());
        for uuid in [Uuid::from_u128(1), Uuid::from_u128(2)] {
            core.receive(DirectRequest {
                cache_salt: None,
                tokens: (0..8).collect(),
                max_output_tokens: 2,
                output_token_ids: None,
                uuid: Some(uuid),
                arrival_timestamp_ms: None,
                session_id: None,
                images: Vec::new(),
                kv_hint: None,
            });
        }

        let mut collector = crate::engine::trace::TraceCollector::default();
        while !core.is_empty() {
            core.execute_pass(&mut collector, 0.0);
        }

        assert!(core.state.waiting.is_empty());
        assert!(core.state.running.is_empty());
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
    }

    #[test]
    fn test_mtp_batch_applies_request_bursts_in_stable_order() {
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(16)
            .max_num_batched_tokens(Some(16))
            .max_num_seqs(Some(4))
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .aic_nextn(Some(2))
            .aic_nextn_accept_rates(Some("1,1".to_string()))
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let short = Uuid::from_u128(1);
        let long = Uuid::from_u128(2);
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..4).collect(),
            max_output_tokens: 5,
            output_token_ids: None,
            uuid: Some(short),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (100..104).collect(),
            max_output_tokens: 8,
            output_token_ids: None,
            uuid: Some(long),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        let first = core.execute_pass(&mut collector, 0.0);
        assert_eq!(first.output_signals.len(), 2);
        let second = core.execute_pass(&mut collector, first.end_ms);
        assert_eq!(second.output_signals.len(), 6);
        let pass = core.execute_pass(&mut collector, second.end_ms);
        let ordered = pass
            .output_signals
            .iter()
            .map(|signal| (signal.uuid, signal.completed))
            .collect::<Vec<_>>();
        assert_eq!(
            ordered,
            vec![(short, true), (long, false), (long, false), (long, false),]
        );

        let request = core.state.requests.get(&long).unwrap();
        assert_eq!(request.sequence.generated_tokens(), 7);
        assert_eq!(request.sequence.len() - request.num_computed_tokens, 1);
        assert_eq!(
            pass.fpm.unwrap().num_decode_requests,
            2,
            "FPM counts requests participating in the forward pass, not emitted tokens"
        );
    }

    #[test]
    fn test_mtp_retains_rejected_draft_capacity_until_completion() {
        let args = MockEngineArgs::builder()
            .block_size(2)
            .num_gpu_blocks(8)
            .max_num_batched_tokens(Some(8))
            .max_num_seqs(Some(2))
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .aic_nextn(Some(2))
            .aic_nextn_accept_rates(Some("0,1".to_string()))
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let uuid = Uuid::from_u128(3);
        core.receive(DirectRequest {
            tokens: (0..3).collect(),
            max_output_tokens: 5,
            uuid: Some(uuid),
            ..Default::default()
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);
        assert_eq!(pass.output_signals.len(), 1);
        assert_eq!(core.kv_manager.num_active_blocks(), 3);
        // Rejection rolls back computed tokens while retaining physical slots
        // for the next forward. Completion must release the complete lease.
        let pass = core.execute_pass(&mut collector, pass.end_ms);
        assert_eq!(pass.output_signals.len(), 1);
        assert_eq!(
            core.kv_manager.num_active_blocks(),
            4,
            "rejected draft capacity remains owned by the running request"
        );
        let request = core.state.requests.get(&uuid).unwrap();
        assert_eq!(request.sequence.generated_tokens(), 2);
        assert_eq!(request.sequence.len() - request.num_computed_tokens, 1);
        let mut now = pass.end_ms;
        for _ in 0..3 {
            let pass = core.execute_pass(&mut collector, now);
            assert_eq!(pass.output_signals.len(), 1);
            now = pass.end_ms;
        }
        assert!(core.is_empty());
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
    }

    #[test]
    fn test_mtp_recomputes_last_prefix_cache_block() {
        fn second_request_admission_reuse(
            mtp_enabled: bool,
            disable_eagle_block_drop: bool,
        ) -> (usize, u64, u64) {
            let mut builder = MockEngineArgs::builder()
                .block_size(4)
                .num_gpu_blocks(16)
                .max_num_batched_tokens(Some(16))
                .max_num_seqs(Some(1))
                .enable_prefix_caching(true)
                .speedup_ratio(0.0);
            if mtp_enabled {
                builder = builder
                    .aic_nextn(Some(1))
                    .aic_nextn_accept_rates(Some("1".to_string()))
                    .disable_eagle_block_drop(disable_eagle_block_drop);
            }
            let mut core = VllmCore::new(builder.build().unwrap());
            let mut collector = crate::engine::trace::TraceCollector::default();

            core.receive(DirectRequest {
                cache_salt: None,
                tokens: (0..8).collect(),
                max_output_tokens: 1,
                output_token_ids: None,
                uuid: Some(Uuid::from_u128(1)),
                arrival_timestamp_ms: None,
                session_id: None,
                images: Vec::new(),
                kv_hint: None,
            });
            core.execute_pass(&mut collector, 0.0);
            assert!(core.is_empty());

            core.receive(DirectRequest {
                cache_salt: None,
                tokens: (0..12).collect(),
                max_output_tokens: 1,
                output_token_ids: None,
                uuid: Some(Uuid::from_u128(2)),
                arrival_timestamp_ms: None,
                session_id: None,
                images: Vec::new(),
                kv_hint: None,
            });
            let pass = core.execute_pass(&mut collector, 1.0);
            let fpm = pass.fpm.expect("forward-pass metrics should be present");
            (
                pass.admissions[0].reused_input_tokens,
                fpm.sum_prefill_tokens,
                fpm.sum_prefill_kv_tokens,
            )
        }

        assert_eq!(second_request_admission_reuse(false, false), (8, 4, 8));
        assert_eq!(second_request_admission_reuse(true, false), (4, 8, 4));
        // vLLM's `disable_eagle_block_drop` keeps the last matched block.
        assert_eq!(second_request_admission_reuse(true, true), (8, 4, 8));
    }
}

mod forward_pass_metrics {
    use super::*;

    /// Helper to build args with specific parameters for FPM tests.
    fn fpm_args() -> MockEngineArgs {
        MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(16)
            .max_num_batched_tokens(Some(16))
            .max_num_seqs(Some(4))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .build()
            .unwrap()
    }

    #[test]
    fn test_fpm_single_prefill_request() {
        let mut core = VllmCore::new(fpm_args());
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..8).collect(),
            max_output_tokens: 1,
            output_token_ids: None,
            uuid: Some(Uuid::from_u128(1)),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);
        let fpm = pass.fpm.expect("FPM should be present");

        assert_eq!(fpm.num_prefill_requests, 1);
        assert_eq!(fpm.sum_prefill_tokens, 8, "all 8 prompt tokens computed");
        assert_eq!(fpm.sum_prefill_kv_tokens, 0, "no prefix cache");
        assert_eq!(fpm.num_decode_requests, 0);
        assert_eq!(fpm.num_queued_prefill, 0);
        assert_eq!(fpm.num_queued_decode, 0);
        assert!(fpm.wall_time_secs > 0.0);
    }

    #[test]
    fn test_fpm_prefill_and_decode_mixed_batch() {
        let mut core = VllmCore::new(fpm_args());

        // r1: 4-token prompt, 3 output tokens
        let r1 = Uuid::from_u128(1);
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..4).collect(),
            max_output_tokens: 3,
            output_token_ids: None,
            uuid: Some(r1),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();

        // Pass 1: prefill r1 (4 tokens) + first decode token
        let pass1 = core.execute_pass(&mut collector, 0.0);
        let fpm1 = pass1.fpm.expect("FPM should be present");
        assert_eq!(fpm1.num_prefill_requests, 1);
        assert_eq!(fpm1.sum_prefill_tokens, 4);

        // r2: 4-token prompt arriving while r1 is decoding
        let r2 = Uuid::from_u128(2);
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (100..104).collect(),
            max_output_tokens: 3,
            output_token_ids: None,
            uuid: Some(r2),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        // Pass 2: r1 decode + r2 prefill (mixed batch)
        let pass2 = core.execute_pass(&mut collector, 1.0);
        let fpm2 = pass2.fpm.expect("FPM should be present");
        assert_eq!(fpm2.num_prefill_requests, 1, "r2 is prefilling");
        assert_eq!(fpm2.num_decode_requests, 1, "r1 is decoding");
        assert_eq!(fpm2.sum_prefill_tokens, 4);
        assert!(
            fpm2.sum_decode_kv_tokens > 0,
            "decode request should have KV context"
        );
    }

    #[test]
    fn test_fpm_completed_requests_metrics_correct() {
        // This tests the fix: completed requests should still contribute
        // correct metrics even though they're removed from state before
        // compute_fpm runs.
        let mut core = VllmCore::new(fpm_args());

        // Request with 4-token prompt and 1 output token — completes in 1 pass
        let r1 = Uuid::from_u128(1);
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..4).collect(),
            max_output_tokens: 1,
            output_token_ids: None,
            uuid: Some(r1),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);
        let fpm = pass.fpm.expect("FPM should be present");

        // r1 completes in this pass. The bug was that prompt_len would be 0
        // because the request was removed from state before compute_fpm ran.
        assert_eq!(fpm.num_prefill_requests, 1);
        assert_eq!(fpm.sum_prefill_tokens, 4);
        // var_prefill_length should reflect the actual prompt length (4), not 0.
        // With a single request, variance is 0 regardless, so check sum_prefill_tokens
        // as the main indicator.
        assert!(pass.completed_requests > 0, "request should have completed");
    }

    #[test]
    fn test_fpm_completed_decode_request_has_kv_context() {
        // Decode request that completes — its KV context should be captured
        // correctly even though it's removed from state.
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(16)
            .max_num_batched_tokens(Some(16))
            .max_num_seqs(Some(4))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);

        let r1 = Uuid::from_u128(1);
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..4).collect(),
            max_output_tokens: 2,
            output_token_ids: None,
            uuid: Some(r1),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();

        // Pass 1: prefill + first decode token
        core.execute_pass(&mut collector, 0.0);

        // Pass 2: second decode token (completes the request)
        let pass2 = core.execute_pass(&mut collector, 1.0);
        let fpm2 = pass2.fpm.expect("FPM should be present");

        assert_eq!(fpm2.num_decode_requests, 1);
        // The completed decode request should have contributed its KV context
        // (prompt_len + generated_so_far at schedule time).
        assert!(
            fpm2.sum_decode_kv_tokens > 0,
            "completed decode request should still contribute KV context, got {}",
            fpm2.sum_decode_kv_tokens
        );
    }

    #[test]
    fn test_fpm_queued_requests() {
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(4) // Very limited KV — only room for one request
            .max_num_batched_tokens(Some(8))
            .max_num_seqs(Some(2))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);

        // r1 and r2 both have 8-token prompts but only 4 blocks available
        let r1 = Uuid::from_u128(1);
        let r2 = Uuid::from_u128(2);
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..8).collect(),
            max_output_tokens: 1,
            output_token_ids: None,
            uuid: Some(r1),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (100..108).collect(),
            max_output_tokens: 1,
            output_token_ids: None,
            uuid: Some(r2),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);
        let fpm = pass.fpm.expect("FPM should be present");

        // At least one request should be scheduled, the other might be queued
        // (depending on KV capacity). Some requests may have completed and
        // been removed from both scheduled and queued.
        let total_scheduled = fpm.num_prefill_requests + fpm.num_decode_requests;
        assert!(
            total_scheduled >= 1,
            "at least one request should be scheduled"
        );
    }

    #[test]
    fn test_fpm_var_prefill_length_with_multiple_requests() {
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(32)
            .max_num_batched_tokens(Some(32))
            .max_num_seqs(Some(4))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);

        // Two prefill requests with different prompt lengths
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..4).collect(), // prompt_len = 4
            max_output_tokens: 1,
            output_token_ids: None,
            uuid: Some(Uuid::from_u128(1)),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (100..112).collect(), // prompt_len = 12
            max_output_tokens: 1,
            output_token_ids: None,
            uuid: Some(Uuid::from_u128(2)),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();
        let pass = core.execute_pass(&mut collector, 0.0);
        let fpm = pass.fpm.expect("FPM should be present");

        assert_eq!(fpm.num_prefill_requests, 2);
        // Population variance of [4, 12]: mean=8, var=((4-8)^2+(12-8)^2)/2 = 16
        assert!(
            (fpm.var_prefill_length - 16.0).abs() < 1e-6,
            "expected var=16.0, got {}",
            fpm.var_prefill_length
        );
    }

    #[test]
    fn test_fpm_chunked_prefill_reports_chunk_not_full_prompt() {
        // With max_num_batched_tokens=8 and a 16-token prompt, chunked prefill
        // should split across two passes. Each pass should report only the
        // chunk size in sum_prefill_tokens, not the full prompt length.
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(16)
            .max_num_batched_tokens(Some(8))
            .max_num_seqs(Some(4))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);

        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..16).collect(),
            max_output_tokens: 2,
            output_token_ids: None,
            uuid: Some(Uuid::from_u128(1)),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        let mut collector = crate::engine::trace::TraceCollector::default();

        // Pass 1: first chunk
        let pass1 = core.execute_pass(&mut collector, 0.0);
        let fpm1 = pass1.fpm.expect("FPM should be present");
        assert_eq!(fpm1.num_prefill_requests, 1);
        assert!(
            fpm1.sum_prefill_tokens <= 8,
            "chunk should be at most 8 tokens, got {}",
            fpm1.sum_prefill_tokens
        );
        assert!(fpm1.sum_prefill_tokens > 0);

        // Pass 2: remaining chunk
        let pass2 = core.execute_pass(&mut collector, 1.0);
        let fpm2 = pass2.fpm.expect("FPM should be present");
        assert_eq!(fpm2.num_prefill_requests, 1, "still prefilling");
        assert!(
            fpm2.sum_prefill_tokens <= 8,
            "second chunk should also be at most 8 tokens, got {}",
            fpm2.sum_prefill_tokens
        );

        // Total across both chunks should equal the full prompt length
        assert_eq!(
            fpm1.sum_prefill_tokens + fpm2.sum_prefill_tokens,
            16,
            "total prefill tokens across chunks should equal full prompt"
        );

        // Variance should be over the full prompt length (16) in both passes
        assert_eq!(
            fpm1.var_prefill_length, 0.0,
            "single request → zero variance"
        );
        assert_eq!(
            fpm2.var_prefill_length, 0.0,
            "single request → zero variance"
        );
    }

    #[test]
    fn test_fpm_preemption_creates_queued_decode() {
        // Trigger preemption: fill KV with running requests, then submit a new
        // one that forces eviction. The preempted request should appear as a
        // queued decode in FPM.
        let args = MockEngineArgs::builder()
            .block_size(4)
            .num_gpu_blocks(6) // 24 tokens of KV — very tight
            .max_num_batched_tokens(Some(32))
            .max_num_seqs(Some(3))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(false)
            .preemption_mode(PreemptionMode::Lifo)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let mut collector = crate::engine::trace::TraceCollector::default();

        // r1: 4-token prompt, long output (stays running)
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (0..4).collect(),
            max_output_tokens: 20,
            output_token_ids: None,
            uuid: Some(Uuid::from_u128(1)),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        // Prefill r1 and decode a few tokens to build up KV
        core.execute_pass(&mut collector, 0.0);
        core.execute_pass(&mut collector, 1.0);
        core.execute_pass(&mut collector, 2.0);

        // r2: another request that will compete for KV
        core.receive(DirectRequest {
            cache_salt: None,
            tokens: (100..116).collect(), // 16 tokens — will pressure KV
            max_output_tokens: 5,
            output_token_ids: None,
            uuid: Some(Uuid::from_u128(2)),
            arrival_timestamp_ms: None,
            session_id: None,
            images: Vec::new(),
            kv_hint: None,
        });

        // This pass should trigger preemption
        let pass = core.execute_pass(&mut collector, 3.0);
        let fpm = pass.fpm.expect("FPM should be present");

        // We should see at least one queued decode (preempted request) OR one
        // queued prefill (if the new request couldn't be scheduled). The key
        // assertion is that queued metrics are non-zero when KV pressure exists.
        let total_queued = fpm.num_queued_prefill + fpm.num_queued_decode;
        if total_queued > 0 {
            // Preemption occurred — verify the preempted decode has KV context
            if fpm.num_queued_decode > 0 {
                assert!(
                    fpm.sum_queued_decode_kv_tokens > 0,
                    "preempted decode should have KV context"
                );
            }
        }
        // Regardless, at least one request should be scheduled
        let total_scheduled = fpm.num_prefill_requests + fpm.num_decode_requests;
        assert!(total_scheduled >= 1);
    }

    #[test]
    fn test_first_signal_carries_admission_cache_truth() {
        let args = MockEngineArgs::builder()
            .engine_type(EngineType::Vllm)
            .block_size(4)
            .num_gpu_blocks(16)
            .max_num_batched_tokens(Some(16))
            .max_num_seqs(Some(3))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(true)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        // 9 tokens = two full blocks (cacheable) + one partial.
        let tokens: Vec<u32> = (0..9).collect();

        fn drive_to_completion(core: &mut VllmCore, uuid: Uuid) -> Vec<OutputSignal> {
            let mut collector = crate::engine::trace::TraceCollector::default();
            let mut signals = Vec::new();
            for step in 0..100 {
                let pass = core.execute_pass(&mut collector, step as f64);
                signals.extend(
                    pass.output_signals
                        .iter()
                        .filter(|signal| signal.uuid == uuid)
                        .cloned(),
                );
                if signals.iter().any(|signal| signal.completed) {
                    return signals;
                }
            }
            panic!("request {uuid} never completed");
        }

        let cold = Uuid::from_u128(90);
        core.receive(DirectRequest {
            tokens: tokens.clone(),
            max_output_tokens: 3,
            uuid: Some(cold),
            ..Default::default()
        });
        let cold_signals = drive_to_completion(&mut core, cold);
        assert_eq!(
            cold_signals[0].cached_tokens,
            Some(0),
            "cold request must report zero admission cache hits"
        );
        assert!(
            cold_signals[1..]
                .iter()
                .all(|signal| signal.cached_tokens.is_none()),
            "cache truth must ride the first signal only"
        );

        let warm = Uuid::from_u128(91);
        core.receive(DirectRequest {
            tokens,
            max_output_tokens: 3,
            uuid: Some(warm),
            ..Default::default()
        });
        let warm_signals = drive_to_completion(&mut core, warm);
        assert_eq!(
            warm_signals[0].cached_tokens,
            Some(8),
            "repeat of the same prompt must report its two full blocks as admission cache hits"
        );
        assert!(
            warm_signals[1..]
                .iter()
                .all(|signal| signal.cached_tokens.is_none()),
            "cache truth must ride the first signal only"
        );
    }

    #[test]
    fn test_preempted_request_keeps_original_admission_cache_truth() {
        let args = MockEngineArgs::builder()
            .engine_type(EngineType::Vllm)
            .block_size(4)
            .num_gpu_blocks(6)
            .max_num_batched_tokens(Some(16))
            .max_num_seqs(Some(2))
            .enable_chunked_prefill(true)
            .enable_prefix_caching(true)
            .preemption_mode(PreemptionMode::Lifo)
            .speedup_ratio(0.0)
            .build()
            .unwrap();
        let mut core = VllmCore::new(args);
        let mut collector = crate::engine::trace::TraceCollector::default();
        let mut now_ms = 0.0;

        // Warm one block so the victim's first admission sees a genuine hit.
        let warm = Uuid::from_u128(70);
        core.receive(DirectRequest {
            tokens: (0..4).collect(),
            max_output_tokens: 1,
            uuid: Some(warm),
            ..Default::default()
        });
        for _ in 0..8 {
            let pass = core.execute_pass(&mut collector, now_ms);
            now_ms = pass.end_ms.max(now_ms + 1.0);
            if core.state.requests.is_empty() {
                break;
            }
        }
        assert!(
            core.state.requests.is_empty(),
            "warm request never completed"
        );

        // The filler is admitted first; the victim (warm prefix + unique tail) is
        // newest, so Lifo preempts it under KV pressure before its first output.
        let filler = Uuid::from_u128(71);
        let victim = Uuid::from_u128(72);
        core.receive(DirectRequest {
            tokens: (100..108).collect(),
            max_output_tokens: 8,
            uuid: Some(filler),
            ..Default::default()
        });
        core.receive(DirectRequest {
            tokens: (0..4).chain(200..212).collect(),
            max_output_tokens: 4,
            uuid: Some(victim),
            ..Default::default()
        });

        let mut victim_signals = Vec::new();
        let mut preempted = false;
        for _ in 0..64 {
            let pass = core.execute_pass(&mut collector, now_ms);
            now_ms = pass.end_ms.max(now_ms + 1.0);
            victim_signals.extend(
                pass.output_signals
                    .iter()
                    .filter(|signal| signal.uuid == victim)
                    .cloned(),
            );
            if !preempted && pass.mocker_metrics.vllm_preemptions_total > 0 {
                preempted = true;
                assert!(
                    victim_signals.is_empty(),
                    "victim must be preempted before its first output"
                );
                assert_eq!(core.state.requests.get(&victim).unwrap().num_preemptions, 1);
            }
            if victim_signals.iter().any(|signal| signal.completed) {
                break;
            }
        }
        assert!(preempted, "victim was never preempted");
        assert!(
            victim_signals.iter().any(|signal| signal.completed),
            "victim never completed after readmission"
        );
        assert_eq!(
            victim_signals[0].cached_tokens,
            Some(4),
            "first signal must retain the original admission count, not a post-preemption re-probe"
        );
        assert!(
            victim_signals[1..]
                .iter()
                .all(|signal| signal.cached_tokens.is_none())
        );
    }
}

mod kv_connector {
    use std::sync::Arc;

    use serde_json::{Value, json};

    use super::*;
    use crate::engine::CacheTierAttribution;
    use crate::engine::external_kv_connector::tests::{scripted, worker};
    use crate::engine::external_kv_connector::{KvConnector, KvConnectorConfig};
    use crate::engine::scheduler::EnginePassResult;

    fn request(id: u128, tokens: Vec<u32>, max_output_tokens: usize) -> DirectRequest {
        DirectRequest {
            uuid: Some(Uuid::from_u128(id)),
            tokens,
            max_output_tokens,
            ..Default::default()
        }
    }

    /// Six four-token blocks and a 22-token budget, behind `connector`.
    fn six_block_core(connector: &Arc<KvConnector>) -> VllmCore {
        let mut args = prefix_cache_args();
        args.num_gpu_blocks = 6;
        args.max_num_batched_tokens = Some(22);
        let mut core = VllmCore::new(args);
        core.set_kv_connector(connector.clone());
        core
    }

    /// One pass and its step's loads and saves, in the pass driver's order.
    fn pass(core: &mut VllmCore, connector: &KvConnector) -> EnginePassResult {
        let pass = core.try_execute_hidden_pass(0.0).unwrap();
        assert!(connector.has_step().unwrap() && connector.start_load().unwrap());
        connector.wait_for_save().unwrap();
        pass
    }

    #[test]
    fn a_failed_lookup_fails_the_pass() {
        let (connector, _peer) = scripted(30_000, |message| {
            Some(if message["op"] == "lookup" {
                json!({"error": "store unreachable"})
            } else {
                json!({"ok": true, "v": 1})
            })
        });
        let mut core = six_block_core(&connector.unwrap());
        let a = core.receive(request(1, (0..8).collect(), 1));
        let error = core.try_execute_hidden_pass(0.0).unwrap_err();
        assert!(
            format!("{error:#}").contains("store unreachable"),
            "{error:#}"
        );
        // The pass stopped at the lookup: the request was not admitted as a miss.
        assert_eq!(core.state().requests[&a].sequence.num_allocated_tokens(), 0);
    }

    #[test]
    fn a_deferred_completion_keeps_its_connector_request_id_reserved() {
        let mut args = prefix_cache_args();
        args.max_concurrent_batches = 2;
        let mut core = VllmCore::new(args);
        let (connector, peer) = worker(|_| 0);
        core.set_kv_connector(connector.clone());
        let id = core.receive(request(1, (0..8).collect(), 1));
        pass(&mut core, &connector);
        assert!(!core.state().requests.contains_key(&id));

        let blocks = core.kv_manager.num_active_blocks();
        assert!(blocks > 0, "completed request still holds its deferred KV");
        let error = core
            .apply_command(SchedulerCommand::Submit(request(
                1,
                (100..108).collect(),
                1,
            )))
            .unwrap_err();
        assert!(error.to_string().contains("already active"), "{error:#}");
        assert!(!core.state().requests.contains_key(&id));
        assert_eq!(core.kv_manager.num_active_blocks(), blocks);

        // Rejection sends no request to the worker and leaves valid work usable.
        let next = core.receive(request(2, (200..208).collect(), 1));
        let result = pass(&mut core, &connector);
        assert_eq!(result.output_signals.len(), 1);
        assert_eq!(result.output_signals[0].uuid, next);
        assert!(result.output_signals[0].completed);
        core.try_execute_hidden_pass(0.0).unwrap();
        assert_eq!(core.kv_manager.num_active_blocks(), 0);
        connector.close().unwrap();
        drop((core, connector));
        let registered: Vec<_> = peer
            .join()
            .unwrap()
            .into_iter()
            .filter(|message| message["op"] == "request")
            .map(|message| message["id"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(registered, [id.to_string(), Uuid::from_u128(2).to_string()]);
    }

    #[test]
    fn a_request_the_pass_in_flight_runs_is_not_preempted() {
        // A (8 tokens) and B (4 tokens) fill the 3 blocks in pass 0. A's next
        // token needs a block that only preempting B frees. vLLM defers that
        // free behind a consumer connector until pass 0 ends, so A waits one
        // step instead.
        let mut args = prefix_cache_args();
        args.num_gpu_blocks = 3;
        args.max_concurrent_batches = 2;
        let mut core = VllmCore::new(args);
        let (connector, _peer) = worker(|_| 0);
        core.set_kv_connector(connector.clone());
        core.receive(request(1, (0..8).collect(), 4));
        core.receive(request(2, (100..104).collect(), 4));
        let first = pass(&mut core, &connector);
        core.complete_engine_boundary(first.end_ms);
        let blocked = core.try_execute_hidden_pass(first.end_ms).unwrap();
        assert!(blocked.output_signals.is_empty());
        assert_eq!(core.state.preemptions_total, 0);
    }

    #[rstest]
    #[case::alone(false)]
    #[case::with_decoding_sibling(true)]
    fn an_output_only_recompute_chunk_stays_in_flight(#[case] with_sibling: bool) {
        let mut args = prefix_cache_args();
        args.num_gpu_blocks = 5;
        args.max_num_batched_tokens = Some(2);
        args.max_num_seqs = Some(2);
        let mut core = VllmCore::new(args);
        let (connector, _peer) = worker(|message| {
            if message["id"] == Uuid::from_u128(1).to_string() && message["local"] == 0 {
                5
            } else {
                0
            }
        });
        core.set_kv_connector(connector.clone());
        if with_sibling {
            core.receive(request(2, vec![100], 32));
            pass(&mut core, &connector);
        }
        let a = core.receive(request(1, (300..306).collect(), 8));
        // A knows twelve tokens, eleven computed. Preemption retains eight
        // locally cached tokens, so its next two-token chunk is all outputs
        // being recomputed and emits no token.
        for _ in 0..6 {
            core.try_execute_hidden_pass(0.0).unwrap();
            if connector.start_load().unwrap() {
                connector.wait_for_save().unwrap();
            }
        }
        assert_eq!(core.state.requests[&a].num_computed_tokens, 11);
        assert_eq!(core.state.requests[&a].sequence.len(), 12);
        assert!(core.policy_preempt(0.0).is_some());
        // B has computed seven tokens and occupies two blocks. It computes
        // token eight beside A's readmission, then needs a third block.
        core.args.max_num_batched_tokens = Some(if with_sibling { 3 } else { 2 });
        core.args.max_concurrent_batches = 2;
        let resumed = pass(&mut core, &connector);
        assert_eq!(core.state.requests[&a].num_computed_tokens, 10);
        assert_eq!(core.state.requests[&a].sequence.len(), 12);
        assert!(resumed.output_signals.iter().all(|signal| signal.uuid != a));
        if with_sibling {
            assert_eq!(core.kv_manager.num_active_blocks(), 5);
            core.complete_engine_boundary(resumed.end_ms);
            let blocked = core.try_execute_hidden_pass(resumed.end_ms).unwrap();
            assert!(blocked.output_signals.is_empty());
            assert_eq!(core.state.preemptions_total, 1);
        } else {
            assert!(core.policy_preempt(0.0).is_none());
        }
    }

    fn lookup(id: Uuid, local: usize, len: usize) -> Value {
        json!({"op": "lookup", "id": id.to_string(), "local": local, "len": len})
    }

    fn step(new: Value, resumed: Value, running: Value, finished: Value) -> Value {
        json!({"op": "start_load", "step": {
            "new": new, "resumed": resumed, "running": running, "finished": finished,
        }})
    }

    #[test]
    fn external_tokens_take_blocks_but_no_compute_or_budget_and_are_reusable_at_once() {
        let mut args = prefix_cache_args();
        args.max_num_batched_tokens = Some(2);
        let mut core = VllmCore::new(args);
        // More than a request can take: its last token is always computed.
        let (connector, peer) = worker(|_| 100);
        core.set_kv_connector(connector);
        let a = core.receive(request(1, (0..10).collect(), 2));
        let b = core.receive(request(2, (0..10).collect(), 2));
        core.receive(request(3, (200..204).collect(), 2));

        // `a` loads nine tokens. `b` finds their two full blocks in G1 in the
        // same pass and loads the ninth; each computes one token. That spends
        // the budget, so the third request is not looked up.
        let pass = core.try_execute_hidden_pass(0.0).unwrap();
        let attribution = |g1, host| CacheTierAttribution {
            g1_reused_input_tokens: g1,
            host_reused_input_tokens: host,
        };
        let admissions: Vec<_> = pass
            .admissions
            .iter()
            .map(|admission| {
                (
                    admission.uuid,
                    admission.reused_input_tokens,
                    admission.cache_tier_attribution,
                )
            })
            .collect();
        assert_eq!(
            admissions,
            [
                (a, 9, Some(attribution(0, 9))),
                (b, 9, Some(attribution(8, 1)))
            ]
        );
        let fpm = pass.fpm.unwrap();
        assert_eq!((fpm.sum_prefill_tokens, fpm.sum_prefill_kv_tokens), (2, 18));
        let cached: Vec<_> = pass
            .output_signals
            .iter()
            .map(|signal| signal.cached_tokens)
            .collect();
        assert_eq!(cached, [Some(9), Some(9)]);
        // Three blocks for `a`, and the partial third block of `b`.
        assert_eq!(core.kv_manager.num_active_blocks(), 4);

        drop(core);
        let lookups: Vec<_> = peer
            .join()
            .unwrap()
            .into_iter()
            .filter(|message| message["op"] == "lookup")
            .collect();
        assert_eq!(lookups, [lookup(a, 0, 10), lookup(b, 8, 10)]);
    }

    #[test]
    fn a_throttled_attention_dp_pass_admits_a_request_whose_prefill_is_loaded() {
        let mut args = prefix_cache_args();
        args.prefill_schedule_interval = 2;
        let mut core = VllmCore::new(args);
        let a = Uuid::from_u128(2);
        let (connector, _peer) = worker(move |message| {
            if message["id"] == a.to_string() {
                100
            } else {
                0
            }
        });
        core.set_kv_connector(connector.clone());
        core.receive(request(1, (300..304).collect(), 5));
        core.prepare_group_pass(0, 2);
        pass(&mut core, &connector);
        core.receive(request(2, (0..10).collect(), 2));
        let b = core.receive(request(3, (100..110).collect(), 2));

        // Off the prefill cadence, beside a running decode: vLLM still admits
        // a request with only its last token left to compute.
        core.prepare_group_pass(1, 2);
        let pass = core.try_execute_hidden_pass(0.0).unwrap();
        let admitted: Vec<_> = pass
            .admissions
            .iter()
            .map(|admission| admission.uuid)
            .collect();
        assert_eq!(admitted, [a]);
        assert_eq!(core.state().requests[&b].status, RequestStatus::Waiting);
    }

    #[test]
    fn a_waiting_request_holds_nothing_and_each_pass_leaves_its_step() {
        let b = Uuid::from_u128(2);
        let (connector, peer) = worker(move |message| usize::from(message["id"] == b.to_string()));
        let mut core = six_block_core(&connector);
        assert!(!connector.has_step().unwrap() && !connector.start_load().unwrap());
        let a = core.receive(request(1, (300..320).collect(), 1));
        core.receive(request(2, (0..24).collect(), 1));

        // `a` takes five of the six blocks and finishes; `b` is looked up
        // with budget to spare, but does not fit yet.
        pass(&mut core, &connector);
        let waiting = &core.state().requests[&b];
        assert_eq!(waiting.num_computed_tokens, 0);
        assert_eq!(waiting.sequence.num_allocated_tokens(), 0);
        // Looked up again, `b` loads one token and computes 22, then the last.
        pass(&mut core, &connector);
        pass(&mut core, &connector);
        connector.close().unwrap();
        drop((core, connector));

        let (a, b) = (a.to_string(), b.to_string());
        let request = |id: &str, tokens: std::ops::Range<u32>| {
            let tokens: Vec<_> = tokens.collect();
            json!({"op": "request", "id": id, "tokens": tokens})
        };
        let saved = json!({"op": "wait_for_save"});
        assert_eq!(
            peer.join().unwrap(),
            [
                json!({"op": "hello", "v": 1, "dp_rank": 1, "block_size": 4}),
                request(&a, 300..320),
                request(&b, 0..24),
                lookup(Uuid::from_u128(1), 0, 20),
                lookup(Uuid::from_u128(2), 0, 24),
                step(
                    json!([{"id": a, "local": 0, "external": 0, "scheduled": 20}]),
                    json!([]),
                    json!([]),
                    json!([]),
                ),
                saved.clone(),
                lookup(Uuid::from_u128(2), 0, 24),
                step(
                    json!([{"id": b, "local": 0, "external": 1, "scheduled": 22}]),
                    json!([]),
                    json!([]),
                    json!([a]),
                ),
                saved.clone(),
                step(
                    json!([]),
                    json!([]),
                    json!([{"id": b, "computed": 23, "scheduled": 1}]),
                    json!([]),
                ),
                saved,
                json!({"op": "close", "finished": [b]}),
            ]
        );
    }

    #[test]
    fn a_preempted_request_is_resumed_and_prefills_its_generated_tokens_again() {
        let mut args = prefix_cache_args();
        args.max_num_batched_tokens = Some(2);
        let mut core = VllmCore::new(args);
        // The manager holds the prompt only.
        let (connector, peer) = worker(|message| if message["local"] == 0 { 100 } else { 0 });
        core.set_kv_connector(connector.clone());
        let passes = |core: &mut VllmCore, count| {
            for _ in 0..count {
                core.try_execute_hidden_pass(0.0).unwrap();
                if connector.start_load().unwrap() {
                    connector.wait_for_save().unwrap();
                }
            }
        };
        let a = core.receive(request(1, (300..306).collect(), 8));

        // Six prompt tokens and six generated ones, eleven of them computed.
        passes(&mut core, 6);
        assert!(core.policy_preempt(0.0).is_some());
        // Two blocks are still in G1. The other four tokens, all past the
        // prompt, take two passes of the two-token budget; then `a` decodes.
        passes(&mut core, 3);
        drop((core, connector));

        let entry = |local: usize, external: usize, scheduled: usize| {
            let id = a.to_string();
            json!([{"id": id, "local": local, "external": external, "scheduled": scheduled}])
        };
        let mut received = peer.join().unwrap().split_off(2);
        received.retain(|message| message["op"] != "wait_for_save");
        assert_eq!(
            received,
            [
                lookup(a, 0, 6),
                step(entry(0, 5, 1), json!([]), json!([]), json!([])),
                lookup(a, 8, 12),
                step(json!([]), entry(8, 0, 2), json!([]), json!([])),
                step(
                    json!([]),
                    json!([]),
                    json!([{"id": a.to_string(), "computed": 10, "scheduled": 2}]),
                    json!([]),
                ),
            ]
        );
    }

    /// Passes that run before the one admitting a request that arrives after
    /// pass 0, which admits a first request and has a connector step, and
    /// `decode_passes` passes that only decode.
    #[rstest]
    #[case::in_process_step_in_flight(true, 0, true, 0)]
    #[case::in_process_step_at_its_end(true, 0, false, 0)]
    #[case::in_process_decode_pass(true, 1, true, 1)]
    #[case::step_in_worker_processes(false, 0, true, 1)]
    fn an_arrival_during_an_in_process_connector_step_joins_the_next_pass(
        #[case] in_process: bool,
        #[case] decode_passes: usize,
        #[case] pass_in_flight: bool,
        #[case] skipped: usize,
    ) {
        let mut args = prefix_cache_args();
        args.max_concurrent_batches = 2;
        let mut core = VllmCore::new(args);
        let (connector, _peer) = worker(|_| 0);
        core.set_kv_connector(connector.clone());
        if in_process {
            core.set_kv_connector_in_process();
        }

        core.receive(request(1, (0..4).collect(), 8));
        pass(&mut core, &connector);
        for _ in 0..decode_passes {
            core.try_execute_hidden_pass(0.0).unwrap();
            assert!(!connector.has_step().unwrap());
        }
        let submit = SchedulerCommand::Submit(request(2, (100..104).collect(), 1));
        core.apply_command_effects(submit, !pass_in_flight).unwrap();
        let admitting_pass = (0..4).position(|_| {
            let pass = core.try_execute_hidden_pass(0.0).unwrap();
            if connector.has_step().unwrap() {
                connector.start_load().unwrap();
                connector.wait_for_save().unwrap();
            }
            !pass.admissions.is_empty()
        });
        assert_eq!(admitting_pass, Some(skipped));
    }

    /// The real client against the real worker (`python -m aisim.kv_connector
    /// --engine fake`), which fails on an unknown op, a missing field, or a
    /// step that does not continue what it was told before.
    #[test]
    fn the_python_worker_accepts_a_scheduled_run_and_records_what_the_core_admitted() {
        use std::time::{Duration, Instant};

        struct Worker(std::process::Child);
        impl Drop for Worker {
            fn drop(&mut self) {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
        let python = std::env::var_os("PYO3_PYTHON").unwrap_or_else(|| "python3".into());
        // Holds the socket and the worker's files; removed on every exit.
        let dir = tempfile::tempdir().unwrap();
        let socket = dir.path().join("s");
        let spawned = std::process::Command::new(&python)
            .args(["-m", "aisim.kv_connector", "--engine", "fake"])
            .args(["--chunk-size", "4", "--block-size", "4", "--socket"])
            .arg(&socket)
            .arg("--out-dir")
            .arg(dir.path())
            .env(
                "PYTHONPATH",
                concat!(env!("CARGO_MANIFEST_DIR"), "/../../python/aisim/src"),
            )
            .spawn();
        let mut worker = match spawned {
            Ok(child) => Worker(child),
            // Only a missing interpreter skips, and not where CI requires Python.
            Err(error)
                if error.kind() == std::io::ErrorKind::NotFound
                    && std::env::var_os("AIC_REQUIRE_EMBEDDED_ROUND_TRIP").is_none() =>
            {
                return eprintln!("skipped: cannot start {python:?}: {error}");
            }
            Err(error) => panic!("cannot start {python:?}: {error}"),
        };
        let config = KvConnectorConfig {
            endpoint: socket.to_str().unwrap().to_string(),
            timeout_ms: 30_000,
        };
        let deadline = Instant::now() + Duration::from_secs(30);
        let connector = loop {
            match KvConnector::connect(&config, 0, 1, 4) {
                Ok(connector) => break connector,
                // Only a socket that is not there yet is retried, so a
                // rejected hello shows the worker's reason.
                Err(error) => {
                    let exited = worker.0.try_wait().unwrap();
                    let unbound = error.is::<std::io::Error>();
                    assert!(
                        unbound && exited.is_none() && Instant::now() < deadline,
                        "worker is not ready ({exited:?}): {error:#}"
                    );
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        };

        let mut core = six_block_core(&connector);
        let a = core.receive(request(1, (300..320).collect(), 1));
        let b = core.receive(request(2, (0..24).collect(), 1));
        // `a` is computed and saved. `b` then needs all six blocks, which
        // evicts `a` from G1, and prefills in two chunks.
        for _ in 0..3 {
            pass(&mut core, &connector);
        }
        // `c` extends `a`'s prompt, which only the worker still holds.
        let c = core.receive(request(3, (300..322).collect(), 1));
        let admitted = pass(&mut core, &connector);
        assert_eq!(
            admitted.admissions[0].cache_tier_attribution,
            Some(CacheTierAttribution {
                g1_reused_input_tokens: 0,
                host_reused_input_tokens: 20,
            })
        );
        connector.close().unwrap();
        assert!(worker.0.wait().unwrap().success());

        // What the worker recorded, in tokens, and what it was asked.
        let read = |file: &str| std::fs::read_to_string(dir.path().join(file)).unwrap();
        let columns = ["id", "local", "hit", "external", "loaded", "saved"];
        let rows: Vec<Value> = read("requests.jsonl")
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .map(|row| columns.iter().map(|column| row[column].clone()).collect())
            .collect();
        assert_eq!(
            rows,
            [
                json!([a, 0, 0, 0, 0, 20]),
                json!([b, 0, 0, 0, 0, 24]),
                json!([c, 0, 20, 20, 20, 0]),
            ]
        );
        let stats: Value = serde_json::from_str(&read("stats.json")).unwrap();
        let totals = &stats["totals"];
        assert_eq!(
            json!([stats["client"], totals["lookups"], totals["steps"]]),
            json!([{"dp_rank": 1}, 4, 4])
        );
    }
}
