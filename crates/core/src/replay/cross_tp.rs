// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0
// Adapts vLLM NIXL shard and block-ratio rules at 5a6706eb7264f6906bc32e39863abf7625d59605.
// https://github.com/vllm-project/vllm/blob/5a6706eb7264f6906bc32e39863abf7625d59605/vllm/distributed/kv_transfer/kv_connector/utils.py
// https://github.com/vllm-project/vllm/blob/5a6706eb7264f6906bc32e39863abf7625d59605/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py
// https://github.com/vllm-project/vllm/blob/5a6706eb7264f6906bc32e39863abf7625d59605/vllm/distributed/kv_transfer/kv_connector/v1/nixl/validation.py
// See THIRD_PARTY_NOTICES.md.

use anyhow::{Context, ensure};
use serde::Serialize;

use crate::engine::{HandoffTransferTiming, TransferTimingMode};
use crate::perfmodel::{FpmCacheGroup, FpmCacheKind, fpm::NixlIdentity};

/// Plan for one pair of attention-DP ranks. Each TP rank uses its own link.
#[derive(Clone, Debug, Serialize)]
pub struct CrossTpTransfer {
    model: &'static str,
    prefill_tp: u32,
    decode_tp: u32,
    max_rank_pairs: u32,
    /// Number of token-cache shards held by one rank on the smaller TP side.
    token_shards: u32,
    prefill_token_block_bytes: u64,
    decode_token_block_bytes: u64,
    decode_to_prefill_block_ratio: u32,
    prefill_sharded_state_bytes: u64,
    decode_sharded_state_bytes: u64,
    replicated_state_bytes: u64,
}

impl CrossTpTransfer {
    pub(crate) fn for_observed(
        prefill: (u32, &[FpmCacheGroup]),
        decode: (u32, &[FpmCacheGroup]),
        source: &NixlIdentity,
        destination: &NixlIdentity,
    ) -> anyhow::Result<Self> {
        source.check_group_layer_membership(destination)?;
        ensure!(
            source.group_layer_counts_match(prefill.1)
                && destination.group_layer_counts_match(decode.1),
            "grouped cross-TP requires matching cache group layer memberships and layer counts"
        );
        let plan = Self::new(
            prefill,
            decode,
            source.push() || destination.push(),
            destination.contiguous_gpu_blocks(decode.1),
        )?;
        if plan.prefill_token_block_bytes > 0 {
            let (narrow, wide) = if plan.prefill_tp < plan.decode_tp {
                (source, destination)
            } else {
                (destination, source)
            };
            narrow.check_cross_tp_heads(wide, plan.token_shards)?;
        }
        Ok(plan)
    }

    pub(super) fn new(
        (p_tp, p_groups): (u32, &[FpmCacheGroup]),
        (d_tp, d_groups): (u32, &[FpmCacheGroup]),
        push: bool,
        contiguous_gpu_decode: bool,
    ) -> anyhow::Result<Self> {
        let narrow = p_tp.min(d_tp);
        let wide = p_tp.max(d_tp);
        ensure!(
            narrow > 0 && wide.is_multiple_of(narrow),
            "grouped cross-TP requires one attention TP size to divide the other ({p_tp} and {d_tp})"
        );
        ensure!(
            p_groups.len() == d_groups.len(),
            "grouped cross-TP requires matching KV cache groups"
        );

        let mut plan = Self {
            model: "grouped_kv_tp_reshard",
            prefill_tp: p_tp,
            decode_tp: d_tp,
            max_rank_pairs: 0,
            token_shards: 1,
            prefill_token_block_bytes: 0,
            decode_token_block_bytes: 0,
            decode_to_prefill_block_ratio: 1,
            prefill_sharded_state_bytes: 0,
            decode_sharded_state_bytes: 0,
            replicated_state_bytes: 0,
        };
        let mut token_geometry = None;
        for (p, d) in p_groups.iter().zip(d_groups) {
            p.validate()?;
            d.validate()?;
            let name = &p.name;
            ensure!(
                p.name == d.name
                    && p.kind == d.kind
                    && p.num_layers == d.num_layers
                    && p.sliding_window == d.sliding_window
                    && p.blocks_per_request == d.blocks_per_request
                    && p.prefix_cacheable == d.prefix_cacheable
                    && p.prefill_checkpoint_blocks == d.prefill_checkpoint_blocks
                    && p.prefill_checkpoint_alignment == d.prefill_checkpoint_alignment,
                "grouped cross-TP cache group {name} has a different plan on decode"
            );
            if p.kind == FpmCacheKind::State {
                let (p_bytes, d_bytes) = transfer_widths(p, d)?;
                // State is one checkpoint. Its allocation page can contain padding
                // from the pool that the connector does not move.
                if p_bytes == d_bytes {
                    plan.replicated_state_bytes += p_bytes;
                } else {
                    ensure!(
                        u128::from(p_bytes) * u128::from(p_tp)
                            == u128::from(d_bytes) * u128::from(d_tp),
                        "grouped cross-TP state group {name} has incompatible transfer bytes"
                    );
                    plan.prefill_sharded_state_bytes += p_bytes;
                    plan.decode_sharded_state_bytes += d_bytes;
                }
                continue;
            }

            let (p_block, d_block) = (p.block_size_tokens, d.block_size_tokens);
            // The group block is the transfer block in this model. In NIXL a
            // pull divides the receiver's block by the sender's. A push uses
            // the same block on both sides.
            ensure!(
                d_block.is_multiple_of(p_block) && (!push || p_block == d_block),
                "grouped cross-TP group {name} has incompatible block sizes: prefill {p_block}, decode {d_block}"
            );
            let block_ratio = d_block / p_block;
            if block_ratio > 1 {
                ensure!(
                    contiguous_gpu_decode,
                    "grouped cross-TP pull with unequal blocks requires contiguous decode GPU blocks"
                );
                ensure!(
                    p.sliding_window.is_none(),
                    "grouped cross-TP pull with unequal blocks requires full attention"
                );
            }
            // Compare payloads at the same token granularity. Matching
            // per-token widths mean a rank can read a copy. A wider rank
            // supplies or receives a run of shards.
            let (p_bytes, d_bytes) = transfer_widths(p, d)?;
            let p_width = u128::from(p_bytes) * u128::from(d_block);
            let d_width = u128::from(d_bytes) * u128::from(p_block);
            let (wide_width, narrow_width) = if p_tp < d_tp {
                (d_width, p_width)
            } else {
                (p_width, d_width)
            };
            let shards = u32::try_from(narrow_width / wide_width)?;
            ensure!(
                narrow_width.is_multiple_of(wide_width)
                    && shards != 0
                    && (wide / narrow).is_multiple_of(shards)
                    && d_bytes.is_multiple_of(u64::from(block_ratio)),
                "grouped cross-TP token group {name} has incompatible transfer bytes"
            );
            // Different block sizes require a common source page for tail trimming.
            let geometry = (shards, block_ratio, (block_ratio > 1).then_some(p_block));
            ensure!(
                token_geometry.is_none_or(|other| other == geometry),
                "grouped cross-TP requires one shard and block mapping across token groups"
            );
            token_geometry = Some(geometry);
            plan.prefill_token_block_bytes += p_bytes;
            plan.decode_token_block_bytes += d_bytes;
        }
        if let Some((shards, block_ratio, _)) = token_geometry {
            plan.token_shards = shards;
            plan.decode_to_prefill_block_ratio = block_ratio;
        }
        plan.max_rank_pairs = if plan.prefill_sharded_state_bytes > 0 {
            wide
        } else if token_geometry.is_some() {
            if p_tp < d_tp {
                d_tp
            } else {
                d_tp * plan.token_shards
            }
        } else {
            u32::from(plan.replicated_state_bytes > 0)
        };
        Ok(plan)
    }

    /// Yields (source TP rank, destination TP rank, bytes) for each active
    /// rank pair. A replicated state contributes once per request.
    pub(super) fn transfers(
        &self,
        source: HandoffTransferTiming,
        destination_bytes: usize,
    ) -> impl Iterator<Item = (u32, u32, u64)> + '_ {
        let p_state = self.prefill_sharded_state_bytes + self.replicated_state_bytes;
        let d_state = self.decode_sharded_state_bytes + self.replicated_state_bytes;
        let full = source.mode == TransferTimingMode::FullPrompt;
        let has_payload = if full {
            source.full_prompt_tokens > 0
        } else {
            destination_bytes > 0
        };
        let p_token_bytes = (source.full_prompt_tokens as u64).saturating_sub(p_state);
        let ratio = u64::from(self.decode_to_prefill_block_ratio);
        let shards = u64::from(self.token_shards);
        let fan_out = self.prefill_tp < self.decode_tp;
        let d_token_bytes = if full {
            if fan_out {
                p_token_bytes / shards
            } else {
                p_token_bytes.saturating_mul(shards)
            }
        } else {
            let mut bytes = (destination_bytes as u64).saturating_sub(d_state);
            if ratio > 1 {
                let source_pages = p_token_bytes / self.prefill_token_block_bytes;
                let unused = (ratio - source_pages % ratio) % ratio;
                bytes = bytes.saturating_sub(unused * (self.decode_token_block_bytes / ratio));
            }
            bytes
        };
        let wide = self.prefill_tp.max(self.decode_tp);
        let fan = wide / self.prefill_tp.min(self.decode_tp);
        (0..if has_payload { wide } else { 0 }).filter_map(move |rank| {
            let (p, d, token_bytes, state) = if fan_out {
                (
                    rank / fan,
                    rank,
                    d_token_bytes,
                    self.decode_sharded_state_bytes,
                )
            } else {
                let token_lane = rank.is_multiple_of(fan / self.token_shards);
                (
                    rank,
                    rank / fan,
                    if token_lane {
                        d_token_bytes / shards
                    } else {
                        0
                    },
                    self.prefill_sharded_state_bytes,
                )
            };
            let replicated = if rank == 0 {
                self.replicated_state_bytes
            } else {
                0
            };
            let bytes = token_bytes.saturating_add(state).saturating_add(replicated);
            (bytes > 0).then_some((p, d, bytes))
        })
    }

    pub(super) fn simulated_transfers(
        &self,
        source: HandoffTransferTiming,
        destination_bytes: usize,
    ) -> impl Iterator<Item = (u32, u32, u64)> + '_ {
        // Each rank of the narrower TP side and its peers use independent
        // links. Every handoff has the same lane map, so it suffices to model
        // one lane group with replicated state and one without it.
        let groups = 1 + u32::from(self.replicated_state_bytes > 0);
        self.transfers(source, destination_bytes)
            .take_while(move |&(p, d, _)| p.min(d) < groups)
    }
}

fn transfer_widths(prefill: &FpmCacheGroup, decode: &FpmCacheGroup) -> anyhow::Result<(u64, u64)> {
    prefill
        .transfer_bytes_per_block
        .zip(decode.transfer_bytes_per_block)
        .with_context(|| {
            format!(
                "grouped cross-TP requires transfer bytes for group {}",
                prefill.name
            )
        })
}
