// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0

// Modified startup sizing derived from vLLM v0.31.0, v0.32.0 and v0.33.0:
// https://github.com/vllm-project/vllm/tree/db9527a46873454610df6dbedf79a36d6bf1a7f6
// https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be
// https://github.com/vllm-project/vllm/tree/4ba787ec9959e566d3b587a796dff07673324da5
// Exact upstream source paths and Apache-2.0 attribution: THIRD_PARTY_NOTICES.md.

//! Rank-local cache descriptors and timing-independent profile memory sizing.

use serde::{Deserialize, Serialize};

use super::{
    ForwardPassPerfModel, ForwardPassPerfModelConfig, ForwardPassWorkerType, FpmExecutionBinding,
};
use crate::{AicError, BackendKind, MemoryBreakdown};

const MAX_EXACT_BYTES: u64 = 1 << 53;

/// The batches whose tokens a window group holds at vLLM's startup count:
/// `max_concurrent_batches` under async scheduling at pipeline parallel size
/// 1 (`vllm/config/vllm.py:592-613` at v0.31, `:577-598` at v0.32, `:588-609`
/// at v0.33). Replay turns async scheduling on unless `async_scheduling` is
/// false. vLLM turns it on when it is unset and the configuration allows it
/// (`:1576-1635` at v0.31, `:1585-1644` at v0.32, `:1685-1719` at v0.33).
/// With a larger pipeline parallel size the V2 model runner of vLLM keeps
/// `pp_size + 1` batches, but an FPM profile fixes `pp` at 1, so two is vLLM's
/// count for every FPM profile with async scheduling. With `async_scheduling:
/// false` vLLM counts one batch, and the bound is then above vLLM's count by
/// `cdiv(max_num_tokens, block)` pages at most. A convolution group takes the
/// same term: it stands for the `SlidingWindowSpec` that vLLM's Inkling
/// convolution layer returns, with the kernel size as the window
/// (`vllm/models/inkling/nvidia/sconv_swa_attn.py:158` and `:185-193` at v0.31,
/// v0.32 and v0.33).
const STARTUP_IN_FLIGHT_BATCHES: u64 = 2;

fn invalid(message: impl Into<String>) -> AicError {
    AicError::InvalidEngineConfig(message.into())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FpmCacheKind {
    Attention,
    Convolution,
    /// Cache whose size does not depend on the request length, such as the
    /// recurrent state of linear-attention or Mamba layers. Between block
    /// boundaries, vLLM holds a fixed number of pool blocks for each running
    /// request.
    State,
}

/// One cache group on one TP rank. In an attention or convolution group,
/// `page_size_bytes` includes every layer in this group and any runtime
/// padding. It is not a per-layer or logical-token rate. Window lengths
/// describe retained history, independently of FPM timing query context
/// lengths.
///
/// A `state` group has no window and holds `blocks_per_request` blocks of
/// `page_size_bytes` for every running request. Its `page_size_bytes` is one
/// pool block: every byte that one block ID reserves in the shared pool. That
/// can be more than the bytes of the group's own layers. Its
/// `block_size_tokens` is the block size of vLLM's state spec, as the runtime
/// probe records it: the Mamba block (the scheduler block in `align` mode,
/// `max_model_len` in mode `none`) or the ring block. Sizing and replay with
/// prefix caching off do not read it. Grouped prefix caching reads it as the
/// Mamba block of `align` mode, and every group's block enters the scheduler
/// block, the least common multiple of the group blocks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FpmCacheGroup {
    pub name: String,
    pub kind: FpmCacheKind,
    pub num_layers: u32,
    pub block_size_tokens: u32,
    pub page_size_bytes: u64,
    pub sliding_window: Option<u32>,
    /// Pool blocks that a running request holds between block boundaries. For
    /// a Mamba spec, that is `1 + k`, where `k` is the spec's
    /// `num_speculative_blocks`. Grouped execution forbids speculative
    /// decoding, so `k` is 0 there. A ring spec, such as `KpoolTailSpec` or
    /// `CircularBufferSpec` in vLLM 0.31.0, holds 1 block for the whole life of
    /// the request in every mode. When a request crosses a block boundary in
    /// `align` mode, a Mamba group also holds the previous block for one or two
    /// steps. vLLM's startup sizing in that mode counts `2 + k + c` blocks for a
    /// Mamba group, where `c` is the spec's `num_prefill_checkpoint_blocks`. It
    /// counts 1 block for a ring group. The peak bound of the cache budget
    /// counts those `2 + k + c` blocks for a prefix-cacheable state group of a
    /// profile that records `mamba_cache_mode: align`; this field stays the
    /// steady count. Required for `state` groups and invalid for every other
    /// kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocks_per_request: Option<u32>,
    /// Whether vLLM's manager for this group takes part in prefix caching. A
    /// ring spec does not. A rank with `kv_cache_groups` and
    /// `enable_prefix_caching` refuses a group that leaves it unset. The
    /// grouped P/D transfer rules also read it, so a prefill or decode rank
    /// with `kv_cache_groups` refuses a group that leaves it unset too.
    /// `None` in a profile imported before this field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_cacheable: Option<bool>,
    /// The bytes that vLLM's P/D connector reads for one block of this group in
    /// a transfer on one TP rank, for the vLLM version of the deployment. The
    /// vLLM 0.33.0 probe importer writes it only from a prefix-cached phase
    /// with the measured hybrid layout of GLM-5.3-Flash. The
    /// connector reads a block in regions that layers of other groups can
    /// share, so the value can be larger than `page_size_bytes`. Positive and at
    /// most 2**53. A profile can supply the connector's measured or derived
    /// per-group value. Grouped P/D requires this field for every group. Cache
    /// sizing does not use it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_bytes_per_block: Option<u64>,
    /// The `num_prefill_checkpoint_blocks` of a Mamba spec: 0 or 1, and only
    /// in a `state` group. In vLLM 0.33.0, a KDA layer that prefills with
    /// FlashKDA has one checkpoint block.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_checkpoint_blocks: Option<u32>,
    /// The `prefill_checkpoint_alignment` of a Mamba spec, in tokens: 16 for
    /// FlashKDA in vLLM 0.33.0. Positive, and only with
    /// `prefill_checkpoint_blocks` of 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_checkpoint_alignment: Option<u32>,
}

impl FpmCacheGroup {
    pub fn validate(&self) -> Result<(), AicError> {
        if self.name.trim().is_empty()
            || self.num_layers == 0
            || self.block_size_tokens == 0
            || self.page_size_bytes == 0
            || self.page_size_bytes > MAX_EXACT_BYTES
            || self.sliding_window == Some(0)
        {
            return Err(invalid(
                "cache group requires a name, positive layers/block/page/window, and page_size_bytes <= 2**53",
            ));
        }
        if self.kind == FpmCacheKind::Convolution && self.sliding_window.is_none() {
            return Err(invalid("convolution cache groups require a sliding_window"));
        }
        if self.kind == FpmCacheKind::State {
            if self.blocks_per_request.is_none_or(|blocks| blocks == 0) {
                return Err(invalid(
                    "state cache groups require a positive blocks_per_request",
                ));
            }
            if self.sliding_window.is_some() {
                return Err(invalid("state cache groups cannot have a sliding_window"));
            }
        } else if self.blocks_per_request.is_some() {
            return Err(invalid(
                "blocks_per_request applies only to state cache groups",
            ));
        }
        if self
            .transfer_bytes_per_block
            .is_some_and(|bytes| bytes == 0 || bytes > MAX_EXACT_BYTES)
        {
            return Err(invalid(
                "transfer_bytes_per_block must be positive and at most 2**53",
            ));
        }
        if self
            .prefill_checkpoint_blocks
            .is_some_and(|blocks| self.kind != FpmCacheKind::State || blocks > 1)
        {
            return Err(invalid(
                "prefill_checkpoint_blocks requires a state group and must be 0 or 1",
            ));
        }
        if self
            .prefill_checkpoint_alignment
            .is_some_and(|alignment| self.prefill_checkpoint_blocks != Some(1) || alignment == 0)
        {
            return Err(invalid(
                "prefill_checkpoint_alignment requires prefill_checkpoint_blocks=1 and must be positive",
            ));
        }
        Ok(())
    }

    /// Blocks live during one forward pass. All newly scheduled tokens remain
    /// allocated until the next pass, including temporary prefill storage. A
    /// state group holds its fixed blocks for any positive target.
    pub fn block_range(
        &self,
        computed_tokens: u64,
        target_tokens: u64,
    ) -> Result<std::ops::Range<u64>, AicError> {
        self.validate()?;
        if target_tokens < computed_tokens {
            return Err(invalid("cache target_tokens must be >= computed_tokens"));
        }
        Ok(self.validated_block_range(computed_tokens, target_tokens))
    }

    /// [`Self::block_range`] without its checks, for a caller that validated
    /// the group once and passes `target_tokens >= computed_tokens`.
    pub(crate) fn validated_block_range(
        &self,
        computed_tokens: u64,
        target_tokens: u64,
    ) -> std::ops::Range<u64> {
        if self.kind == FpmCacheKind::State {
            // `validate` guarantees a positive count for state groups.
            let blocks = self.blocks_per_request.map_or(0, u64::from);
            return 0..if target_tokens == 0 { 0 } else { blocks };
        }
        let block = u64::from(self.block_size_tokens);
        let first = self.sliding_window.map_or(0, |window| {
            computed_tokens.saturating_sub(u64::from(window) - 1) / block
        });
        first..target_tokens.div_ceil(block)
    }

    pub fn bytes_for_forward(
        &self,
        computed_tokens: u64,
        target_tokens: u64,
    ) -> Result<u64, AicError> {
        let range = self.block_range(computed_tokens, target_tokens)?;
        (range.end - range.start)
            .checked_mul(self.page_size_bytes)
            .filter(|bytes| *bytes <= MAX_EXACT_BYTES)
            .ok_or_else(|| invalid("cache allocation exceeds 2**53 bytes"))
    }

    /// Conservative maximum for a request up to `context_length`, with forward
    /// chunks no larger than `max_num_tokens`. The extra block alignment can
    /// coexist with the entire new chunk; clipping only to the retention window
    /// would underestimate prefill memory. A state group needs only its fixed
    /// blocks, whatever the context. The steady occupancy of the cache budget
    /// counts this one-chunk form; its peak bound counts
    /// [`Self::startup_request_bytes`].
    pub fn peak_request_bytes(
        &self,
        context_length: u64,
        max_num_tokens: u32,
    ) -> Result<u64, AicError> {
        self.validate()?;
        if context_length == 0 || max_num_tokens == 0 {
            return Err(invalid("cache context and max_num_tokens must be positive"));
        }
        let pages = if self.kind == FpmCacheKind::State {
            // `validate` guarantees a positive count for state groups.
            self.blocks_per_request.map_or(0, u64::from)
        } else {
            let block = u64::from(self.block_size_tokens);
            let full = context_length.div_ceil(block);
            if let Some(window) = self.sliding_window {
                let span = u64::from(window) - 1 + u64::from(max_num_tokens) + block - 1;
                full.min(span.div_ceil(block))
            } else {
                full
            }
        };
        pages
            .checked_mul(self.page_size_bytes)
            .filter(|bytes| *bytes <= MAX_EXACT_BYTES)
            .ok_or_else(|| invalid("cache request allocation exceeds 2**53 bytes"))
    }

    /// What vLLM's startup check reserves for one request of `context_length`
    /// tokens, with `align` when the profile records `mamba_cache_mode:
    /// align`. In that mode a prefix-cacheable state group, a Mamba spec,
    /// counts `2 + k + c` pages (`kv_cache_interface.py:1083-1094` at v0.31,
    /// `:1076-1082` at v0.32, `:1135-1141` at v0.33): `blocks_per_request`
    /// (`1 + k`), one previous block and `c` checkpoint blocks. A group with a
    /// `sliding_window`, in any mode, counts the admission cap of a
    /// `SlidingWindowSpec`, `cdiv(min(window - 1 + 2 * max_num_tokens,
    /// context_length), block) + 1` pages (`kv_cache_interface.py:840-877` at
    /// v0.31, `:859-896` at v0.32, `:918-955` at v0.33), with the in-flight
    /// tokens of `STARTUP_IN_FLIGHT_BATCHES` batches. Every other group gives
    /// [`Self::peak_request_bytes`].
    pub fn startup_request_bytes(
        &self,
        context_length: u64,
        max_num_tokens: u32,
        align: bool,
    ) -> Result<u64, AicError> {
        let align_state =
            align && self.kind == FpmCacheKind::State && self.prefix_cacheable == Some(true);
        if self.sliding_window.is_none() && !align_state {
            return self.peak_request_bytes(context_length, max_num_tokens);
        }
        self.validate()?;
        if context_length == 0 || max_num_tokens == 0 {
            return Err(invalid("cache context and max_num_tokens must be positive"));
        }
        let pages = if let Some(window) = self.sliding_window {
            let in_flight = STARTUP_IN_FLIGHT_BATCHES * u64::from(max_num_tokens);
            (u64::from(window) - 1 + in_flight)
                .min(context_length)
                .div_ceil(u64::from(self.block_size_tokens))
                + 1
        } else {
            // `validate` guarantees a positive count for state groups.
            self.blocks_per_request.map_or(0, u64::from)
                + 1
                + self.prefill_checkpoint_blocks.map_or(0, u64::from)
        };
        pages
            .checked_mul(self.page_size_bytes)
            .filter(|bytes| *bytes <= MAX_EXACT_BYTES)
            .ok_or_else(|| invalid("cache request allocation exceeds 2**53 bytes"))
    }
}

/// Observed vLLM align layout: one attention group and equally padded Mamba
/// groups share one physical pool. Internal prefill checkpoint slots are absent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FpmMambaCache {
    pub state_storage: String,
    pub block_size_tokens: u32,
    pub page_size_bytes: u64,
    pub state_groups: u32,
    pub prefix_match_unit: u32,
    pub num_speculative_states: u32,
}

impl FpmMambaCache {
    fn validate(&self) -> Result<(), AicError> {
        if self.state_storage != "full_state" {
            return Err(invalid(
                "mamba_align requires state_storage=full_state; use cache_layout=unmodeled for ReplaySSM or RecoverSSM",
            ));
        }
        let error = if self.block_size_tokens < 2 {
            "mamba_cache.block_size_tokens must be at least 2"
        } else if self.state_groups == 0 {
            "mamba_cache.state_groups must be positive"
        } else if self.prefix_match_unit == 0
            || !self
                .block_size_tokens
                .is_multiple_of(self.prefix_match_unit)
        {
            "mamba_cache.prefix_match_unit must divide block_size_tokens"
        } else if self.page_size_bytes == 0
            || !self
                .page_size_bytes
                .is_multiple_of(u64::from(self.block_size_tokens))
        {
            "mamba_cache.page_size_bytes must be a positive multiple of block_size_tokens"
        } else if self
            .page_size_bytes
            .checked_mul(u64::from(self.state_groups))
            .is_none_or(|bytes| bytes > MAX_EXACT_BYTES)
        {
            "mamba_cache.page_size_bytes times state_groups must not exceed 2**53"
        } else if self.num_speculative_states > 5 {
            "mamba_cache.num_speculative_states must be at most 5"
        } else {
            return Ok(());
        };
        Err(invalid(error))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FpmCacheLayout {
    MambaAlign,
    Linear,
    Grouped,
    /// Observed allocation without a supported cache allocator model.
    Unmodeled,
}

/// How the runtime probe cached the state of its Mamba layers. vLLM's `all`
/// mode is not modeled, so it cannot be recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FpmMambaCacheMode {
    None,
    Align,
}

/// Cache capacity observed for the exact deployment and scheduler settings.
/// This includes the runtime's graph/workspace reservations; it is not a
/// non-KV memory limit or a capacity that can be scaled to another setting.
///
/// The three optional prefix-caching fields record the settings that the probe
/// ran with. Selection does not read them. Sizing reads only
/// `mamba_cache_mode`, and only for the peak bound of a state group
/// (`request_peak_cache_bytes`). Grouped prefix caching
/// needs `enable_prefix_caching` true and `hash_block_size_tokens`, and replay
/// then hashes prompts in blocks of `hash_block_size_tokens`. Replay models grouped prefix caching
/// for vLLM 0.31.0, 0.32.0, 0.33.0 and 0.35.0 only. For a linear profile, the simulated
/// deployment decides prefix caching.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FpmRuntimeMemoryConfig {
    pub kv_cache_bytes: u64,
    pub gpu_memory_utilization: f64,
    pub max_model_len: u64,
    pub provenance: String,
    /// The probe's `enable_prefix_caching` setting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enable_prefix_caching: Option<bool>,
    /// The probe's `mamba_cache_mode`. `align` requires prefix caching.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mamba_cache_mode: Option<FpmMambaCacheMode>,
    /// The probe's resolved `hash_block_size`, in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hash_block_size_tokens: Option<u32>,
    /// The version of the runtime that observed the cache group evidence,
    /// such as `0.33.0`. It can differ from the deployment's
    /// `backend_version`, which is a dataset label.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_framework_version: Option<String>,
    /// Initialized vLLM ModelConfig.dtype, independent of KV and FMHA precision.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_dtype: Option<String>,
}

impl FpmRuntimeMemoryConfig {
    pub(crate) const KV_CACHE_BYTE_RANGE: std::ops::RangeInclusive<u64> = 1..=MAX_EXACT_BYTES;

    /// FPM tables name the release. The NIXL handshake also compares the installed local build suffix.
    pub(crate) fn modeled_release(installed: &str) -> &str {
        installed
            .split_once('+')
            .map_or(installed, |(release, _)| release)
    }

    pub(crate) fn matches_grouped_version(
        installed: &str,
        modeled: &str,
        prefix_caching: bool,
    ) -> bool {
        let version = if prefix_caching {
            installed
        } else {
            Self::modeled_release(installed)
        };
        version == modeled
    }

    pub(crate) fn normalize_model_dtype(dtype: &str) -> Option<String> {
        let lower = dtype.trim().to_ascii_lowercase();
        Some(
            match lower.strip_prefix("torch.").unwrap_or(&lower) {
                "" | "auto" | "unknown" => return None,
                "half" | "fp16" => "float16",
                "bf16" => "bfloat16",
                "float" | "fp32" => "float32",
                "double" | "fp64" => "float64",
                other => other,
            }
            .to_owned(),
        )
    }

    pub(crate) fn initialized_model_dtype(value: Option<&str>) -> Result<Option<String>, AicError> {
        let dtype = Self::observed_model_dtype(value)?;
        if value.is_some() && dtype.is_none() {
            return Err(invalid("initialized model_dtype must be a concrete dtype"));
        }
        if dtype
            .as_deref()
            .is_some_and(|name| !matches!(name, "float16" | "bfloat16" | "float32" | "float64"))
        {
            return Err(invalid("unsupported initialized model_dtype"));
        }
        Ok(dtype)
    }

    pub(crate) fn observed_model_dtype(value: Option<&str>) -> Result<Option<String>, AicError> {
        if value.is_some_and(|dtype| {
            dtype.trim().is_empty() || dtype.trim().eq_ignore_ascii_case("torch.")
        }) {
            return Err(invalid("model_dtype must be nonempty"));
        }
        Ok(value.and_then(Self::normalize_model_dtype))
    }

    pub fn validate(&self) -> Result<(), AicError> {
        if !Self::KV_CACHE_BYTE_RANGE.contains(&self.kv_cache_bytes)
            || !self.gpu_memory_utilization.is_finite()
            || self.gpu_memory_utilization <= 0.0
            || self.gpu_memory_utilization > 1.0
            || self.max_model_len == 0
            || self.provenance.trim().is_empty()
        {
            return Err(invalid(
                "runtime memory requires positive kv_cache_bytes <= 2**53, finite gpu_memory_utilization in (0, 1], positive max_model_len and provenance",
            ));
        }
        if self.mamba_cache_mode == Some(FpmMambaCacheMode::Align)
            && self.enable_prefix_caching != Some(true)
        {
            return Err(invalid(
                "mamba_cache_mode align requires enable_prefix_caching=true",
            ));
        }
        if self.hash_block_size_tokens == Some(0) {
            return Err(invalid("hash_block_size_tokens must be positive"));
        }
        if self
            .runtime_framework_version
            .as_deref()
            .is_some_and(|version| version.trim().is_empty())
        {
            return Err(invalid("runtime_framework_version must be nonempty"));
        }
        Self::initialized_model_dtype(self.model_dtype.as_deref())?;
        Ok(())
    }
}

/// The typed resource section of the existing profile wire schema.
/// Missing non-KV components leave memory pending until runtime observation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FpmResourceConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub activations_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_overhead_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comm_overhead_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_memory: Option<FpmRuntimeMemoryConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_bytes_per_token: Option<u64>,
    pub cache_layout: FpmCacheLayout,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cache_groups: Vec<FpmCacheGroup>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mamba_cache: Option<FpmMambaCache>,
    pub max_num_tokens: u32,
    pub max_batch_size: u32,
    pub provenance: String,
}

impl FpmResourceConfig {
    pub fn validate(&self) -> Result<(), AicError> {
        if self.max_num_tokens == 0 || self.max_batch_size == 0 || self.provenance.trim().is_empty()
        {
            return Err(invalid(
                "FPM resources require positive scheduler bounds and provenance",
            ));
        }
        let declared = self.declared_bytes();
        declared
            .iter()
            .flatten()
            .try_fold(0u64, |total, value| total.checked_add(*value))
            .filter(|bytes| *bytes <= MAX_EXACT_BYTES)
            .ok_or_else(|| invalid("total non-KV resource bytes must not exceed 2**53"))?;
        if let Some(runtime) = &self.runtime_memory {
            runtime.validate()?;
            if declared.iter().any(Option::is_some) {
                return Err(invalid(
                    "runtime_memory cannot be combined with declared non-KV resource bytes",
                ));
            }
        }
        if self.mamba_cache.is_some() != (self.cache_layout == FpmCacheLayout::MambaAlign) {
            return Err(invalid("mamba_cache requires cache_layout=mamba_align"));
        }
        let observed_pool = self.runtime_memory.is_some()
            && self.kv_bytes_per_token.is_none()
            && self.cache_groups.is_empty();
        match self.cache_layout {
            FpmCacheLayout::MambaAlign if !observed_pool => {
                return Err(invalid(
                    "Mamba shared pool requires runtime_memory without scalar or grouped geometry",
                ));
            }
            FpmCacheLayout::Unmodeled if !observed_pool => {
                return Err(invalid(
                    "unmodeled cache requires runtime_memory without scalar or grouped cache geometry",
                ));
            }
            FpmCacheLayout::MambaAlign => {
                let cache = self.mamba_cache.as_ref().unwrap();
                cache.validate()?;
                let bytes = self.runtime_memory.as_ref().unwrap().kv_cache_bytes;
                if !bytes.is_multiple_of(cache.page_size_bytes) || bytes <= cache.page_size_bytes {
                    return Err(invalid(
                        "Mamba pool must contain whole physical pages and a reserved null page",
                    ));
                }
            }
            FpmCacheLayout::Unmodeled => {}
            FpmCacheLayout::Linear
                if self.cache_groups.is_empty()
                    && self
                        .kv_bytes_per_token
                        .is_some_and(|bytes| bytes > 0 && bytes <= MAX_EXACT_BYTES) => {}
            FpmCacheLayout::Grouped
                if self.kv_bytes_per_token.is_none() && !self.cache_groups.is_empty() =>
            {
                let mut names = std::collections::HashSet::new();
                for group in &self.cache_groups {
                    group.validate()?;
                    if !names.insert(group.name.as_str()) {
                        return Err(invalid("cache group names must be unique"));
                    }
                }
            }
            _ => {
                return Err(invalid(
                    "linear cache requires kv_bytes_per_token only; grouped cache requires cache_groups without a scalar token rate",
                ));
            }
        }
        Ok(())
    }

    fn declared_bytes(&self) -> [Option<u64>; 4] {
        [
            self.weights_bytes,
            self.activations_bytes,
            self.runtime_overhead_bytes,
            self.comm_overhead_bytes,
        ]
    }

    fn non_kv_bytes(&self) -> Result<u64, AicError> {
        if self.runtime_memory.is_some() {
            return Err(invalid(
                "runtime memory records cache capacity, not a non-KV byte breakdown",
            ));
        }
        self.require_memory()?;
        self.declared_bytes()
            .into_iter()
            .flatten()
            .try_fold(0u64, |total, value| total.checked_add(value))
            .filter(|bytes| *bytes <= MAX_EXACT_BYTES)
            .ok_or_else(|| invalid("total non-KV resource bytes must not exceed 2**53"))
    }

    pub fn require_memory(&self) -> Result<(), AicError> {
        if self.cache_layout == FpmCacheLayout::Unmodeled {
            return Err(invalid(
                "unmodeled FPM cache supports timing queries only; cache sizing and replay require a supported cache layout",
            ));
        }
        if self.runtime_memory.is_none() && self.declared_bytes().iter().any(Option::is_none) {
            return Err(invalid(
                "FPM memory is pending runtime profiling; collect and finalize runtime memory or provide all four declared non-KV resource values before simulation",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FpmCacheBudgetRequest {
    pub total_gpu_capacity_bytes: u64,
    pub memory_fraction_kind: String,
    pub memory_fraction_value: f64,
    pub max_num_tokens: u32,
    pub max_batch_size: u32,
    #[serde(default)]
    pub context_length: Option<u64>,
    /// Optional logical request length for prefill-chunk or steady decode occupancy.
    /// Scheduler limits and context_length still control resource admission.
    #[serde(default)]
    pub request_occupancy_tokens: Option<u64>,
    #[serde(default)]
    pub cuda_graph_reserved_bytes: u64,
    #[serde(default)]
    pub tolerance_fraction: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FpmCacheBudgetAdjusted {
    pub tolerance_fraction: f64,
    pub total_kv_size_bytes: u64,
    pub total_kv_size_tokens: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FpmCacheBudget {
    pub total_gpu_capacity_bytes: u64,
    pub total_kv_size_bytes: u64,
    pub kv_size_per_token_bytes: Option<u64>,
    pub total_kv_size_tokens: Option<u64>,
    pub source: String,
    pub memory_breakdown: Option<MemoryBreakdown>,
    pub tolerance_adjusted: Option<FpmCacheBudgetAdjusted>,
    pub resource_provenance: String,
    pub cache_layout: FpmCacheLayout,
    pub cache_groups: Vec<FpmCacheGroup>,
    /// Per-request upper bound, as vLLM's startup check counts it. This is not
    /// an aggregate token capacity. A window or convolution group counts the
    /// pages of its window and of two batches of the configured prefill chunk,
    /// at most the context, plus one page of alignment. In a profile that records
    /// `mamba_cache_mode: align`, it counts `2 + k + c` blocks for a
    /// prefix-cacheable state group; `blocks_per_request` stays the steady
    /// count.
    pub request_peak_cache_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_occupancy_cache_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replay_cache: Option<serde_json::Value>,
}

impl ForwardPassPerfModelConfig {
    /// Select exact profile resources without constructing an analytical model
    /// or reading timings. Identity/schema normalization is the same as for
    /// `best_available`.
    pub fn estimate_cache_budget(
        &self,
        request: &FpmCacheBudgetRequest,
    ) -> Result<FpmCacheBudget, AicError> {
        let resolved = self.clone().resolve()?;
        let resources = resolved
            .fpm_resources()?
            .ok_or_else(|| invalid("cache budget requires fpm_profile resources"))?;
        let context = resolved
            .fpm_profile
            .as_ref()
            .and_then(|p| p.get("context_length"))
            .and_then(serde_json::Value::as_u64)
            .ok_or_else(|| invalid("fpm_profile requires positive context_length"))?;
        let requested_context = request.context_length.unwrap_or(context);
        if requested_context == 0 || requested_context > context {
            return Err(invalid(
                "context_length must be positive and within the FPM profile context bound",
            ));
        }
        let occupancy_chunk = if resolved.worker_type == ForwardPassWorkerType::Prefill {
            request.max_num_tokens
        } else {
            1
        };
        resources.estimate_budget(request, requested_context, occupancy_chunk)
    }

    pub fn fpm_resources(&self) -> Result<Option<FpmResourceConfig>, AicError> {
        let Some(profile) = &self.fpm_profile else {
            return Ok(None);
        };
        if profile.get("model").and_then(serde_json::Value::as_str) != Some(self.model.as_str()) {
            return Err(invalid("FPM profile model identity mismatch"));
        }
        let execution = self.validate_fpm_execution()?;
        if self.backend != BackendKind::Vllm
            || self.pp != 1
            || (self.nextn != 0 && execution.is_none())
            || self.speculation.is_some()
        {
            return Err(invalid(
                "FPM resources require vLLM PP1 plain autoregressive execution",
            ));
        }
        let deployment = self
            .fpm_deployment()?
            .ok_or_else(|| invalid("FPM deployment requires a profile"))?;
        let resources: FpmResourceConfig = serde_json::from_value(
            deployment
                .get("resources")
                .cloned()
                .ok_or_else(|| {
                    invalid(
                        "FPM resources are pending; supply cache_layout, max_num_tokens, max_batch_size, provenance, and kv_bytes_per_token (linear) or cache_groups (grouped) before cache sizing or replay",
                    )
                })?,
        )
        .map_err(|error| invalid(format!("FPM resource profile: {error}")))?;
        resources.validate()?;
        if execution.is_some()
            && (resources.cache_layout == FpmCacheLayout::Grouped
                || resources.runtime_memory.is_none())
        {
            return Err(invalid(
                "speculative-round FPM resources require observed runtime memory and a linear, mamba_align, or unmodeled cache",
            ));
        }
        if let Some(cache) = &resources.mamba_cache
            && (cache.num_speculative_states != self.nextn
                || self.worker_type != ForwardPassWorkerType::Aggregated
                || self.attention_dp != 1
                || self.cp_size.unwrap_or(1) != 1
                || self.dcp.unwrap_or(1) != 1
                || self.moe_ep_size.unwrap_or(1) != 1)
        {
            return Err(invalid(
                "Mamba profile requires aggregated pure-TP execution and the measured speculative depth",
            ));
        }
        Ok(Some(resources))
    }

    pub(crate) fn fpm_execution_binding(&self) -> Result<Option<FpmExecutionBinding>, AicError> {
        let Some(profile) = &self.fpm_profile else {
            return Ok(None);
        };
        // Do not change validation order for historical profiles without the
        // optional execution identity.
        let has_execution = profile
            .get("deployments")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|deployments| {
                deployments.iter().any(|deployment| {
                    deployment
                        .get("execution_profile")
                        .is_some_and(|value| !value.is_null())
                })
            });
        if !has_execution {
            return Ok(None);
        }
        let deployment = self
            .fpm_deployment()?
            .ok_or_else(|| invalid("FPM execution identity requires a deployment"))?;
        let Some(execution) = deployment
            .get("execution_profile")
            .filter(|value| !value.is_null())
        else {
            return Ok(None);
        };
        let binding = FpmExecutionBinding {
            model_revision: profile
                .get("model_revision")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| invalid("FPM execution identity requires model_revision"))?
                .to_owned(),
            execution_profile: serde_json::from_value(execution.clone())
                .map_err(|error| invalid(format!("FPM execution identity: {error}")))?,
        };
        binding.validate()?;
        Ok(Some(binding))
    }

    pub(super) fn fpm_deployment(&self) -> Result<Option<&serde_json::Value>, AicError> {
        self.fpm_profile
            .as_ref()
            .map(|profile| self.matching_fpm_deployment(profile))
            .transpose()
    }

    pub(crate) fn matching_fpm_deployment<'a>(
        &self,
        profile: &'a serde_json::Map<String, serde_json::Value>,
    ) -> Result<&'a serde_json::Value, AicError> {
        if profile.get("model").and_then(serde_json::Value::as_str) != Some(self.model.as_str()) {
            return Err(invalid("FPM profile model identity mismatch"));
        }
        let deployments = profile
            .get("deployments")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| invalid("fpm_profile requires deployments"))?;
        let matching_identity: Vec<_> = deployments
            .iter()
            .filter(|d| {
                d.get("system").and_then(serde_json::Value::as_str) == Some(self.system.as_str())
                    && d.get("backend").and_then(serde_json::Value::as_str)
                        == Some(self.backend.as_str())
                    && d.get("backend_version").and_then(serde_json::Value::as_str)
                        == self.backend_version.as_deref()
                    && [
                        ("tp", self.tp),
                        ("pp", self.pp),
                        ("dp", self.attention_dp),
                        ("moe_tp", self.moe_tp_size.unwrap_or(1)),
                        ("moe_ep", self.moe_ep_size.unwrap_or(1)),
                        ("cp", 1),
                    ]
                    .into_iter()
                    .all(|(key, expected)| {
                        d.get(key)
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(if key == "pp" || key == "cp" { 1 } else { 0 })
                            == u64::from(expected)
                    })
            })
            .collect();
        let roles = matching_identity
            .iter()
            .map(|d| {
                d.get("worker_type")
                    .filter(|role| !role.is_null())
                    .cloned()
                    .map(serde_json::from_value::<ForwardPassWorkerType>)
                    .transpose()
                    .map_err(|error| invalid(format!("FPM deployment worker_type: {error}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if roles.iter().any(Option::is_none) && roles.iter().any(Option::is_some) {
            return Err(invalid(
                "ambiguous FPM deployment identity: cannot mix legacy shared and role-specific profiles",
            ));
        }
        let mut matching =
            matching_identity
                .into_iter()
                .zip(roles)
                .filter_map(|(deployment, role)| {
                    role.is_none_or(|role| role == self.worker_type)
                        .then_some(deployment)
                });
        let deployment = matching
            .next()
            .ok_or_else(|| invalid("no matching FPM deployment resources"))?;
        if matching.next().is_some() {
            return Err(invalid("duplicate FPM deployment resources"));
        }
        Ok(deployment)
    }
}

impl FpmResourceConfig {
    fn estimate_budget(
        &self,
        request: &FpmCacheBudgetRequest,
        context: u64,
        occupancy_chunk: u32,
    ) -> Result<FpmCacheBudget, AicError> {
        self.validate()?;
        if self.cache_layout == FpmCacheLayout::Unmodeled {
            self.require_memory()?;
        }
        if request.memory_fraction_kind != "of_total" {
            return Err(invalid(
                "vLLM FPM resources require memory_fraction_kind='of_total'",
            ));
        }
        let fraction = request.memory_fraction_value;
        if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
            return Err(invalid(
                "memory_fraction_value must be finite and in [0, 1]",
            ));
        }
        if request
            .tolerance_fraction
            .is_some_and(|t| !t.is_finite() || !(0.0..1.0).contains(&t))
        {
            return Err(invalid("tolerance_fraction must be finite and in [0, 1)"));
        }
        if request.total_gpu_capacity_bytes == 0
            || request.total_gpu_capacity_bytes > MAX_EXACT_BYTES
        {
            return Err(invalid(
                "GPU capacity must be positive and no greater than 2**53",
            ));
        }
        if request.max_num_tokens == 0
            || request.max_num_tokens > self.max_num_tokens
            || request.max_batch_size == 0
            || request.max_batch_size > self.max_batch_size
        {
            return Err(invalid(
                "FPM resource envelope exceeded: provide bounds for the requested positive rank-local scheduler envelope",
            ));
        }
        let (total, memory_breakdown) = if let Some(runtime) = &self.runtime_memory {
            if request.max_num_tokens != self.max_num_tokens
                || request.max_batch_size != self.max_batch_size
            {
                return Err(invalid(
                    "runtime memory requires the exact recorded rank-local scheduler settings; collect new runtime memory for changed settings",
                ));
            }
            if context > runtime.max_model_len {
                return Err(invalid(
                    "context_length exceeds runtime memory max_model_len",
                ));
            }
            if fraction != runtime.gpu_memory_utilization {
                return Err(invalid(
                    "memory_fraction_value must match runtime memory gpu_memory_utilization",
                ));
            }
            if request.cuda_graph_reserved_bytes != 0 {
                return Err(invalid(
                    "runtime memory already includes graph reservations; cuda_graph_reserved_bytes must be 0",
                ));
            }
            if (request.total_gpu_capacity_bytes as f64 * fraction).floor()
                < runtime.kv_cache_bytes as f64
            {
                return Err(invalid(
                    "GPU memory budget is smaller than the recorded runtime KV cache allocation",
                ));
            }
            (runtime.kv_cache_bytes, None)
        } else {
            let non_kv = self
                .non_kv_bytes()?
                .checked_add(request.cuda_graph_reserved_bytes)
                .filter(|bytes| *bytes <= MAX_EXACT_BYTES)
                .ok_or_else(|| {
                    invalid("total FPM non-KV bytes including CUDA graphs must not exceed 2**53")
                })?;
            let available =
                (request.total_gpu_capacity_bytes as f64 * fraction - non_kv as f64).floor();
            if available < 1.0 {
                return Err(invalid(
                    "no KV budget after non-KV resources and CUDA graphs",
                ));
            }
            (
                available as u64,
                Some(MemoryBreakdown {
                    weights_bytes: self.weights_bytes.unwrap(),
                    activations_bytes: self.activations_bytes.unwrap(),
                    runtime_overhead_bytes: self.runtime_overhead_bytes.unwrap(),
                    comm_overhead_bytes: self.comm_overhead_bytes.unwrap(),
                    cuda_graph_reserved_bytes: request.cuda_graph_reserved_bytes,
                }),
            )
        };
        let replay_cache = self.mamba_cache.as_ref().map(|cache| {
            let mut state = serde_json::json!({
                "bytes_per_request": cache.page_size_bytes * u64::from(cache.state_groups),
            });
            if cache.num_speculative_states > 0 {
                state["num_speculative_states"] = cache.num_speculative_states.into();
            }
            serde_json::json!({
                "block_size": cache.block_size_tokens,
                "prefix_match_unit": cache.prefix_match_unit,
                "num_gpu_blocks": total / cache.page_size_bytes - 1,
                "kv_cache_bytes_per_token": cache.page_size_bytes / u64::from(cache.block_size_tokens),
                "state_cache": state,
            })
        });
        let token_count = |bytes| self.kv_bytes_per_token.map(|rate| bytes / rate);
        let align = self
            .runtime_memory
            .as_ref()
            .is_some_and(|memory| memory.mamba_cache_mode == Some(FpmMambaCacheMode::Align));
        // The peak (`startup: true`) counts vLLM's startup count of each group:
        // the window cap with two batches in flight, and the startup blocks of
        // a state group in align mode. The steady occupancy (`startup: false`)
        // counts `peak_request_bytes`: one chunk for a window group and
        // `blocks_per_request` for a state group.
        let footprint = |tokens: u64, chunk: u32, startup: bool| {
            let bytes = if let Some(cache) = &self.mamba_cache {
                let pages = tokens.div_ceil(u64::from(cache.block_size_tokens));
                // Peak includes old/new state plus a partial attention source.
                pages
                    .checked_add(
                        u64::from(cache.state_groups)
                            * (2 + u64::from(cache.num_speculative_states))
                            + 1,
                    )
                    .and_then(|pages| pages.checked_mul(cache.page_size_bytes))
            } else if self.cache_layout == FpmCacheLayout::Linear {
                tokens.checked_mul(self.kv_bytes_per_token.unwrap())
            } else {
                self.cache_groups.iter().try_fold(0u64, |sum, group| {
                    let bytes = if startup {
                        group.startup_request_bytes(tokens, chunk, align)
                    } else {
                        group.peak_request_bytes(tokens, chunk)
                    };
                    sum.checked_add(bytes.ok()?)
                })
            };
            bytes
                .filter(|bytes| *bytes <= MAX_EXACT_BYTES)
                .ok_or_else(|| invalid("cache request allocation exceeds 2**53 bytes"))
        };
        let request_peak_cache_bytes = footprint(context, request.max_num_tokens, true)?;
        let request_occupancy_cache_bytes = request
            .request_occupancy_tokens
            .map(|tokens| {
                if tokens == 0 || tokens > context {
                    return Err(invalid(
                        "request_occupancy_tokens must be positive and within context_length",
                    ));
                }
                footprint(tokens, occupancy_chunk, false)
            })
            .transpose()?;
        Ok(FpmCacheBudget {
            total_gpu_capacity_bytes: request.total_gpu_capacity_bytes,
            total_kv_size_bytes: total,
            kv_size_per_token_bytes: self.kv_bytes_per_token,
            total_kv_size_tokens: token_count(total),
            source: "profile".into(),
            memory_breakdown,
            tolerance_adjusted: request.tolerance_fraction.map(|tolerance| {
                let bytes = (total as f64 * (1.0 - tolerance)).floor() as u64;
                FpmCacheBudgetAdjusted {
                    tolerance_fraction: tolerance,
                    total_kv_size_bytes: bytes,
                    total_kv_size_tokens: token_count(bytes),
                }
            }),
            resource_provenance: self.provenance.clone(),
            cache_layout: self.cache_layout,
            cache_groups: self.cache_groups.clone(),
            request_peak_cache_bytes,
            request_occupancy_cache_bytes,
            replay_cache,
        })
    }
}

impl ForwardPassPerfModel {
    /// Check a selected decode estimator before replaying with a warm destination.
    /// By default use the cache groups of this worker's own deployment.
    pub fn validate_warm_decode_timing(
        &self,
        groups: Option<&[FpmCacheGroup]>,
        max_model_len: Option<usize>,
        prefix_match_unit: Option<usize>,
    ) -> Result<(), AicError> {
        let Some(config) = self.provenance().map(|p| &p.config) else {
            return Ok(());
        };
        if config.worker_type != ForwardPassWorkerType::Decode
            || config.backend != BackendKind::Vllm
        {
            return Ok(());
        }
        if let Some(groups) = groups {
            for group in groups {
                group.validate()?;
            }
        }
        let resources = config.fpm_resources()?;
        let memory = resources.as_ref().and_then(|r| r.runtime_memory.as_ref());
        let groups = groups
            .or_else(|| resources.as_ref().map(|r| r.cache_groups.as_slice()))
            .unwrap_or_default();
        if crate::engine::GroupedPrefixRules::can_resume_before_transfer(
            groups,
            prefix_match_unit.or_else(|| memory?.hash_block_size_tokens.map(|n| n as usize)),
            config.backend_version.as_deref(),
            max_model_len.or_else(|| usize::try_from(memory?.max_model_len).ok()),
        ) {
            self.validate_decode_prefill_timing()?;
        }
        Ok(())
    }

    pub(crate) fn validate_decode_prefill_timing(&self) -> Result<(), AicError> {
        if let Some(engine) = self.native_engine() {
            return engine.validate_decode_prefill_timing();
        }
        if self
            .provenance()
            .is_some_and(|p| p.config.worker_type == ForwardPassWorkerType::Decode)
        {
            return Err(invalid(
                "warm grouped decode can recompute a prompt suffix, but fitted decode-role estimators accept only decode work. Use a destination estimator with prefill and decode support, or turn off decode prefix caching.",
            ));
        }
        Ok(())
    }

    pub fn estimate_cache_budget(
        &self,
        request: &FpmCacheBudgetRequest,
    ) -> Result<FpmCacheBudget, AicError> {
        self.provenance()
            .ok_or_else(|| invalid("cache resources require canonical model provenance"))?
            .config
            .estimate_cache_budget(request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(window: Option<u32>) -> FpmCacheGroup {
        FpmCacheGroup {
            name: "attention".into(),
            kind: FpmCacheKind::Attention,
            num_layers: 2,
            block_size_tokens: 16,
            page_size_bytes: 160,
            sliding_window: window,
            blocks_per_request: None,
            prefix_cacheable: None,
            transfer_bytes_per_block: None,
            prefill_checkpoint_blocks: None,
            prefill_checkpoint_alignment: None,
        }
    }

    fn state_group(blocks_per_request: Option<u32>) -> FpmCacheGroup {
        FpmCacheGroup {
            name: "state".into(),
            kind: FpmCacheKind::State,
            blocks_per_request,
            ..group(None)
        }
    }

    fn rejection(group: &FpmCacheGroup) -> String {
        match group.validate() {
            Err(AicError::InvalidEngineConfig(message)) => message,
            other => panic!("expected an invalid cache group, got {other:?}"),
        }
    }

    fn memory_rejection(memory: &FpmRuntimeMemoryConfig) -> String {
        match memory.validate() {
            Err(AicError::InvalidEngineConfig(message)) => message,
            other => panic!("expected an invalid runtime memory record, got {other:?}"),
        }
    }

    fn resources() -> FpmResourceConfig {
        FpmResourceConfig {
            weights_bytes: Some(100),
            activations_bytes: Some(20),
            runtime_overhead_bytes: Some(30),
            comm_overhead_bytes: Some(50),
            runtime_memory: None,
            kv_bytes_per_token: None,
            cache_layout: FpmCacheLayout::Grouped,
            cache_groups: vec![group(Some(32))],
            mamba_cache: None,
            max_num_tokens: 128,
            max_batch_size: 8,
            provenance: "Hand-derived rank-local byte fixture".into(),
        }
    }

    fn request() -> FpmCacheBudgetRequest {
        FpmCacheBudgetRequest {
            total_gpu_capacity_bytes: 1000,
            memory_fraction_kind: "of_total".into(),
            memory_fraction_value: 0.8,
            max_num_tokens: 128,
            max_batch_size: 8,
            context_length: None,
            request_occupancy_tokens: None,
            cuda_graph_reserved_bytes: 20,
            tolerance_fraction: Some(0.1),
        }
    }

    fn runtime_resources() -> FpmResourceConfig {
        FpmResourceConfig {
            weights_bytes: None,
            activations_bytes: None,
            runtime_overhead_bytes: None,
            comm_overhead_bytes: None,
            runtime_memory: Some(FpmRuntimeMemoryConfig {
                kv_cache_bytes: 600,
                gpu_memory_utilization: 0.8,
                max_model_len: 4096,
                provenance: "Synthetic initialized-worker cache allocation".into(),
                enable_prefix_caching: None,
                mamba_cache_mode: None,
                hash_block_size_tokens: None,
                runtime_framework_version: None,
                model_dtype: None,
            }),
            ..resources()
        }
    }

    #[test]
    fn model_dtype_prefix_requires_a_value() {
        let mut memory = runtime_resources().runtime_memory.unwrap();
        for (dtype, valid) in [
            (None, true),
            (Some("torch.bfloat16"), true),
            (Some("float7"), false),
            (Some("double"), true),
            (Some("torch.float64"), true),
            (Some("auto"), false),
            (Some("unknown"), false),
            (Some("torch."), false),
            (Some(" TORCH. "), false),
        ] {
            memory.model_dtype = dtype.map(str::to_owned);
            assert_eq!(memory.validate().is_ok(), valid);
            let evidence = serde_json::json!({"runtime_settings":{"model_config":{"dtype":dtype}}});
            assert_eq!(
                super::super::NixlIdentity::observed(None, &evidence.to_string(), None, None, None)
                    .is_ok(),
                valid
            );
        }
    }

    #[test]
    fn mamba_budget_counts_one_shared_pool_null_page_and_scratch_states() {
        let mut resources = runtime_resources();
        resources.cache_layout = FpmCacheLayout::MambaAlign;
        resources.cache_groups.clear();
        resources.runtime_memory.as_mut().unwrap().kv_cache_bytes = 640;
        resources.mamba_cache = Some(FpmMambaCache {
            state_storage: "full_state".into(),
            block_size_tokens: 8,
            page_size_bytes: 64,
            state_groups: 2,
            prefix_match_unit: 2,
            num_speculative_states: 3,
        });
        let mut request = request();
        request.cuda_graph_reserved_bytes = 0;
        let budget = resources.estimate_budget(&request, 16, 1).unwrap();
        assert_eq!(budget.total_kv_size_bytes, 640);
        assert_eq!(budget.total_kv_size_tokens, None);
        assert_eq!(budget.request_peak_cache_bytes, 832);
        assert_eq!(
            budget.replay_cache.unwrap(),
            serde_json::json!({
                "block_size": 8, "prefix_match_unit": 2, "num_gpu_blocks": 9,
                "kv_cache_bytes_per_token": 8,
                "state_cache": {"bytes_per_request": 128, "num_speculative_states": 3},
            })
        );
        for policy in ["replayssm", "recoverssm"] {
            resources.mamba_cache.as_mut().unwrap().state_storage = policy.into();
            assert!(
                resources
                    .validate()
                    .unwrap_err()
                    .to_string()
                    .contains("state_storage=full_state")
            );
        }
        resources.mamba_cache.as_mut().unwrap().state_storage = "full_state".into();
        let mut missing_policy = serde_json::to_value(&resources).unwrap();
        missing_policy["mamba_cache"]
            .as_object_mut()
            .unwrap()
            .remove("state_storage");
        assert!(serde_json::from_value::<FpmResourceConfig>(missing_policy).is_err());
        resources.runtime_memory.as_mut().unwrap().kv_cache_bytes = 641;
        assert!(resources.validate().is_err());
        resources.runtime_memory.as_mut().unwrap().kv_cache_bytes = 640;
        let mut scalar = resources.clone();
        scalar.kv_bytes_per_token = Some(8);
        assert!(
            scalar
                .validate()
                .unwrap_err()
                .to_string()
                .contains("Mamba shared pool requires runtime_memory")
        );
        let cache = resources.mamba_cache.as_mut().unwrap();
        cache.prefix_match_unit = 3;
        assert!(
            resources
                .validate()
                .unwrap_err()
                .to_string()
                .contains("prefix_match_unit must divide block_size_tokens")
        );
    }

    fn role_config() -> ForwardPassPerfModelConfig {
        let mut config = ForwardPassPerfModelConfig::new(
            "test/model",
            "test_gpu",
            BackendKind::Vllm,
            ForwardPassWorkerType::Prefill,
        );
        config.backend_version = Some("0.27.0".into());
        let deployment = serde_json::json!({
            "system": "test_gpu", "backend": "vllm", "backend_version": "0.27.0",
            "tp": 1, "dp": 1, "moe_tp": 1, "moe_ep": 1,
            "worker_type": "prefill", "resources": runtime_resources(),
        });
        let mut decode = deployment.clone();
        decode["worker_type"] = "decode".into();
        decode["resources"]["runtime_memory"]["kv_cache_bytes"] = 700.into();
        decode["resources"]["max_batch_size"] = 4.into();
        config.fpm_profile = Some(
            serde_json::json!({
                "model": "test/model", "deployments": [deployment, decode],
            })
            .as_object()
            .unwrap()
            .clone(),
        );
        config
    }

    fn round_config() -> ForwardPassPerfModelConfig {
        let mut config = role_config();
        config.nextn = 3;
        config.estimation_mode = super::super::EstimationMode::FpmInterpolation;
        config.estimator_config.fpm_interpolation.method =
            super::super::FpmInterpolationMethod::Direct;
        let profile = config.fpm_profile.as_mut().unwrap();
        profile.insert("model_revision".into(), "1".repeat(40).into());
        for deployment in profile["deployments"].as_array_mut().unwrap() {
            deployment["execution_profile"] = serde_json::json!({
                "kind": "speculative_round", "method": "eagle3", "num_draft_tokens": 3,
                "draft_model": "test/draft", "draft_revision": "2".repeat(40),
                "timing_scope": "model_step_cuda"
            });
            let resources = deployment["resources"].as_object_mut().unwrap();
            resources.insert("cache_layout".into(), "linear".into());
            resources.insert("kv_bytes_per_token".into(), 10.into());
            resources.remove("cache_groups");
        }
        config
    }

    #[test]
    fn speculative_round_keeps_observed_capacity_and_identity_after_reload() {
        let config = round_config();
        config.validate().unwrap();
        let reloaded: ForwardPassPerfModelConfig =
            serde_json::from_str(&serde_json::to_string(&config).unwrap()).unwrap();
        assert_eq!(reloaded.nextn, 3);
        assert_eq!(
            config.fpm_execution_binding().unwrap(),
            reloaded.fpm_execution_binding().unwrap()
        );
        let resources = reloaded.fpm_resources().unwrap().unwrap();
        let mut query = request();
        query.cuda_graph_reserved_bytes = 0;
        query.tolerance_fraction = None;
        let budget = resources.estimate_budget(&query, 4096, 1).unwrap();
        // The recorded usable pool is 600 bytes at 10 bytes/token. SD has
        // already affected that observation; neither draft depth nor TP is a
        // second capacity multiplier or memory deduction.
        assert_eq!(budget.total_kv_size_bytes, 600);
        assert_eq!(budget.total_kv_size_tokens, Some(60));
        assert_eq!(budget.memory_breakdown, None);
        query.cuda_graph_reserved_bytes = 20;
        assert!(resources.estimate_budget(&query, 4096, 1).is_err());
    }

    #[test]
    fn unmodeled_observed_cache_never_supplies_a_simulated_capacity() {
        let mut config = round_config();
        for deployment in config.fpm_profile.as_mut().unwrap()["deployments"]
            .as_array_mut()
            .unwrap()
        {
            let resources = deployment["resources"].as_object_mut().unwrap();
            resources.insert("cache_layout".into(), "unmodeled".into());
            resources.remove("kv_bytes_per_token");
        }
        let resources = config.fpm_resources().unwrap().unwrap();
        assert!(
            resources
                .require_memory()
                .unwrap_err()
                .to_string()
                .contains("unmodeled")
        );
        assert!(
            resources
                .estimate_budget(&request(), 4096, 1)
                .unwrap_err()
                .to_string()
                .contains("unmodeled")
        );
        let mut invalid = resources.clone();
        invalid.kv_bytes_per_token = Some(10);
        let geometry =
            "unmodeled cache requires runtime_memory without scalar or grouped cache geometry";
        assert!(
            invalid
                .validate()
                .unwrap_err()
                .to_string()
                .contains(geometry)
        );
        invalid.kv_bytes_per_token = None;
        invalid.runtime_memory = None;
        assert!(
            invalid
                .validate()
                .unwrap_err()
                .to_string()
                .contains(geometry)
        );
    }

    #[test]
    fn speculative_round_requires_matching_depth_direct_selection_and_observed_memory() {
        let config = round_config();
        for depth in [0, 2, 4] {
            let mut invalid = config.clone();
            invalid.nextn = depth;
            assert!(invalid.validate().is_err());
            assert!(invalid.fpm_resources().is_err());
        }
        let mut invalid = config.clone();
        invalid.estimation_mode = super::super::EstimationMode::Auto;
        assert!(invalid.validate().is_err());
        invalid = config.clone();
        invalid.estimator_config.fpm_interpolation.method =
            super::super::FpmInterpolationMethod::Sol;
        assert!(invalid.validate().is_err());
        invalid = config.clone();
        invalid.fallback_policy = super::super::ForwardPassFallbackPolicy::Allow;
        assert!(invalid.validate().is_err());
        for replacement in [resources(), runtime_resources()] {
            let mut invalid = config.clone();
            invalid.fpm_profile.as_mut().unwrap()["deployments"][0]["resources"] =
                serde_json::to_value(replacement).unwrap();
            assert!(invalid.fpm_resources().is_err());
        }
        let mut invalid = config;
        let resources = invalid.fpm_profile.as_mut().unwrap()["deployments"][0]["resources"]
            .as_object_mut()
            .unwrap();
        resources.remove("runtime_memory");
        assert!(invalid.fpm_resources().is_err());
    }

    #[test]
    fn profile_resources_select_independent_roles_after_round_trip() {
        let config = role_config();
        let mut reloaded: ForwardPassPerfModelConfig =
            serde_json::from_str(&serde_json::to_string(&config).unwrap()).unwrap();
        let prefill = reloaded.fpm_resources().unwrap().unwrap();
        assert_eq!(prefill.runtime_memory.unwrap().kv_cache_bytes, 600);
        assert_eq!(prefill.max_batch_size, 8);
        reloaded.worker_type = ForwardPassWorkerType::Decode;
        let decode = reloaded.fpm_resources().unwrap().unwrap();
        assert_eq!(decode.runtime_memory.unwrap().kv_cache_bytes, 700);
        assert_eq!(decode.max_batch_size, 4);
        reloaded.worker_type = ForwardPassWorkerType::Aggregated;
        assert!(
            reloaded
                .fpm_resources()
                .unwrap_err()
                .to_string()
                .contains("no matching")
        );
    }

    #[test]
    fn legacy_shared_resources_are_preserved_without_role_inference() {
        let mut config = role_config();
        let deployments = config.fpm_profile.as_mut().unwrap()["deployments"]
            .as_array_mut()
            .unwrap();
        deployments.truncate(1);
        deployments[0]
            .as_object_mut()
            .unwrap()
            .remove("worker_type");
        for role in [
            ForwardPassWorkerType::Prefill,
            ForwardPassWorkerType::Decode,
            ForwardPassWorkerType::Aggregated,
        ] {
            config.worker_type = role;
            assert_eq!(
                config
                    .fpm_resources()
                    .unwrap()
                    .unwrap()
                    .runtime_memory
                    .unwrap()
                    .kv_cache_bytes,
                600
            );
        }
        assert!(
            config.fpm_profile.as_ref().unwrap()["deployments"][0]
                .get("worker_type")
                .is_none()
        );
    }

    #[test]
    fn resource_selection_rejects_ambiguous_shared_and_role_specific_profiles() {
        let mut config = role_config();
        config.fpm_profile.as_mut().unwrap()["deployments"][0]
            .as_object_mut()
            .unwrap()
            .remove("worker_type");
        assert!(
            config
                .fpm_resources()
                .unwrap_err()
                .to_string()
                .contains("cannot mix legacy")
        );
    }

    #[test]
    fn pending_memory_validates_but_cannot_produce_a_cache_budget() {
        let mut pending = resources();
        pending.activations_bytes = None;
        pending.validate().unwrap();
        let saved = serde_json::to_value(&pending).unwrap();
        assert!(saved.get("activations_bytes").is_none());
        assert!(saved.get("runtime_memory").is_none());
        assert_eq!(saved["weights_bytes"], 100);
        assert_eq!(
            serde_json::from_value::<FpmResourceConfig>(saved).unwrap(),
            pending
        );
        assert!(
            pending
                .estimate_budget(&request(), 4096, 1)
                .unwrap_err()
                .to_string()
                .contains("pending runtime profiling")
        );
    }

    #[test]
    fn runtime_memory_preserves_observed_capacity_without_a_breakdown() {
        let mut runtime = runtime_resources();
        runtime.validate().unwrap();
        let mut q = request();
        q.cuda_graph_reserved_bytes = 0;
        let grouped = runtime.estimate_budget(&q, 4096, 1).unwrap();
        assert_eq!(grouped.total_kv_size_bytes, 600);
        assert_eq!(grouped.total_kv_size_tokens, None);
        assert_eq!(grouped.memory_breakdown, None);
        // vLLM's startup count of the 32-token window with two batches of 128
        // tokens: cdiv(min(31 + 256, 4096), 16) + 1 = 19 pages of 160 bytes.
        assert_eq!(grouped.request_peak_cache_bytes, 3040);

        runtime.cache_layout = FpmCacheLayout::Linear;
        runtime.cache_groups.clear();
        runtime.kv_bytes_per_token = Some(10);
        q.total_gpu_capacity_bytes = 2000;
        let linear = runtime.estimate_budget(&q, 4096, 1).unwrap();
        // Runtime recorded 600 bytes: a larger device does not double capacity.
        // Ten bytes/token gives 60 raw tokens and 54 with a 10% margin.
        assert_eq!(linear.total_kv_size_bytes, 600);
        assert_eq!(linear.total_kv_size_tokens, Some(60));
        let adjusted = linear.tolerance_adjusted.unwrap();
        assert_eq!(adjusted.total_kv_size_bytes, 540);
        assert_eq!(adjusted.total_kv_size_tokens, Some(54));
        assert_eq!(linear.memory_breakdown, None);
        let saved = serde_json::to_value(&runtime).unwrap();
        assert!(saved.get("weights_bytes").is_none());
        assert_eq!(
            serde_json::from_value::<FpmResourceConfig>(saved).unwrap(),
            runtime
        );
    }

    #[test]
    fn steady_occupancy_keeps_runtime_scheduler_and_context_admission() {
        let runtime = runtime_resources();
        let mut q = request();
        q.cuda_graph_reserved_bytes = 0;
        q.request_occupancy_tokens = Some(1152);
        let budget = runtime.estimate_budget(&q, 4096, 1).unwrap();
        // A 32-token retained window can straddle three 16-token pages.
        // The peak counts vLLM's startup count with two batches of 128 tokens:
        // cdiv(min(31 + 256, 4096), 16) + 1 = 19 pages. Each page is 160 bytes.
        assert_eq!(budget.request_occupancy_cache_bytes, Some(480));
        assert_eq!(budget.request_peak_cache_bytes, 3040);
        q.max_num_tokens = 1;
        assert!(runtime.estimate_budget(&q, 4096, 1).is_err());
        q.max_num_tokens = 128;
        assert!(runtime.estimate_budget(&q, 8192, 1).is_err());
        q.request_occupancy_tokens = Some(4097);
        assert!(runtime.estimate_budget(&q, 4096, 1).is_err());
    }

    #[test]
    fn runtime_memory_rejects_changed_settings_and_invalid_evidence() {
        let runtime = runtime_resources();
        let mut q = request();
        q.cuda_graph_reserved_bytes = 0;
        for changed in [
            FpmCacheBudgetRequest {
                max_num_tokens: 64,
                ..q.clone()
            },
            FpmCacheBudgetRequest {
                max_batch_size: 4,
                ..q.clone()
            },
            FpmCacheBudgetRequest {
                memory_fraction_value: 0.9,
                ..q.clone()
            },
            FpmCacheBudgetRequest {
                cuda_graph_reserved_bytes: 1,
                ..q.clone()
            },
            FpmCacheBudgetRequest {
                total_gpu_capacity_bytes: 599,
                ..q.clone()
            },
            FpmCacheBudgetRequest {
                total_gpu_capacity_bytes: 749,
                ..q.clone()
            },
        ] {
            assert!(runtime.estimate_budget(&changed, 4096, 1).is_err());
        }
        assert!(runtime.estimate_budget(&q, 4097, 1).is_err());
        let mut mixed = runtime.clone();
        mixed.weights_bytes = Some(0);
        assert!(mixed.validate().is_err());
        let mut invalid = runtime.runtime_memory.clone().unwrap();
        for bytes in [0, MAX_EXACT_BYTES + 1] {
            invalid.kv_cache_bytes = bytes;
            assert!(invalid.validate().is_err());
        }
        invalid.kv_cache_bytes = MAX_EXACT_BYTES;
        invalid.validate().unwrap();
        for fraction in [0.0, -0.1, 1.1, f64::NAN, f64::INFINITY] {
            invalid.gpu_memory_utilization = fraction;
            assert!(invalid.validate().is_err());
        }
        invalid.gpu_memory_utilization = 1.0;
        invalid.max_model_len = 0;
        assert!(invalid.validate().is_err());
        invalid.max_model_len = 1;
        invalid.provenance = " ".into();
        assert!(invalid.validate().is_err());
    }

    #[test]
    fn runtime_memory_records_prefix_caching_evidence() {
        let plain = runtime_resources().runtime_memory.unwrap();
        // A record without the evidence serializes without its keys, as before.
        let plain_json = r#"{"kv_cache_bytes":600,"gpu_memory_utilization":0.8,"max_model_len":4096,"provenance":"Synthetic initialized-worker cache allocation"}"#;
        assert_eq!(serde_json::to_string(&plain).unwrap(), plain_json);
        let with = |caching, mode, hash_block| FpmRuntimeMemoryConfig {
            enable_prefix_caching: caching,
            mamba_cache_mode: mode,
            hash_block_size_tokens: hash_block,
            ..plain.clone()
        };

        // The probe's settings are valid and round trip, after the existing keys.
        let evidence = with(Some(true), Some(FpmMambaCacheMode::Align), Some(4));
        evidence.validate().unwrap();
        let saved = serde_json::to_string(&evidence).unwrap();
        assert_eq!(
            saved,
            r#"{"kv_cache_bytes":600,"gpu_memory_utilization":0.8,"max_model_len":4096,"provenance":"Synthetic initialized-worker cache allocation","enable_prefix_caching":true,"mamba_cache_mode":"align","hash_block_size_tokens":4}"#
        );
        assert_eq!(
            serde_json::from_str::<FpmRuntimeMemoryConfig>(&saved).unwrap(),
            evidence
        );
        // An explicit null is an absent value and is not written back.
        let mut nulls = serde_json::to_value(&plain).unwrap();
        for key in [
            "enable_prefix_caching",
            "mamba_cache_mode",
            "hash_block_size_tokens",
        ] {
            nulls[key] = serde_json::Value::Null;
        }
        let parsed = serde_json::from_value::<FpmRuntimeMemoryConfig>(nulls).unwrap();
        assert_eq!(parsed, plain);
        assert_eq!(serde_json::to_string(&parsed).unwrap(), plain_json);

        // The resource section validates the record, so it carries the evidence and the rules.
        let mut resources = runtime_resources();
        resources.runtime_memory = Some(evidence.clone());
        resources.validate().unwrap();
        let saved = serde_json::to_value(&resources).unwrap();
        assert_eq!(saved["runtime_memory"]["mamba_cache_mode"], "align");
        assert_eq!(
            serde_json::from_value::<FpmResourceConfig>(saved).unwrap(),
            resources
        );
        resources.runtime_memory = Some(with(Some(false), Some(FpmMambaCacheMode::Align), None));
        assert_eq!(
            resources.validate().unwrap_err().to_string(),
            "invalid engine config: mamba_cache_mode align requires enable_prefix_caching=true"
        );

        // `none` and an absent mode need no prefix caching; `align` does.
        for caching in [None, Some(false), Some(true)] {
            for mode in [None, Some(FpmMambaCacheMode::None)] {
                with(caching, mode, None).validate().unwrap();
            }
        }
        for caching in [None, Some(false)] {
            let align = with(caching, Some(FpmMambaCacheMode::Align), Some(4));
            assert_eq!(
                memory_rejection(&align),
                "mamba_cache_mode align requires enable_prefix_caching=true"
            );
        }
        // A hash block size must be positive; the largest u32 is valid.
        assert_eq!(
            memory_rejection(&with(None, None, Some(0))),
            "hash_block_size_tokens must be positive"
        );
        for size in [1, u32::MAX] {
            with(None, None, Some(size)).validate().unwrap();
        }
        // With both rules broken, the mode rule reports first, as in the Python model.
        let both = with(Some(false), Some(FpmMambaCacheMode::Align), Some(0));
        assert_eq!(
            memory_rejection(&both),
            "mamba_cache_mode align requires enable_prefix_caching=true"
        );

        // The wire names are `none` and `align`. vLLM's `all` is refused, and so is any other text.
        let mut wire = serde_json::to_value(&evidence).unwrap();
        for (text, mode) in [
            ("none", FpmMambaCacheMode::None),
            ("align", FpmMambaCacheMode::Align),
        ] {
            wire["mamba_cache_mode"] = text.into();
            let parsed = serde_json::from_value::<FpmRuntimeMemoryConfig>(wire.clone()).unwrap();
            assert_eq!(parsed.mamba_cache_mode, Some(mode));
        }
        for text in ["all", "Align", ""] {
            wire["mamba_cache_mode"] = text.into();
            assert!(serde_json::from_value::<FpmRuntimeMemoryConfig>(wire.clone()).is_err());
        }
    }

    #[test]
    fn runtime_memory_records_the_vllm_version_of_its_evidence() {
        let plain = runtime_resources().runtime_memory.unwrap();
        let observed = FpmRuntimeMemoryConfig {
            enable_prefix_caching: Some(true),
            hash_block_size_tokens: Some(4),
            runtime_framework_version: Some("0.33.0".into()),
            ..plain.clone()
        };
        observed.validate().unwrap();
        // The version follows the prefix-caching evidence and round trips.
        let saved = serde_json::to_string(&observed).unwrap();
        assert_eq!(
            saved,
            r#"{"kv_cache_bytes":600,"gpu_memory_utilization":0.8,"max_model_len":4096,"provenance":"Synthetic initialized-worker cache allocation","enable_prefix_caching":true,"hash_block_size_tokens":4,"runtime_framework_version":"0.33.0"}"#
        );
        assert_eq!(
            serde_json::from_str::<FpmRuntimeMemoryConfig>(&saved).unwrap(),
            observed
        );
        // An absent or null version is not written.
        let mut null = serde_json::to_value(&plain).unwrap();
        null["runtime_framework_version"] = serde_json::Value::Null;
        assert_eq!(
            serde_json::from_value::<FpmRuntimeMemoryConfig>(null).unwrap(),
            plain
        );
        // An empty version is refused, and so is a value that is not text.
        for text in ["", " "] {
            let empty = FpmRuntimeMemoryConfig {
                runtime_framework_version: Some(text.into()),
                ..plain.clone()
            };
            assert_eq!(
                memory_rejection(&empty),
                "runtime_framework_version must be nonempty"
            );
        }
        let mut number = serde_json::to_value(&plain).unwrap();
        number["runtime_framework_version"] = 33.into();
        assert!(serde_json::from_value::<FpmRuntimeMemoryConfig>(number).is_err());
        // The resource section validates the record.
        let mut resources = runtime_resources();
        resources.runtime_memory = Some(observed);
        resources.validate().unwrap();
        assert_eq!(
            serde_json::from_value::<FpmResourceConfig>(serde_json::to_value(&resources).unwrap())
                .unwrap(),
            resources
        );
    }

    #[test]
    fn grouped_page_boundaries_keep_full_history_and_evict_windows() {
        let local = group(Some(32));
        // First 32 tokens occupy two physical pages. Token 33 retains parts of
        // pages 0, 1, and 2; page 0 disappears only when its history is obsolete.
        assert_eq!(local.bytes_for_forward(0, 32).unwrap(), 320);
        assert_eq!(local.block_range(32, 33).unwrap(), 0..3);
        assert_eq!(local.block_range(48, 49).unwrap(), 1..4);
        assert_eq!(local.bytes_for_forward(64, 65).unwrap(), 480);
        assert_eq!(group(None).bytes_for_forward(64, 65).unwrap(), 800);
        // A 128-token prefill chunk keeps ten pages here, exceeding the window.
        assert_eq!(local.block_range(512, 640).unwrap(), 30..40);
        assert_eq!(local.bytes_for_forward(512, 640).unwrap(), 1600);
        assert!(local.bytes_for_forward(33, 32).is_err());
    }

    #[test]
    fn cache_budget_keeps_byte_tolerance_without_inventing_token_capacity() {
        let result = resources().estimate_budget(&request(), 4096, 1).unwrap();
        // 80% of 1000, minus 100+20+30+50 non-KV and 20 graph bytes.
        assert_eq!(result.total_kv_size_bytes, 580);
        assert_eq!(
            result
                .tolerance_adjusted
                .as_ref()
                .unwrap()
                .total_kv_size_bytes,
            522
        );
        assert_eq!(result.total_kv_size_tokens, None);
        assert_eq!(result.kv_size_per_token_bytes, None);
        assert_eq!(
            result.tolerance_adjusted.unwrap().total_kv_size_tokens,
            None
        );
        // 31 history tokens and two batches of 128 in-flight tokens span
        // cdiv(min(31 + 256, 4096), 16) + 1 = 19 pages of 160 bytes.
        assert_eq!(result.request_peak_cache_bytes, 3040);
        assert_eq!(
            result.memory_breakdown.unwrap().cuda_graph_reserved_bytes,
            20
        );
    }

    #[test]
    fn grouped_resources_validate_layout_and_exact_bytes() {
        let original = resources();
        assert_eq!(
            serde_json::from_str::<FpmResourceConfig>(&serde_json::to_string(&original).unwrap())
                .unwrap(),
            original
        );
        let mut bad = original.clone();
        bad.kv_bytes_per_token = Some(1);
        assert!(bad.validate().is_err());
        bad = original.clone();
        bad.cache_groups.push(bad.cache_groups[0].clone());
        assert!(bad.validate().is_err());
        bad = original.clone();
        bad.cache_groups[0].page_size_bytes = MAX_EXACT_BYTES;
        assert!(bad.cache_groups[0].bytes_for_forward(0, 17).is_err());
        bad.weights_bytes = Some(u64::MAX);
        assert!(bad.validate().is_err());
        let mut unknown = serde_json::to_value(original).unwrap();
        unknown["cache_groups"][0]["unknown_page_semantics"] = true.into();
        assert!(serde_json::from_value::<FpmResourceConfig>(unknown).is_err());
    }

    #[test]
    fn grouped_budget_rejects_invalid_fraction_envelope_and_capacity() {
        let r = resources();
        for fraction in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            let mut q = request();
            q.memory_fraction_value = fraction;
            assert!(r.estimate_budget(&q, 4096, 1).is_err());
        }
        for tolerance in [f64::NAN, -0.1, 1.0] {
            let mut q = request();
            q.tolerance_fraction = Some(tolerance);
            assert!(r.estimate_budget(&q, 4096, 1).is_err());
        }
        let mut q = request();
        q.max_batch_size = 9;
        assert!(r.estimate_budget(&q, 4096, 1).is_err());
        q = request();
        q.total_gpu_capacity_bytes = 0;
        assert!(r.estimate_budget(&q, 4096, 1).is_err());
        q = request();
        q.memory_fraction_value = 0.1;
        assert!(r.estimate_budget(&q, 4096, 1).is_err());
        q = request();
        q.cuda_graph_reserved_bytes = MAX_EXACT_BYTES;
        assert!(r.estimate_budget(&q, 4096, 1).is_err());
    }

    #[test]
    fn convolution_requires_an_explicit_retention_window() {
        let mut conv = group(None);
        conv.kind = FpmCacheKind::Convolution;
        assert!(conv.validate().is_err());
        conv.sliding_window = Some(4);
        conv.block_size_tokens = 4;
        conv.page_size_bytes = 8;
        // Token 9 uses pages containing 5..8 and 9..12, even for a four-token window.
        assert_eq!(conv.block_range(8, 9).unwrap(), 1..3);
        assert_eq!(conv.bytes_for_forward(8, 9).unwrap(), 16);
    }

    #[test]
    fn state_group_requires_blocks_and_rejects_windows() {
        state_group(Some(1)).validate().unwrap();
        for blocks in [None, Some(0)] {
            let state = state_group(blocks);
            assert_eq!(
                rejection(&state),
                "state cache groups require a positive blocks_per_request"
            );
            // An unusable group fails sizing instead of guessing a block count.
            assert!(state.block_range(0, 1).is_err());
            assert!(state.peak_request_bytes(1, 1).is_err());
        }
        let mut windowed = state_group(Some(1));
        windowed.sliding_window = Some(32);
        assert_eq!(
            rejection(&windowed),
            "state cache groups cannot have a sliding_window"
        );
        for (kind, window) in [
            (FpmCacheKind::Attention, None),
            (FpmCacheKind::Convolution, Some(32)),
        ] {
            let mut counted = group(window);
            counted.kind = kind;
            counted.blocks_per_request = Some(1);
            assert_eq!(
                rejection(&counted),
                "blocks_per_request applies only to state cache groups"
            );
        }
    }

    #[test]
    fn transfer_bytes_per_block_must_be_positive_and_exact() {
        let text = "transfer_bytes_per_block must be positive and at most 2**53";
        for base in [group(None), state_group(Some(1))] {
            let page = base.page_size_bytes;
            for bytes in [0, MAX_EXACT_BYTES + 1] {
                let invalid = FpmCacheGroup {
                    transfer_bytes_per_block: Some(bytes),
                    ..base.clone()
                };
                assert_eq!(rejection(&invalid), text);
            }
            // The connector can read more than the page of the group for one
            // block, so a value above the page is valid.
            for bytes in [1, page, page + 1, MAX_EXACT_BYTES] {
                FpmCacheGroup {
                    transfer_bytes_per_block: Some(bytes),
                    ..base.clone()
                }
                .validate()
                .unwrap();
            }
            // The marker has no rule of its own.
            for cacheable in [false, true] {
                FpmCacheGroup {
                    prefix_cacheable: Some(cacheable),
                    ..base.clone()
                }
                .validate()
                .unwrap();
            }
        }
        // The measured bytes that vLLM 0.32.0 reads for one attention block of
        // GLM-5.3-Flash at TP 4, against the page of 13,045,120 bytes of the
        // hand-made vLLM 0.31.0 profile (benchmarks/evidence/nixl-pd-transfer-bytes-20261115/).
        FpmCacheGroup {
            page_size_bytes: 13_045_120,
            transfer_bytes_per_block: Some(21_978_496),
            ..group(None)
        }
        .validate()
        .unwrap();
        // The kind checks run first, so an invalid group keeps its first error.
        let unusable = FpmCacheGroup {
            transfer_bytes_per_block: Some(0),
            ..state_group(None)
        };
        assert_eq!(
            rejection(&unusable),
            "state cache groups require a positive blocks_per_request"
        );
    }

    #[test]
    fn checkpoint_fields_need_a_state_group_and_each_other() {
        let blocks_text = "prefill_checkpoint_blocks requires a state group and must be 0 or 1";
        let alignment_text = "prefill_checkpoint_alignment requires prefill_checkpoint_blocks=1 and must be positive";
        let checkpoint = |blocks, alignment| FpmCacheGroup {
            prefill_checkpoint_blocks: blocks,
            prefill_checkpoint_alignment: alignment,
            ..state_group(Some(1))
        };
        for (blocks, alignment) in [(Some(0), None), (Some(1), None), (Some(1), Some(16))] {
            checkpoint(blocks, alignment).validate().unwrap();
        }
        let attention = FpmCacheGroup {
            prefill_checkpoint_blocks: Some(0),
            ..group(None)
        };
        assert_eq!(rejection(&attention), blocks_text);
        assert_eq!(rejection(&checkpoint(Some(2), None)), blocks_text);
        for (blocks, alignment) in [(None, Some(16)), (Some(0), Some(16)), (Some(1), Some(0))] {
            assert_eq!(rejection(&checkpoint(blocks, alignment)), alignment_text);
        }
        // The kind checks run first, so an invalid group keeps its first error.
        let unusable = FpmCacheGroup {
            prefill_checkpoint_blocks: Some(2),
            ..state_group(None)
        };
        assert_eq!(
            rejection(&unusable),
            "state cache groups require a positive blocks_per_request"
        );
    }

    #[test]
    fn state_group_holds_a_fixed_range_for_any_length() {
        let state = state_group(Some(2));
        // No tokens, no state; any positive target holds the same two blocks.
        assert_eq!(state.block_range(0, 0).unwrap(), 0..0);
        assert_eq!(state.block_range(0, 1).unwrap(), 0..2);
        assert_eq!(state.block_range(4, 8).unwrap(), 0..2);
        assert_eq!(state.block_range(100_000, 100_001).unwrap(), 0..2);
        assert!(state.block_range(5, 4).is_err());
        assert_eq!(state.bytes_for_forward(0, 0).unwrap(), 0);
        assert_eq!(state.bytes_for_forward(100_000, 100_001).unwrap(), 320);
        let two_blocks = 2 * state.page_size_bytes;
        assert_eq!(state.peak_request_bytes(1, 1).unwrap(), two_blocks);
        assert_eq!(
            state.peak_request_bytes(1_000_000, 8_192).unwrap(),
            two_blocks
        );
        // The exact-byte limit still applies: 2**53 passes, twice that fails.
        let mut huge = state_group(Some(1));
        huge.page_size_bytes = MAX_EXACT_BYTES;
        assert_eq!(huge.peak_request_bytes(1, 1).unwrap(), MAX_EXACT_BYTES);
        huge.blocks_per_request = Some(2);
        assert!(huge.bytes_for_forward(0, 1).is_err());
        assert!(huge.peak_request_bytes(1, 1).is_err());
    }

    #[test]
    fn glm_shaped_groups_charge_five_pool_blocks_of_state() {
        // GLM-5.3-Flash at TP 4, fp8, k = 0: one MLA indexer group and five
        // fixed per-request state groups (four KDA groups and the kpool tail).
        // Every group uses 13,045,120-byte pool blocks, and each state group
        // holds one block per request. The tail records its 4-token ring block.
        let pool_group = |name: &str, kind, num_layers, blocks_per_request| FpmCacheGroup {
            name: name.into(),
            kind,
            num_layers,
            block_size_tokens: 2_176,
            page_size_bytes: 13_045_120,
            sliding_window: None,
            blocks_per_request,
            prefix_cacheable: None,
            transfer_bytes_per_block: None,
            prefill_checkpoint_blocks: None,
            prefill_checkpoint_alignment: None,
        };
        let attention = pool_group("mla_indexer", FpmCacheKind::Attention, 22, None);
        let states = [
            FpmCacheGroup {
                block_size_tokens: 4,
                ..pool_group("kpool_tail", FpmCacheKind::State, 11, Some(1))
            },
            pool_group("kda_0", FpmCacheKind::State, 9, Some(1)),
            pool_group("kda_1", FpmCacheKind::State, 9, Some(1)),
            pool_group("kda_2", FpmCacheKind::State, 8, Some(1)),
            pool_group("kda_3", FpmCacheKind::State, 8, Some(1)),
        ];
        let peak = |group: &FpmCacheGroup| group.peak_request_bytes(8_192, 8_192).unwrap();
        // 8,192 tokens fill four attention blocks; the state adds five more.
        assert_eq!(peak(&attention), 52_180_480);
        let state_bytes: u64 = states.iter().map(peak).sum();
        assert_eq!(state_bytes, 65_225_600);
        assert_eq!(peak(&attention) + state_bytes, 117_406_080);

        // The budget sums the same groups for its per-request bounds.
        let mut grouped = resources();
        grouped.cache_groups = std::iter::once(attention).chain(states).collect();
        grouped.max_num_tokens = 8_192;
        let mut query = request();
        query.max_num_tokens = 8_192;
        query.request_occupancy_tokens = Some(8_192);
        let budget = grouped.estimate_budget(&query, 8_192, 1).unwrap();
        assert_eq!(budget.request_peak_cache_bytes, 117_406_080);
        assert_eq!(budget.request_occupancy_cache_bytes, Some(117_406_080));
    }

    #[test]
    fn align_profile_peak_counts_the_startup_blocks_of_each_state_group() {
        // The groups of the test above: one attention group and five state
        // groups of 13,045,120-byte pool blocks with 2,176-token blocks. The
        // four KDA groups are Mamba specs and take part in prefix caching; the
        // 4-token tail is a ring and does not.
        const PAGE: u64 = 13_045_120;
        let pool_group =
            |name: &str, kind, block_size_tokens, blocks_per_request, cacheable| FpmCacheGroup {
                name: name.into(),
                kind,
                num_layers: 1,
                block_size_tokens,
                page_size_bytes: PAGE,
                sliding_window: None,
                blocks_per_request,
                prefix_cacheable: cacheable,
                transfer_bytes_per_block: None,
                prefill_checkpoint_blocks: None,
                prefill_checkpoint_alignment: None,
            };
        let groups = |kda_cacheable: Option<bool>, checkpoint: Option<u32>| {
            let mut groups = vec![
                pool_group(
                    "mla_indexer",
                    FpmCacheKind::Attention,
                    2_176,
                    None,
                    Some(true),
                ),
                pool_group("kpool_tail", FpmCacheKind::State, 4, Some(1), Some(false)),
            ];
            for i in 0..4 {
                groups.push(FpmCacheGroup {
                    prefill_checkpoint_blocks: checkpoint,
                    prefill_checkpoint_alignment: (checkpoint == Some(1)).then_some(16),
                    ..pool_group(
                        &format!("kda_{i}"),
                        FpmCacheKind::State,
                        2_176,
                        Some(1),
                        kda_cacheable,
                    )
                });
            }
            groups
        };
        let budget_with = |mode: Option<Option<FpmMambaCacheMode>>,
                           groups: Vec<FpmCacheGroup>,
                           occupancy: Option<u64>| {
            let mut resources = match mode {
                None => resources(),
                Some(mode) => {
                    let mut resources = runtime_resources();
                    let memory = resources.runtime_memory.as_mut().unwrap();
                    memory.max_model_len = 8_192;
                    memory.enable_prefix_caching = Some(true);
                    memory.mamba_cache_mode = mode;
                    resources
                }
            };
            resources.cache_groups = groups;
            resources.max_num_tokens = 8_192;
            let mut query = request();
            query.max_num_tokens = 8_192;
            query.cuda_graph_reserved_bytes = 0;
            query.request_occupancy_tokens = occupancy;
            let budget = resources.estimate_budget(&query, 8_192, 1).unwrap();
            (
                budget.request_peak_cache_bytes,
                budget.request_occupancy_cache_bytes,
            )
        };
        let budget = |mode, groups| budget_with(mode, groups, Some(8_192));
        let align = Some(Some(FpmMambaCacheMode::Align));
        // 8,192 tokens fill cdiv(8,192, 2,176) = 4 attention blocks, and the
        // ring holds 1 block in every mode (`kv_cache_interface.py:982-985`
        // at v0.33). In align mode vLLM's startup check counts `2 + k + c`
        // blocks for a Mamba group (`kv_cache_interface.py:1083-1094` at
        // v0.31, `:1076-1082` at v0.32, `:1135-1141` at v0.33), with
        // k = 0: 4 + 1 + 4 * 2 = 13 blocks without a
        // checkpoint block and 4 + 1 + 4 * 3 = 17 with one. In mode `none`
        // vLLM counts `1 + k`, the steady count: 4 + 1 + 4 = 9. The steady
        // occupancy of one decode token counts 9 blocks in every case.
        let steady = Some(9 * PAGE);
        for checkpoint in [None, Some(0)] {
            assert_eq!(
                budget(align, groups(Some(true), checkpoint)),
                (13 * PAGE, steady)
            );
        }
        assert_eq!(13 * PAGE, 169_586_560);
        assert_eq!(
            budget(align, groups(Some(true), Some(1))),
            (17 * PAGE, steady)
        );
        assert_eq!(17 * PAGE, 221_767_040);
        // A budget without an occupancy query counts the same peak.
        assert_eq!(
            budget_with(align, groups(Some(true), Some(1)), None),
            (17 * PAGE, None)
        );
        // Mode `none`, no recorded mode, no runtime memory, and KDA groups of
        // a profile imported before `prefix_cacheable` existed keep the
        // steady count of each state group.
        for (mode, cacheable) in [
            (Some(Some(FpmMambaCacheMode::None)), Some(true)),
            (Some(None), Some(true)),
            (None, Some(true)),
            (align, None),
        ] {
            assert_eq!(budget(mode, groups(cacheable, Some(1))), (9 * PAGE, steady));
        }
        assert_eq!(9 * PAGE, 117_406_080);

        // A KDA group alone gives its startup pages only in align mode, and
        // keeps the checks and the exact-byte limit of the steady bound.
        let kda = &groups(Some(true), Some(1))[2];
        assert_eq!(
            kda.startup_request_bytes(8_192, 8_192, true).unwrap(),
            3 * PAGE
        );
        assert_eq!(
            kda.startup_request_bytes(8_192, 8_192, false).unwrap(),
            PAGE
        );
        // A Mamba spec with one speculative block (k = 1) holds
        // `blocks_per_request` = 1 + k = 2 blocks; its startup count is
        // 2 + k + c = 2 + 1 + 1 = 4.
        let speculative = FpmCacheGroup {
            blocks_per_request: Some(2),
            ..kda.clone()
        };
        assert_eq!(
            speculative
                .startup_request_bytes(8_192, 8_192, true)
                .unwrap(),
            4 * PAGE
        );
        for (context, chunk) in [(0, 1), (1, 0)] {
            assert_eq!(
                kda.startup_request_bytes(context, chunk, true)
                    .unwrap_err()
                    .to_string(),
                kda.peak_request_bytes(context, chunk)
                    .unwrap_err()
                    .to_string()
            );
        }
        let mut huge = FpmCacheGroup {
            page_size_bytes: MAX_EXACT_BYTES / 2,
            prefill_checkpoint_blocks: Some(0),
            prefill_checkpoint_alignment: None,
            ..kda.clone()
        };
        // 2 * 2**52 = 2**53 passes; 3 * 2**52 does not.
        assert_eq!(
            huge.startup_request_bytes(1, 1, true).unwrap(),
            MAX_EXACT_BYTES
        );
        huge.prefill_checkpoint_blocks = Some(1);
        huge.prefill_checkpoint_alignment = Some(16);
        match huge.startup_request_bytes(1, 1, true) {
            Err(AicError::InvalidEngineConfig(message)) => {
                assert_eq!(message, "cache request allocation exceeds 2**53 bytes")
            }
            other => panic!("expected the exact-byte refusal, got {other:?}"),
        }
        let mut unusable = kda.clone();
        unusable.blocks_per_request = None;
        assert_eq!(
            unusable
                .startup_request_bytes(8_192, 8_192, true)
                .unwrap_err()
                .to_string(),
            unusable
                .peak_request_bytes(8_192, 8_192)
                .unwrap_err()
                .to_string()
        );
    }

    #[test]
    fn state_group_serde_round_trip_omits_absent_blocks() {
        let attention = group(Some(32));
        // A group without a block count serializes exactly as before.
        assert_eq!(
            serde_json::to_string(&attention).unwrap(),
            r#"{"name":"attention","kind":"attention","num_layers":2,"block_size_tokens":16,"page_size_bytes":160,"sliding_window":32}"#
        );
        let state = state_group(Some(1));
        let saved = serde_json::to_value(&state).unwrap();
        assert_eq!(saved["kind"], "state");
        assert_eq!(saved["blocks_per_request"], 1);
        // A group saved without the checkpoint fields loads with both absent and saves unchanged.
        let earlier = r#"{"name":"state","kind":"state","num_layers":2,"block_size_tokens":16,"page_size_bytes":160,"sliding_window":null,"blocks_per_request":1}"#;
        let loaded = serde_json::from_str::<FpmCacheGroup>(earlier).unwrap();
        assert_eq!(loaded, state);
        assert_eq!(
            (
                loaded.prefill_checkpoint_blocks,
                loaded.prefill_checkpoint_alignment
            ),
            (None, None)
        );
        // It also loads without the prefix-caching marker and the transfer bytes.
        assert_eq!(
            (loaded.prefix_cacheable, loaded.transfer_bytes_per_block),
            (None, None)
        );
        assert_eq!(serde_json::to_string(&loaded).unwrap(), earlier);
        // Set fields follow the block count in declaration order.
        let marked = FpmCacheGroup {
            prefill_checkpoint_blocks: Some(1),
            prefill_checkpoint_alignment: Some(16),
            ..state_group(Some(1))
        };
        assert!(serde_json::to_string(&marked).unwrap().ends_with(
            r#""blocks_per_request":1,"prefill_checkpoint_blocks":1,"prefill_checkpoint_alignment":16}"#
        ));
        let transferred = FpmCacheGroup {
            prefix_cacheable: Some(false),
            transfer_bytes_per_block: Some(64),
            ..marked.clone()
        };
        assert!(serde_json::to_string(&transferred).unwrap().ends_with(
            r#""blocks_per_request":1,"prefix_cacheable":false,"transfer_bytes_per_block":64,"prefill_checkpoint_blocks":1,"prefill_checkpoint_alignment":16}"#
        ));
        for original in [attention, state, marked, transferred] {
            let saved = serde_json::to_string(&original).unwrap();
            assert_eq!(
                serde_json::from_str::<FpmCacheGroup>(&saved).unwrap(),
                original
            );
        }
    }
}
