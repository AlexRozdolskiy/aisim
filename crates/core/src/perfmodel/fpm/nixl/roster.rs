// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0

//! Modified vLLM scheduler group and hash block checks. See THIRD_PARTY_NOTICES.md
//! for the original paths, immutable revision, and Apache-2.0 license.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use num_bigint::BigUint;
use num_integer::Integer;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::{Capture, Worker};
use crate::AicError;

pub(super) fn invalid() -> AicError {
    AicError::InvalidEngineConfig("incomplete or conflicting grouped worker roster".into())
}

pub(super) fn cell_source(entry: &Value) -> Option<&str> {
    if entry["source"] == "vllm_initialized_cache" {
        entry["plan_sha256"].as_str()
    } else {
        entry
            .pointer("/observations_index/sha256")
            .and_then(Value::as_str)
    }
}

pub(super) fn sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit())
}

/// A finalized indexed collection records the formal index separately from the draft probe.
pub(super) fn validate_formal_index(cell: &Value, manifest: &Value) -> Result<(), AicError> {
    let Some(index) = cell.get("observations_index") else {
        return Ok(());
    };
    let invalid_index = || {
        AicError::InvalidEngineConfig(
            "conflicting formal observations index in grouped worker roster".into(),
        )
    };
    let compatibility = &manifest["runtime_compatibility"];
    for (field, key) in [
        ("observations_index", "path"),
        ("observations_sha256", "sha256"),
    ] {
        match compatibility.get(field) {
            Some(value) if *value == index[key] => {}
            None if manifest.get("source_artifacts").is_none() => {}
            _ => return Err(invalid_index()),
        }
    }
    if let Some(inventory) = manifest.get("source_artifacts") {
        let mut matches = inventory
            .as_array()
            .ok_or_else(invalid_index)?
            .iter()
            .filter(|file| file["path"] == index["path"]);
        if matches
            .next()
            .is_none_or(|file| file["sha256"] != index["sha256"])
            || matches.next().is_some()
        {
            return Err(invalid_index());
        }
    }
    Ok(())
}

pub(super) fn validate_probe(probe: &Value) -> Result<(), AicError> {
    let index = std::path::Path::new(
        probe["observations_index"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(invalid)?,
    );
    let sources = probe["source_artifacts"].as_array().ok_or_else(invalid)?;
    let resources = &probe["observed_resources"];
    if ["checkpoint", "configuration"]
        .iter()
        .any(|key| probe[key].as_str().is_none_or(str::is_empty))
        || ["model_metadata", "user_overrides"]
            .iter()
            .any(|key| !probe[key].is_object())
        || resources["runtime_memory"]["kv_cache_bytes"]
            .as_u64()
            .is_none_or(|n| n == 0)
        || resources["cache_groups"]
            .as_array()
            .is_none_or(Vec::is_empty)
        || sources.iter().any(|r| {
            r["path"].as_str().is_none_or(str::is_empty)
                || !r["sha256"].as_str().is_some_and(sha256)
        })
        || ![
            index.to_path_buf(),
            index.with_file_name("launch.json"),
            index.with_file_name("model-config.json"),
        ]
        .iter()
        .all(|path| {
            sources
                .iter()
                .any(|r| r["path"].as_str().map(std::path::Path::new) == Some(path.as_path()))
        })
    {
        return Err(invalid());
    }
    Ok(())
}

fn capacity_conflict() -> AicError {
    super::conflict("kv_cache_bytes")
}

// Older formal summaries stored only usable bytes. Compare every retained measurement
// of a field and derive the remaining fields only where the collector's inputs exist.
fn pool_field(key: &str, records: &[&Value]) -> Result<Option<u64>, AicError> {
    let mut result = None;
    for record in records {
        let Some(field) = record.get(key).filter(|v| !v.is_null()) else {
            continue;
        };
        let value = field.as_u64().ok_or_else(capacity_conflict)?;
        if value > 1 << 53 || result.is_some_and(|n| n != value) {
            return Err(capacity_conflict());
        }
        result = Some(value);
    }
    Ok(result)
}

struct RankCapacity {
    limit: Option<u64>,
    exact: bool,
}

fn measured_rank_capacity(
    row: &Value,
    worker: &Value,
    scheduler: &Value,
    recorded_page: Option<u64>,
    pool: &mut (Option<u64>, Option<u64>),
) -> Result<RankCapacity, AicError> {
    super::merge_observed(
        &mut pool.0,
        pool_field("num_blocks", &[row, worker, scheduler])?,
        "kv_cache_bytes",
    )?;
    super::merge_observed(
        &mut pool.1,
        pool_field("initial_free_blocks", &[row, scheduler])?,
        "kv_cache_bytes",
    )?;
    let (mut count, mut free) = *pool;
    let mut reserved = pool_field("reserved_blocks", &[row, scheduler])?;
    let mut last_reserved_id = None;
    if let Some(ids) = scheduler.get("permanent_reserved_block_ids") {
        let mut blocks = BTreeSet::new();
        for id in ids.as_array().ok_or_else(capacity_conflict)? {
            let id = id.as_u64().ok_or_else(capacity_conflict)?;
            if !blocks.insert(id) {
                return Err(capacity_conflict());
            }
        }
        let hybrid = worker["groups"]
            .as_array()
            .is_some_and(|groups| groups.iter().any(|g| g.get("layer_specs").is_some()));
        if blocks.is_empty()
            || hybrid && blocks.len() != 1
            || scheduler
                .get("null_block_id")
                .and_then(Value::as_u64)
                .is_some_and(|id| !blocks.contains(&id))
        {
            return Err(capacity_conflict());
        }
        last_reserved_id = blocks.last().copied();
        super::merge_observed(&mut reserved, Some(blocks.len() as u64), "kv_cache_bytes")?;
    }
    let mut allocated = pool_field("allocated_cache_bytes", &[row, worker])?;
    let mut page = recorded_page;
    super::merge_observed(
        &mut page,
        pool_field("page_size_bytes", &[row])?,
        "page_size_bytes",
    )?;
    let mut bytes = pool_field("kv_cache_bytes", &[row])?;
    if [free, allocated, page, bytes, reserved].contains(&Some(0))
        || count.is_some_and(|n| n < 2)
        || free.zip(count).is_some_and(|(f, n)| f >= n)
    {
        return Err(capacity_conflict());
    }
    if let Some(storage) = worker.get("storages") {
        let storage = storage
            .as_array()
            .filter(|s| !s.is_empty())
            .ok_or_else(capacity_conflict)?;
        let mut pointers = BTreeSet::new();
        let mut device = None;
        let mut total = 0_u64;
        for region in storage {
            let name = region["device"]
                .as_str()
                .filter(|d| d.starts_with("cuda:"))
                .ok_or_else(capacity_conflict)?;
            let pointer = super::positive(&region["pointer"]).ok_or_else(capacity_conflict)?;
            let size = pool_field("size_bytes", &[region])?
                .filter(|n| *n > 0)
                .ok_or_else(capacity_conflict)?;
            if device.replace(name).is_some_and(|d| d != name) || !pointers.insert(pointer) {
                return Err(capacity_conflict());
            }
            total = total.checked_add(size).ok_or_else(capacity_conflict)?;
        }
        super::merge_observed(&mut allocated, Some(total), "kv_cache_bytes")?;
    }
    if let (Some(n), Some(r)) = (free, reserved) {
        super::merge_observed(
            &mut count,
            Some(n.checked_add(r).ok_or_else(capacity_conflict)?),
            "kv_cache_bytes",
        )?;
    }
    if let (Some(allocated), Some(usable), Some(reserved)) = (allocated, bytes, reserved) {
        let retained = allocated
            .checked_sub(usable)
            .ok_or_else(capacity_conflict)?;
        if retained == 0 || !retained.is_multiple_of(reserved) {
            return Err(capacity_conflict());
        }
        super::merge_observed(&mut page, Some(retained / reserved), "kv_cache_bytes")?;
    }
    if let (Some(bytes), Some(free)) = (bytes, free) {
        if !bytes.is_multiple_of(free) {
            return Err(capacity_conflict());
        }
        super::merge_observed(&mut page, Some(bytes / free), "kv_cache_bytes")?;
    }
    if let (Some(allocated), Some(count)) = (allocated, count) {
        if !allocated.is_multiple_of(count) {
            return Err(capacity_conflict());
        }
        super::merge_observed(&mut page, Some(allocated / count), "kv_cache_bytes")?;
    }
    if let (Some(physical), Some(page)) = (allocated, page) {
        if !physical.is_multiple_of(page) {
            return Err(capacity_conflict());
        }
        super::merge_observed(&mut count, Some(physical / page), "kv_cache_bytes")?;
    }
    if let (Some(n), Some(r)) = (count, reserved) {
        super::merge_observed(
            &mut free,
            Some(n.checked_sub(r).ok_or_else(capacity_conflict)?),
            "kv_cache_bytes",
        )?;
    }
    if let (Some(count), Some(page)) = (count, page) {
        let physical = count.checked_mul(page).ok_or_else(capacity_conflict)?;
        super::merge_observed(&mut allocated, Some(physical), "kv_cache_bytes")?;
    }
    if let (Some(bytes), Some(page)) = (bytes, page) {
        if !bytes.is_multiple_of(page) {
            return Err(capacity_conflict());
        }
        super::merge_observed(&mut free, Some(bytes / page), "kv_cache_bytes")?;
    }
    if let (Some(free), Some(page)) = (free, page) {
        let usable = free.checked_mul(page).ok_or_else(capacity_conflict)?;
        super::merge_observed(&mut bytes, Some(usable), "kv_cache_bytes")?;
    }
    if count.is_some_and(|n| n < 2)
        || free == Some(0)
        || free.zip(count).is_some_and(|(f, n)| f >= n)
    {
        return Err(capacity_conflict());
    }
    super::merge_observed(&mut pool.0, count, "kv_cache_bytes")?;
    super::merge_observed(&mut pool.1, free, "kv_cache_bytes")?;
    let budget = pool_field("available_cache_bytes", &[row, worker])?;
    if budget == Some(0) || allocated.zip(budget).is_some_and(|(n, b)| n > b) {
        return Err(capacity_conflict());
    }
    if bytes.is_some_and(|n| n > 1 << 53)
        || allocated.is_some_and(|n| n > 1 << 53)
        || bytes.zip(allocated).is_some_and(|(b, a)| b >= a)
    {
        return Err(capacity_conflict());
    }
    let null = pool_field("null_block_id", &[scheduler])?;
    if pool_field("pool_count", &[scheduler])?.is_some_and(|n| n != 1)
        || pool_field("watermark_blocks", &[scheduler])?.is_some_and(|n| n != 0)
        || null.zip(count).is_some_and(|(id, n)| id >= n)
        || last_reserved_id.zip(count).is_some_and(|(id, n)| id >= n)
        || reserved == Some(0)
        || count
            .zip(free)
            .zip(reserved)
            .is_some_and(|((n, f), r)| n - f != r)
    {
        return Err(capacity_conflict());
    }
    // A sparse row can still bound the usable allocation. At least the null block is
    // reserved. Use its measured page size when that survived the original writer.
    let physical = allocated.or(budget);
    let mut limit = budget;
    if let Some(physical) = physical {
        let reserved = reserved.unwrap_or(1);
        let page = page.unwrap_or(1);
        let usable = (physical / page)
            .checked_sub(reserved)
            .and_then(|n| n.checked_mul(page))
            .filter(|n| *n > 0)
            .ok_or_else(capacity_conflict)?;
        limit = Some(usable);
    }
    if bytes.zip(limit).is_some_and(|(n, l)| n > l) {
        return Err(capacity_conflict());
    }
    Ok(RankCapacity {
        limit: bytes.or(limit),
        exact: bytes.is_some(),
    })
}

fn indexed_pool(worker: &Value, scheduler: &Value) -> Result<(), AicError> {
    let pool = worker["pool_id"]
        .as_str()
        .filter(|id| !id.trim().is_empty())
        .ok_or_else(capacity_conflict)?;
    let groups = worker["groups"].as_array().ok_or_else(capacity_conflict)?;
    let assigned = scheduler["group_pool_ids"]
        .as_array()
        .ok_or_else(capacity_conflict)?;
    if scheduler["pool_id"] != pool
        || groups.len() != assigned.len()
        || assigned.iter().any(|id| id != pool)
        || groups.iter().any(|g| g["pool_id"] != pool)
    {
        return Err(capacity_conflict());
    }
    Ok(())
}

fn check_scheduler_groups(groups: &[Value], scheduler: &Value) -> Result<(), AicError> {
    let scheduled = scheduler["groups"]
        .as_array()
        .filter(|s| s.len() == groups.len())
        .ok_or_else(capacity_conflict)?;
    for (group, saved) in groups.iter().zip(scheduled) {
        // The scheduler omits worker-only labels. For a uniform group vLLM
        // broadcasts the first named layer's concrete spec to the group.
        let saved = saved.as_object().ok_or_else(capacity_conflict)?;
        let mut expected: BTreeMap<_, _> = group
            .as_object()
            .ok_or_else(capacity_conflict)?
            .iter()
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        expected.remove("kind");
        expected.remove("layer_classes");
        if group["spec_type"]
            .as_str()
            .is_some_and(|s| s.ends_with(".UniformTypeKVCacheSpecs"))
        {
            let names = group["layer_names"]
                .as_array()
                .ok_or_else(capacity_conflict)?;
            let first = names
                .first()
                .and_then(Value::as_str)
                .and_then(|name| group["layer_specs"].get(name))
                .filter(|s| s.is_object())
                .ok_or_else(capacity_conflict)?;
            for (key, source) in [
                ("spec_type", "spec_type"),
                ("spec_page_size_bytes", "page_size_bytes"),
                ("dtype", "dtype"),
            ] {
                expected.insert(key, &first[source]);
            }
            let layers = saved
                .get("layer_specs")
                .and_then(Value::as_object)
                .ok_or_else(capacity_conflict)?;
            if layers.len() != names.len()
                || !names
                    .iter()
                    .all(|name| name.as_str().and_then(|n| layers.get(n)) == Some(first))
            {
                return Err(super::conflict("scheduler cache_groups"));
            }
            expected.insert("layer_specs", &saved["layer_specs"]);
        }
        if saved.len() != expected.len()
            || expected
                .into_iter()
                .any(|(key, value)| saved.get(key) != Some(value))
        {
            return Err(super::conflict("scheduler cache_groups"));
        }
    }
    Ok(())
}

fn tensor_dimensions(view: &Value) -> Option<Vec<(u64, u64)>> {
    let shape = view["shape"].as_array()?;
    let strides = view["stride_bytes"].as_array()?;
    if shape.is_empty() || shape.len() != strides.len() {
        return None;
    }
    shape
        .iter()
        .zip(strides)
        .map(|(n, stride)| Some((super::positive(n)?, stride.as_u64()?)))
        .collect()
}

/// Bounding span of a strided tensor whose elements occupy disjoint, aligned byte intervals.
fn checked_tensor_span(dimensions: &mut [(u64, u64)], item: u64) -> Option<u128> {
    dimensions.sort_unstable_by_key(|&(_, stride)| stride);
    let mut span = u128::from(item);
    for &(count, stride) in dimensions.iter() {
        if !stride.is_multiple_of(item) || count > 1 && u128::from(stride) < span {
            return None;
        }
        span = span.checked_add(u128::from(count - 1) * u128::from(stride))?;
    }
    Some(span)
}

/// Byte interval occupied by a v0.33 layer view in one physical pool block.
fn layer_view_interval(
    view: &Value,
    ratio: u64,
    storage_size: u64,
    split_sparse_mla: bool,
) -> Option<(u128, u128)> {
    let item = super::positive(&view["element_size_bytes"])?;
    let start = u128::from(view["storage_offset_bytes"].as_u64()?);
    let mut dimensions = tensor_dimensions(view)?;
    // The stock sparse binder splits the state axis into pages. The recorded
    // class and physical dimensions establish this stride even on an older capture.
    if split_sparse_mla
        && let &[(_, page_stride), (states, state_stride), _] = dimensions.as_slice()
        && states.checked_mul(state_stride) != Some(page_stride)
    {
        return None;
    }
    // The block axis is zero for the v0.33 layer-list format. Its in-page
    // extent covers only the kernel blocks of one pool block.
    let blocks = dimensions.first()?.0;
    dimensions[0].0 = ratio;
    let end = start.checked_add(super::layout::view_span(&dimensions, item)?)?;
    dimensions[0].0 = blocks;
    let span = checked_tensor_span(&mut dimensions, item)?;
    (start.checked_add(span)? <= u128::from(storage_size)).then_some((start, end))
}

/// Pool-block ownership for a v0.32 tensor. Layers or heads can enclose the block axis.
struct BlockOwnership {
    step: u64,
    planes: Vec<(u64, u64)>,
    periodic: bool,
}

impl BlockOwnership {
    fn from_view(
        dimensions: &[(u64, u64)],
        axis: usize,
        ratio: u64,
        count: u64,
        item: u64,
    ) -> Option<Self> {
        let kernel_stride = dimensions.get(axis)?.1;
        let step = kernel_stride.checked_mul(ratio)?;
        if step == 0 {
            return None;
        }
        let mut within = u128::from(item) + u128::from(ratio - 1) * u128::from(kernel_stride);
        let mut outer: Vec<_> = dimensions
            .iter()
            .enumerate()
            .filter(|&(i, &(n, _))| i != axis && n > 1)
            .map(|(_, &(n, stride))| (stride, n))
            .collect();
        outer.sort_unstable();
        let mut planes: Vec<(u64, u64)> = Vec::new();
        for (stride, n) in outer {
            if stride < step {
                within = within.checked_add(u128::from(n - 1) * u128::from(stride))?;
            } else if let Some((start, size)) = planes.last_mut()
                && start.checked_mul(*size) == Some(stride)
            {
                *size = size.checked_mul(n)?;
            } else {
                planes.push((stride, n));
            }
        }
        if within > u128::from(step) {
            return None;
        }
        let mut span = within.checked_add(u128::from(count - 1) * u128::from(step))?;
        let period = u128::from(count) * u128::from(step);
        let mut periodic = true;
        for &(stride, n) in &planes {
            if u128::from(stride) < span {
                return None;
            }
            span = span.checked_add(u128::from(n - 1) * u128::from(stride))?;
            periodic &= u128::from(stride).is_multiple_of(period);
        }
        Some(Self {
            step,
            planes,
            periodic,
        })
    }

    fn agrees(&self, other: &Self) -> bool {
        self.step == other.step && (self.planes == other.planes || self.periodic && other.periodic)
    }
}

/// vLLM v0.32.0 kv_cache_utils.py:get_kv_cache_config_from_groups overlays groups at the
/// same offset. A single allocation covers one group's layers in any KVCacheLayout order.
fn check_layer_strided_blocks(
    record: &Value,
    groups: &[Value],
    storages: &BTreeMap<&str, u64>,
    count: u64,
    cache_element_bytes: Option<u64>,
) -> Option<()> {
    let worker = &record["cache"];
    let runner = &worker["model_runner"];
    let v032 = record["runtime"]["version"]
        .as_str()
        .is_some_and(|version| version.starts_with("0.32."));
    if v032 && storages.len() != 1 {
        return None;
    }
    let stock_allocator = v032 && check_v032_gpu_allocator(record, runner)?;
    let mut group_kernels = BTreeMap::new();
    let mut layer_groups = BTreeMap::new();
    for (index, group) in groups.iter().enumerate() {
        for name in group["layer_names"].as_array()? {
            layer_groups.insert(name.as_str()?, (index, group));
        }
    }
    let mut aliases: BTreeMap<_, (BlockOwnership, BTreeSet<usize>, u128)> = BTreeMap::new();
    for row in worker["tensor_allocations"].as_array()? {
        if row["host_resident"] != false || row.get("shared_by").is_some() {
            return None;
        }
        let storage = row["storage_id"].as_str()?;
        let offset = row["offset"].as_u64()?;
        let layer_stride = super::positive(&row["layer_stride"])?;
        let names = row["layers"].as_array()?;
        let first_name = names.first()?.as_str()?;
        let (group_id, group) = *layer_groups.get(first_name)?;
        let first = &worker["layer_tensors"][first_name];
        for name in &names[1..] {
            let name = name.as_str()?;
            let other = &worker["layer_tensors"][name];
            if layer_groups.get(name)?.0 != group_id
                || [
                    "shape",
                    "stride_bytes",
                    "element_size_bytes",
                    "block_axis",
                    "kernel_block_size_tokens",
                ]
                .iter()
                .any(|&field| first[field] != other[field])
            {
                return None;
            }
        }
        // Analyze the whole [layer, ..view] tensor, including holes between head planes.
        let mut dimensions = tensor_dimensions(first)?;
        let axis = usize::try_from(first["block_axis"].as_u64()?).ok()?;
        if axis >= dimensions.len() || v032 && (axis != 0 || dimensions.len() != 4) {
            return None;
        }
        let item = super::positive(&first["element_size_bytes"])?;
        if cache_element_bytes.is_some_and(|expected| item != expected) {
            return None;
        }
        if let Some(page) = super::positive(&group["spec_page_size_bytes"]) {
            let logical = dimensions
                .iter()
                .try_fold(u128::from(item), |bytes, &(n, _)| {
                    bytes.checked_mul(u128::from(n))
                })?;
            if logical > u128::from(count) * u128::from(page) {
                return None;
            }
        }
        let kernel = super::positive(&first["kernel_block_size_tokens"])?;
        let block = super::positive(&group["block_size_tokens"])?;
        if !block.is_multiple_of(kernel) {
            return None;
        }
        if stock_allocator {
            let kernels = &runner["kernel_block_sizes"];
            if group_kernels
                .insert(group_id, kernel)
                .is_some_and(|other| other != kernel)
                || !kernels.is_null()
                    && (kernels.as_array()?.len() != groups.len()
                        || kernels.get(group_id).and_then(Value::as_u64) != Some(kernel))
            {
                return None;
            }
            if kernel < block {
                let stride = super::positive(&row["block_stride"])?;
                let state_bytes = dimensions[1]
                    .0
                    .checked_mul(dimensions[3].0)?
                    .checked_mul(item)?;
                let states = stride / state_bytes;
                // Stock split pages are dense. With token compression, the kernel may cover
                // floor(manager_states / ratio) states; a fixed-state spec always has one.
                if stride > layer_stride
                    || !stride.is_multiple_of(state_bytes)
                    || (states / (block / kernel) != dimensions[2].0
                        && (states != 1 || dimensions[2].0 != 1))
                    || group["spec_page_size_bytes"]
                        .as_u64()
                        .is_some_and(|n| n != stride)
                    || !group["page_size_padded"].is_null()
                    || !record["raw_cache_config"]["groups"][group_id]["page_size_padded"].is_null()
                {
                    return None;
                }
            }
        }
        dimensions.push((names.len() as u64, layer_stride));
        let ownership = BlockOwnership::from_view(&dimensions, axis, block / kernel, count, item)?;
        let end = u128::from(offset).checked_add(checked_tensor_span(&mut dimensions, item)?)?;
        if end > u128::from(*storages.get(storage)?) {
            return None;
        }
        if let Some((owner, group_ids, upper)) = aliases.get_mut(&(storage, offset)) {
            if !group_ids.insert(group_id) || !owner.agrees(&ownership) {
                return None;
            }
            *upper = (*upper).max(end);
        } else {
            aliases.insert(
                (storage, offset),
                (ownership, BTreeSet::from([group_id]), end),
            );
        }
    }
    let mut previous = None;
    for ((id, offset), (_, _, end)) in aliases {
        if previous.is_some_and(|(storage, upper)| storage == id && u128::from(offset) < upper) {
            return None;
        }
        previous = Some((id, end));
    }
    Some(())
}

// Torch 2.14 dtype.itemsize for the MLA indexer's recorded spec, including packed elements.
// The indexer binds its own dtype independently of the worker's requested KV precision.
fn indexer_element_bytes(dtype: &str) -> Option<u64> {
    Some(match dtype.strip_prefix("torch.")? {
        "int1" | "int2" | "int3" | "int4" | "int5" | "int6" | "int7" | "int8" | "uint1"
        | "uint2" | "uint3" | "uint4" | "uint5" | "uint6" | "uint7" | "uint8" | "bits1x8"
        | "bits2x4" | "bits4x2" | "bits8" | "bool" | "float4_e2m1fn_x2" | "float8_e4m3fn"
        | "float8_e4m3fnuz" | "float8_e5m2" | "float8_e5m2fnuz" | "float8_e8m0fnu" | "qint8"
        | "quint2x4" | "quint4x2" | "quint8" => 1,
        "bfloat16" | "bits16" | "float16" | "int16" | "uint16" => 2,
        "bcomplex32" | "complex32" | "float32" | "int32" | "qint32" | "uint32" => 4,
        "complex64" | "float64" | "int64" | "uint64" => 8,
        "complex128" => 16,
        _ => return None,
    })
}

fn stock_attention_views(spec: &Value, views: &[Value], precision: Option<&str>) -> Option<()> {
    let dtype = spec["dtype"].as_str()?;
    let width = if spec["spec_type"] == "vllm.v1.kv_cache_interface.MLAAttentionSpec"
        && spec["cache_role"] == "INDEXER"
    {
        Some(indexer_element_bytes(dtype)?)
    } else {
        // The stock observer preserves the storage dtype; uint8 can store a resolved FP8 cache.
        let precision = precision?;
        let normalize = |value| match value {
            "torch.bfloat16" => "bfloat16",
            "torch.float16" | "float16" => "half",
            "fp8_e4m3" | "fp8_e4m3fn" => "fp8",
            other => other,
        };
        let precision = normalize(precision);
        if normalize(dtype) != precision && !(dtype == "torch.uint8" && precision == "fp8") {
            return None;
        }
        match precision {
            "bfloat16" | "half" => Some(2),
            "fp8" => Some(1),
            _ => None,
        }
    };
    width
        .is_none_or(|bytes| views.iter().all(|v| v["element_size_bytes"] == bytes))
        .then_some(())
}

// Mamba binds the state tuple in the spec's order, contiguously from the layer's offset.
// Padding belongs to the page after the last state.
fn stock_mamba_views(state: &Value, views: &[Value], start: u64) -> Option<()> {
    let shapes = state["shapes"].as_array()?;
    let dtypes = state["dtypes"].as_array()?;
    if shapes.len() != views.len() || dtypes.len() != views.len() {
        return None;
    }
    let mut offset = start;
    for ((view, shape), dtype) in views.iter().zip(shapes).zip(dtypes) {
        let mut size = super::mamba_element_bytes(dtype)?;
        let shape = shape.as_array()?;
        let strides = view["stride_bytes"].as_array()?.get(1..)?;
        if view["storage_offset_bytes"] != offset
            || view["element_size_bytes"] != size
            || view["shape"].as_array()?.get(1..)? != shape
            || strides.len() != shape.len()
        {
            return None;
        }
        for (dimension, stride) in shape.iter().zip(strides).rev() {
            if *stride != size {
                return None;
            }
            size = size.checked_mul(super::positive(dimension)?)?;
        }
        offset = offset.checked_add(size)?;
    }
    (state["real_page_size_bytes"] == offset - start).then_some(())
}

fn check_tensor_blocks(
    record: &Value,
    groups: &[Value],
    cache_dtype: Option<&str>,
) -> Result<(), AicError> {
    let worker = &record["cache"];
    let count = super::positive(&worker["num_blocks"]).ok_or_else(capacity_conflict)?;
    let tensors = worker["layer_tensors"]
        .as_object()
        .ok_or_else(capacity_conflict)?;
    let mut storages = BTreeMap::new();
    for storage in worker["storages"]
        .as_array()
        .ok_or_else(capacity_conflict)?
    {
        let id = storage["storage_id"]
            .as_str()
            .ok_or_else(capacity_conflict)?;
        let size = super::positive(&storage["size_bytes"]).ok_or_else(capacity_conflict)?;
        if storages.insert(id, size).is_some() {
            return Err(capacity_conflict());
        }
    }
    let hybrid = groups.iter().any(|g| g.get("layer_specs").is_some());
    let rows = worker["tensor_allocations"]
        .as_array()
        .ok_or_else(capacity_conflict)?;
    let layer_strided = rows
        .iter()
        .any(|row| row.get("layers").is_some() || row.get("layer_stride").is_some());
    if layer_strided && record["runtime"]["version"] == "0.33.0" && storages.len() != 1 {
        return Err(capacity_conflict());
    }
    if !hybrid && layer_strided {
        let cache_element_bytes = match cache_dtype
            .and_then(super::canonical_cache_dtype)
            .as_deref()
        {
            Some("bfloat16" | "float16") => Some(2),
            Some("fp8") => Some(1),
            _ => None,
        };
        check_layer_strided_blocks(record, groups, &storages, count, cache_element_bytes)
            .ok_or_else(capacity_conflict)?;
    }
    let stock_layers = hybrid && stock_raw_writer(record) && stock_cache_normalizer(record);
    let kernels = worker["model_runner"]["kernel_block_sizes"].as_array();
    if hybrid && kernels.is_none_or(|rows| rows.len() != groups.len()) {
        return Err(capacity_conflict());
    }
    let mut used_storage = BTreeSet::new();
    let mut allocations = BTreeMap::new();
    for allocation in rows {
        let id = allocation["storage_id"]
            .as_str()
            .ok_or_else(capacity_conflict)?;
        let size = storages.get(id).ok_or_else(capacity_conflict)?;
        if allocation["size"].as_u64() != Some(*size)
            || allocation
                .get("host_resident")
                .is_some_and(|v| v.as_bool() != Some(false))
        {
            return Err(capacity_conflict());
        }
        used_storage.insert(id);
        let stride = allocation["block_stride"]
            .as_u64()
            .ok_or_else(capacity_conflict)?;
        // Older shared-slot captures use zero for an unpacked allocation.
        if stride == 0 && (hybrid || !allocation["shared_by"].is_array()) {
            return Err(capacity_conflict());
        }
        let offset = allocation["offset"]
            .as_u64()
            .ok_or_else(capacity_conflict)?;
        // The hybrid recorder binds each layer to its own offset. Only the older
        // shared-slot format can name several layers with shared_by.
        if hybrid && allocation.get("shared_by").is_some() {
            return Err(capacity_conflict());
        }
        let (layers, layer_stride) = if let Some(layers) = allocation["layers"].as_array() {
            (
                layers,
                allocation["layer_stride"]
                    .as_u64()
                    .ok_or_else(capacity_conflict)?,
            )
        } else {
            (
                allocation["shared_by"]
                    .as_array()
                    .ok_or_else(capacity_conflict)?,
                0,
            )
        };
        if layers.is_empty() {
            return Err(capacity_conflict());
        }
        for (index, name) in layers.iter().enumerate() {
            let name = name.as_str().ok_or_else(capacity_conflict)?;
            let start = layer_stride
                .checked_mul(index as u64)
                .and_then(|n| n.checked_add(offset))
                .ok_or_else(capacity_conflict)?;
            if allocations.insert(name, (id, stride, start)).is_some() {
                return Err(capacity_conflict());
            }
        }
    }
    let mut pages = Vec::new();
    for (index, group) in groups.iter().enumerate() {
        let block = super::positive(&group["block_size_tokens"]).ok_or_else(capacity_conflict)?;
        for name in group["layer_names"]
            .as_array()
            .ok_or_else(capacity_conflict)?
        {
            let name = name.as_str().ok_or_else(capacity_conflict)?;
            let (storage, stride, start) =
                allocations.remove(name).ok_or_else(capacity_conflict)?;
            let saved = tensors.get(name).ok_or_else(capacity_conflict)?;
            if saved.is_array() != hybrid {
                return Err(capacity_conflict());
            }
            let views = saved
                .as_array()
                .map(Vec::as_slice)
                .unwrap_or(std::slice::from_ref(saved));
            if views.is_empty() {
                return Err(capacity_conflict());
            }
            let mut mapping = None;
            let mut intervals = Vec::new();
            let spec = &group["layer_specs"][name];
            let indexer = match (
                group["layer_classes"][name].as_str(),
                spec["spec_type"].as_str(),
                spec["cache_role"].as_str(),
            ) {
                (
                    Some("vllm.model_executor.layers.attention.mla_attention.MLAAttention"),
                    Some("vllm.v1.kv_cache_interface.MLAAttentionSpec"),
                    Some("SPARSE"),
                )
                | (
                    Some(
                        "vllm.model_executor.models.deepseek_v2.DeepseekV32IndexerCache"
                        | "vllm.models.glm5next.common.attention.Glm5NextIndexerCache",
                    ),
                    Some("vllm.v1.kv_cache_interface.MLAAttentionSpec"),
                    Some("INDEXER"),
                ) => Some(1),
                (
                    Some("vllm.models.glm5next.common.attention.Glm5NextTailCache"),
                    Some("vllm.v1.kv_cache_interface.CircularBufferSpec"),
                    _,
                ) => Some(2),
                _ => None,
            };
            if stock_layers && let Some(heads) = indexer {
                // The stock binder squeezes [B, H, N, C] only for a single head.
                let [view] = views else {
                    return Err(capacity_conflict());
                };
                let shape = view["shape"].as_array().ok_or_else(capacity_conflict)?;
                let states = match shape.as_slice() {
                    [_, n, _] if heads == 1 => n,
                    [_, h, n, _] if heads == 2 && h.as_u64() == Some(2) => n,
                    _ => return Err(capacity_conflict()),
                };
                let states = super::positive(states).ok_or_else(capacity_conflict)?;
                let kernel = super::positive(&view["kernel_block_size_tokens"])
                    .ok_or_else(capacity_conflict)?;
                if !kernel_states_match(&spec["tokens_per_state"], kernel, states) {
                    return Err(capacity_conflict());
                }
            }
            if stock_layers {
                if spec["spec_type"] == "vllm.v1.kv_cache_interface.MambaSpec" {
                    stock_mamba_views(&group["state"], views, start)
                        .ok_or_else(capacity_conflict)?;
                } else if group["kind"] == "attention" {
                    stock_attention_views(spec, views, cache_dtype)
                        .ok_or_else(capacity_conflict)?;
                }
            }
            let page = if hybrid {
                let page =
                    super::positive(&spec["page_size_bytes"]).ok_or_else(capacity_conflict)?;
                let end = (count - 1)
                    .checked_mul(stride)
                    .and_then(|offset| start.checked_add(offset))
                    .and_then(|offset| offset.checked_add(page))
                    .filter(|&end| end <= storages[storage] && page <= stride)
                    .ok_or_else(capacity_conflict)?;
                pages.push((storage, start, end, stride, page, index));
                page
            } else {
                0
            };
            for view in views {
                let kernel = super::positive(&view["kernel_block_size_tokens"])
                    .ok_or_else(capacity_conflict)?;
                let axis = view["block_axis"]
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(capacity_conflict)?;
                let offset = view["storage_offset_bytes"]
                    .as_u64()
                    .ok_or_else(capacity_conflict)?;
                if let Some(width) = view.get("element_size_bytes") {
                    let width = super::positive(width).ok_or_else(capacity_conflict)?;
                    if !offset.is_multiple_of(width) {
                        return Err(capacity_conflict());
                    }
                    if !hybrid && view.get("stride_bytes").is_some() {
                        let mut dimensions =
                            tensor_dimensions(view).ok_or_else(capacity_conflict)?;
                        let span = checked_tensor_span(&mut dimensions, width)
                            .ok_or_else(capacity_conflict)?;
                        if u128::from(offset)
                            .checked_add(span)
                            .is_none_or(|end| end > u128::from(storages[storage]))
                        {
                            return Err(capacity_conflict());
                        }
                    }
                }
                if view["storage_id"] != storage
                    || if hybrid {
                        offset < start
                    } else {
                        offset != start
                    }
                    || offset >= storages[storage]
                    || !block.is_multiple_of(kernel)
                {
                    return Err(capacity_conflict());
                }
                let ratio = block / kernel;
                let mut step = ratio;
                if saved.is_array() {
                    let spacing = view["kernel_block_stride"]
                        .as_u64()
                        .ok_or_else(capacity_conflict)?;
                    let group_kernel = kernels
                        .and_then(|rows| super::positive(&rows[index]))
                        .ok_or_else(capacity_conflict)?;
                    let mamba = spec["spec_type"] == "vllm.v1.kv_cache_interface.MambaSpec";
                    if axis != 0
                        || spec
                            .get("tokens_per_state")
                            .is_some_and(|value| !recorded_token_state(value))
                        || mapping
                            .replace((kernel, spacing))
                            .is_some_and(|old| old != (kernel, spacing))
                        || mamba && (group_kernel != block || kernel != block || spacing != 0)
                        || !mamba
                            && (kernel != group_kernel || spacing != 0)
                            && !kernel_states_match(&spec["tokens_per_state"], 1, 0)
                    {
                        return Err(capacity_conflict());
                    }
                    if spacing != 0 {
                        step = spacing;
                    }
                    let split_sparse_mla = spacing != 0
                        && indexer == Some(1)
                        && views.len() == 1
                        && record["runtime"]["version"]
                            .as_str()
                            .map(super::FpmRuntimeMemoryConfig::modeled_release)
                            == Some("0.33.0");
                    let interval =
                        layer_view_interval(view, ratio, storages[storage], split_sparse_mla)
                            .ok_or_else(capacity_conflict)?;
                    if interval.1 > u128::from(start) + u128::from(page) {
                        return Err(capacity_conflict());
                    }
                    intervals.push(interval);
                }
                let blocks = (count - 1)
                    .checked_mul(step)
                    .and_then(|n| n.checked_add(ratio))
                    .ok_or_else(capacity_conflict)?;
                if step < ratio
                    || view["shape"].get(axis).and_then(Value::as_u64) != Some(blocks)
                    || stride != 0
                        && view["stride_bytes"]
                            .get(axis)
                            .and_then(Value::as_u64)
                            .and_then(|s| s.checked_mul(step))
                            != Some(stride)
                {
                    return Err(capacity_conflict());
                }
            }
            intervals.sort_unstable();
            if intervals.windows(2).any(|pair| pair[0].1 > pair[1].0) {
                return Err(capacity_conflict());
            }
        }
    }
    // Pages repeat once per physical block. Only equal block IDs in different
    // groups may overlap (vLLM v0.33.0 KVCacheTensor, kv_cache_interface.py:1475).
    pages.sort_unstable();
    for (i, &(storage, start, end, stride, page, group)) in pages.iter().enumerate() {
        for &(peer, next, _, step, width, other_group) in &pages[i + 1..] {
            if peer != storage || next >= end {
                break;
            }
            let blocks_apart = (next - start) / stride;
            let offset = (next - start) % stride;
            // The later page can intersect the earlier layer's page on either
            // side of its start. Ignore a successor beyond the final block.
            if step != stride
                || offset < page && (blocks_apart != 0 || group == other_group)
                || blocks_apart < count - 1 && width > stride - offset
            {
                return Err(capacity_conflict());
            }
        }
    }
    if !allocations.is_empty()
        || storages.len() != used_storage.len()
        || tensors.len()
            != groups
                .iter()
                .filter_map(|g| g["layer_names"].as_array())
                .map(Vec::len)
                .sum::<usize>()
    {
        return Err(capacity_conflict());
    }
    Ok(())
}

// Each stock class inherits a hook that calls the same raw observer. A custom class may
// stage or import that observer without using it to write its cache plan.
fn stock_raw_writer(record: &Value) -> bool {
    let (key, class) = match record["kind"].as_str() {
        Some("worker") => ("worker_class", "instrumentation.vllm_033.ObservedWorker"),
        Some("scheduler") => (
            "scheduler_class",
            "instrumentation.vllm_033.ObservedInstrumentedScheduler",
        ),
        _ => return false,
    };
    let binding = &record["instrumentation_binding"];
    record["runtime"]["version"] == "0.33.0"
        && binding["status"] == "verified"
        && binding["classes"][key] == class
        && HYBRID_RAW_WRITER_IMPORTS
            .iter()
            .all(|&(module, sha)| binding["imports"][module]["sha256"] == sha)
        && matches!(
            binding["imports"]["instrumentation.observer"]["sha256"].as_str(),
            Some(
                "8599bfd59f1b4fc93c98a354075b4fe7026c014003242fbe209c1d93c7225839"
                    | "1f4528a39d1797a18d46da3cf1be655ce4a98a9fa0afd92a23a27f9a114db116"
                    // The K3.1 observer at 5d7bff794 keeps the v0.33 raw cache fields.
                    | "2c2c0605c441d5b8d0a44666aebc8ec00bd1063bf0e47c7e1dff58782c2e0a0f"
            )
        )
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

// The observer writes an integer or str(Fraction), including an integral fraction as text.
fn recorded_token_state(value: &Value) -> bool {
    if value.is_i64() || value.is_u64() {
        return true;
    }
    let Some(text) = value.as_str() else {
        return false;
    };
    let (numerator, denominator) = text
        .split_once('/')
        .map_or((text, None), |(n, d)| (n, Some(d)));
    let magnitude = numerator.strip_prefix('-').unwrap_or(numerator);
    let positive_decimal = |digits: &str| {
        !digits.is_empty() && !digits.starts_with('0') && digits.bytes().all(|c| c.is_ascii_digit())
    };
    if !positive_decimal(magnitude) {
        return text == "0";
    }
    let Some(denominator) = denominator else {
        return true;
    };
    if denominator == "1" || !positive_decimal(denominator) {
        return false;
    }
    let n = BigUint::parse_bytes(magnitude.as_bytes(), 10).expect("checked decimal numerator");
    let d = BigUint::parse_bytes(denominator.as_bytes(), 10).expect("checked decimal denominator");
    n.gcd(&d) == BigUint::from(1u8)
}

// vLLM 0.33 KVCacheSpec::get_num_kernel_states gives floor(kernel / tokens_per_state)
// for a positive ratio and one state for any nonpositive ratio.
fn kernel_states_match(tokens: &Value, kernel: u64, states: u64) -> bool {
    if let Some(n) = tokens.as_u64() {
        return kernel.checked_div(n).unwrap_or(1) == states;
    }
    let Some(text) = tokens.as_str() else {
        return tokens.is_i64() && states == 1;
    };
    if text == "0" || text.starts_with('-') {
        return states == 1;
    }
    let Some((num, den)) = text.split_once('/') else {
        // A canonical positive integer too large for u64 exceeds every recorded kernel.
        return text
            .parse::<u64>()
            .ok()
            .and_then(|n| kernel.checked_div(n))
            .unwrap_or(0)
            == states;
    };
    let (Some(num), Some(den)) = (
        BigUint::parse_bytes(num.as_bytes(), 10),
        BigUint::parse_bytes(den.as_bytes(), 10),
    ) else {
        return false;
    };
    let scaled = den * kernel;
    let lower = &num * states;
    lower <= scaled && scaled < lower + num
}

/// NIXL includes layers with at most one token per state when selecting its common kernel.
pub(super) fn participates_in_transfer_kernel(spec: &Value) -> bool {
    let tokens = &spec["tokens_per_state"];
    recorded_token_state(tokens) && !kernel_states_match(tokens, 1, 0)
}

fn valid_stock_layer_spec(spec: &Value, group: &Value, first: &Value, worker: bool) -> bool {
    // The hybrid importer accepts a recorded fractional token state as a string.
    if !recorded_token_state(&spec["tokens_per_state"])
        || super::positive(&spec["page_size_bytes"]).is_none()
    {
        return false;
    }
    let (kind, window) = match spec["spec_type"]
        .as_str()
        .and_then(|name| name.strip_prefix("vllm.v1.kv_cache_interface."))
    {
        Some("MLAAttentionSpec")
            if matches!(spec["cache_role"].as_str(), Some("SPARSE" | "INDEXER")) =>
        {
            ("attention", false)
        }
        Some("FullAttentionSpec" | "SinkFullAttentionSpec" | "HiddenStateCacheSpec") => {
            ("attention", false)
        }
        Some("SlidingWindowSpec" | "SlidingWindowMLASpec") => ("attention", true),
        Some("CircularBufferSpec" | "MambaSpec") => ("state", false),
        _ => return false,
    };
    if !worker && group["spec_type"] != super::UNIFORM_SPEC {
        return true;
    }
    // Every worker member shares the group's kind, window and state. Mamba pages also agree.
    let mamba = "vllm.v1.kv_cache_interface.MambaSpec";
    (group["kind"] == kind
        || kind == "attention" && group["kind"] == "convolution" && group["sliding_window"] == 4)
        && (if window {
            super::positive(&group["sliding_window"]).is_some()
        } else {
            group["sliding_window"].is_null()
        })
        && (spec["spec_type"] == mamba) == (first["spec_type"] == mamba)
        && (spec["spec_type"] != mamba || spec["page_size_bytes"] == first["page_size_bytes"])
}

fn stock_group_spec_matches(raw: &Value, group: &Value, worker: bool) -> bool {
    let (Some(names), Some(specs)) = (
        group["layer_names"].as_array(),
        group["layer_specs"].as_object(),
    ) else {
        return false;
    };
    let Some(first) = specs.values().next() else {
        return false;
    };
    let mut seen = BTreeSet::new();
    if names.len() != specs.len()
        || !names.iter().all(|name| {
            name.as_str()
                .is_some_and(|n| seen.insert(n) && specs.contains_key(n))
        })
        || !specs
            .values()
            .all(|spec| valid_stock_layer_spec(spec, group, first, worker))
    {
        return false;
    }
    if worker {
        let Some(classes) = group["layer_classes"].as_object() else {
            return false;
        };
        let convolution = "vllm.models.inkling.nvidia.sconv_swa_attn.InklingConvState";
        if classes.len() != specs.len()
            || !specs.keys().all(|name| {
                classes
                    .get(name)
                    .and_then(Value::as_str)
                    .is_some_and(|class| {
                        !class.is_empty()
                            && (class == convolution) == (group["kind"] == "convolution")
                    })
            })
        {
            return false;
        }
    }
    // The UniformType page is the sum of its independently typed members' pages.
    // For a concrete group, cache_groups records the same spec for every named layer.
    if group["spec_type"] == super::UNIFORM_SPEC {
        return specs
            .values()
            .try_fold(0_u64, |sum, spec| {
                sum.checked_add(spec["page_size_bytes"].as_u64()?)
            })
            .is_some_and(|sum| group["spec_page_size_bytes"] == sum);
    }
    if !specs.values().all(|spec| spec == first)
        || first["spec_type"] != raw["spec_type"]
        || first["page_size_bytes"] != raw["page_size_bytes"]
        || first["dtype"] != group["dtype"]
        || raw.get("tokens_per_state").is_none()
        || raw["tokens_per_state"] != first["tokens_per_state"]
        || raw["cache_role"] != first["cache_role"]
    {
        return false;
    }
    if group["spec_type"] == "vllm.v1.kv_cache_interface.MambaSpec" {
        let state = &group["state"];
        let Some(padded) = raw.get("page_size_padded") else {
            return false;
        };
        let page = if padded.is_null() {
            &state["real_page_size_bytes"]
        } else {
            padded
        };
        return page == &group["spec_page_size_bytes"]
            && [
                "mamba_cache_mode",
                "num_speculative_blocks",
                "num_prefill_checkpoint_blocks",
                "prefill_checkpoint_alignment",
                "shapes",
                "dtypes",
            ]
            .iter()
            .all(|&k| raw.get(k).is_some_and(|v| Some(v) == state.get(k)));
    }
    // Only SlidingWindowSpec and its MLA subclass define extra_retained_tokens.
    let window = matches!(
        group["spec_type"].as_str(),
        Some(
            "vllm.v1.kv_cache_interface.SlidingWindowSpec"
                | "vllm.v1.kv_cache_interface.SlidingWindowMLASpec"
        )
    );
    ["dtype", "sliding_window", "attention_chunk_size"]
        .iter()
        .all(|&k| raw[k] == group[k])
        && (!(window || raw.get("extra_retained_tokens").is_some())
            || raw["extra_retained_tokens"].as_u64() == Some(0)
                && raw["extra_retained_tokens"] == group["extra_retained_tokens"])
}

fn stock_cache_normalizer(record: &Value) -> bool {
    matches!(
        record["instrumentation_binding"]["imports"]["fpm_memory_observer"]["sha256"].as_str(),
        Some(
            "da24fb239330f93926e6066da0b8405c8c1e530071171bdf2e3278799b457dfa"
                | "91c0fcc7aa1a9682e4efc6593d999a3006f547a88d7c0c155f64f3f6c893dfac"
                | "1f7acf72410b8b95a2f590f398c43f05458b1e602ed8dd127b4c0882e75bdb88"
                | "5ebe41da804861bb90ff4a27169c2b2e45f23098e26c188270ef0f5e99aba17b"
                // The same revision preserves cache_groups, worker_memory and scheduler_memory.
                | "e913d8402728d9202c3547f32234378a0d0c37154079305a1925e0a422d0c1dd"
                // The 0.35.0 collection adapter keeps the 0.33.0 probe's native spec mapping.
                | "abd6d5c8eef17d01822b704ba2b22fd93f993a7195017c16827bc8d0581de171"
        )
    )
}

fn check_raw_groups(record: &Value, groups: &[Value], stock: bool) -> Result<(), AicError> {
    let cache = &record["cache"];
    let raw = &record["raw_cache_config"];
    pool_field("num_blocks", &[cache, raw])?;
    if stock
        && (!raw["num_blocks"].is_u64()
            || raw["num_blocks"] != cache["num_blocks"]
            || raw.get("groups").is_none())
    {
        return Err(capacity_conflict());
    }
    // These stock cache_groups helpers read the spec that _raw_cache observes. A custom
    // helper may normalize a different spec even when it imports the same raw writer.
    let stock_specs = stock && stock_cache_normalizer(record);
    if let Some(saved) = raw.get("groups") {
        let saved = saved
            .as_array()
            .filter(|rows| rows.len() == groups.len())
            .ok_or_else(capacity_conflict)?;
        for (original, group) in saved.iter().zip(groups) {
            if stock
                && (original["layer_names"].as_array().is_none_or(|names| {
                    names.is_empty() || names.iter().any(|n| n.as_str().is_none_or(str::is_empty))
                }) || original["spec_type"].as_str().is_none_or(str::is_empty))
                || stock_specs
                    && (super::positive(&original["block_size"]).is_none()
                        || super::positive(&original["page_size_bytes"]).is_none()
                        || !stock_group_spec_matches(original, group, record["kind"] == "worker"))
            {
                return Err(capacity_conflict());
            }
            // The audited recorder binds one GPU pool of transferable, non-draft, default-role groups.
            if [
                ("host_resident", false),
                ("enable_kv_transfer", true),
                ("is_eagle_group", false),
            ]
            .iter()
            .any(|&(key, expected)| {
                original
                    .get(key)
                    .is_some_and(|v| v.as_bool() != Some(expected))
            }) || original
                .get("role")
                .is_some_and(|v| !matches!(v.as_str(), Some("DEFAULT" | "default")))
            {
                return Err(capacity_conflict());
            }
            if [
                ("block_size", "block_size_tokens"),
                ("page_size_bytes", "spec_page_size_bytes"),
                ("layer_names", "layer_names"),
                ("spec_type", "spec_type"),
            ]
            .iter()
            .any(|&(key, field)| {
                original
                    .get(key)
                    .is_some_and(|v| !v.is_null() && v != &group[field])
            }) {
                return Err(capacity_conflict());
            }
        }
    }
    Ok(())
}

fn same_fields_except(left: &Value, right: &Value, fields: &[&str]) -> bool {
    let Some((left, right)) = left.as_object().zip(right.as_object()) else {
        return false;
    };
    left.iter()
        .all(|(key, value)| fields.contains(&key.as_str()) || right.get(key) == Some(value))
        && right
            .keys()
            .all(|key| fields.contains(&key.as_str()) || left.contains_key(key))
}

fn same_stock_groups(left: &[Value], right: &[Value], across_phases: bool) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            // Across phases, the prefix-caching mode may change the state block and startup reservation.
            if across_phases && left["kind"] == "state" {
                same_fields_except(left, right, &["pool_id", "block_size_tokens", "state"])
                    && same_fields_except(
                        &left["state"],
                        &right["state"],
                        &["mamba_cache_mode", "startup_blocks_per_request"],
                    )
            } else {
                same_fields_except(left, right, &["pool_id"])
            }
        })
}

// An envelope binds a single capture. A bare array can contain multiple attempts.
pub(super) fn capture(record: &Value, single_capture: bool) -> Option<(&str, &str, &str)> {
    if single_capture {
        return None;
    }
    Some((
        record["configuration"].as_str()?,
        record["attempt_id"].as_str()?,
        record["bundle_sha256"].as_str()?,
    ))
}

fn check_stock_cache_plans<'a>(
    records: impl Iterator<Item = &'a Value> + Clone,
    single_capture: bool,
) -> Result<(), AicError> {
    let pool = |r: &'a Value| {
        r["phase"]
            .as_str()
            .zip(r["dp_rank"].as_u64())
            .map(|key| (capture(r, single_capture), key))
    };
    let mut schedulers = BTreeMap::new();
    for record in records
        .clone()
        .filter(|r| r["kind"] == "scheduler" && stock_raw_writer(r))
    {
        let raw = record["raw_cache_config"]["tensor_allocations"]
            .as_array()
            .filter(|rows| rows.iter().all(Value::is_object))
            .ok_or_else(capacity_conflict)?;
        if stock_cache_normalizer(record)
            && let Some(key) = pool(record)
            && schedulers.insert(key, raw).is_some_and(|old| old != raw)
        {
            return Err(capacity_conflict());
        }
    }
    let mut phase_groups = BTreeMap::new();
    for record in records
        .filter(|r| r["kind"] == "worker" && stock_raw_writer(r) && stock_cache_normalizer(r))
    {
        let raw = record["raw_cache_config"]["tensor_allocations"]
            .as_array()
            .ok_or_else(capacity_conflict)?;
        let bound = record["cache"]["tensor_allocations"]
            .as_array()
            .ok_or_else(capacity_conflict)?;
        // Both stock writers enumerate the same KVCacheTensors. Only the bound row adds
        // the worker's storage ID. The scheduler retains that pool's original plan.
        if pool(record)
            .and_then(|key| schedulers.get(&key))
            .is_some_and(|&scheduled| scheduled != raw)
            || raw.len() != bound.len()
            || !raw.iter().zip(bound).all(|(raw, bound)| {
                raw.get("storage_id").is_none() && same_fields_except(raw, bound, &["storage_id"])
            })
        {
            return Err(capacity_conflict());
        }
        // Every worker in a phase reports the same group geometry, even across DP pools.
        // For a uniform group only its workers retain the distinct specs of all named layers.
        let groups = record["cache"]["groups"]
            .as_array()
            .ok_or_else(capacity_conflict)?;
        let (phase, other) = match record["phase"].as_str() {
            Some("prefill") => ("prefill", "decode"),
            Some("decode") => ("decode", "prefill"),
            _ => continue,
        };
        let capture = capture(record, single_capture);
        let matches = match phase_groups.insert((capture, phase), groups) {
            Some(previous) => same_stock_groups(previous, groups, false),
            None => {
                !single_capture && capture.is_none()
                    || phase_groups
                        .get(&(capture, other))
                        .is_none_or(|previous| same_stock_groups(previous, groups, true))
            }
        };
        if !matches {
            return Err(capacity_conflict());
        }
    }
    Ok(())
}

fn shared_owners(names: &[Value]) -> Option<BTreeSet<&str>> {
    names.iter().map(Value::as_str).collect()
}

fn check_raw_geometry(record: &Value, groups: &[Value]) -> Result<(), AicError> {
    let cache = &record["cache"];
    let raw = &record["raw_cache_config"];
    let complete_plan = stock_raw_writer(record);
    check_raw_groups(record, groups, complete_plan)?;
    if complete_plan && raw.get("tensor_allocations").is_none() {
        return Err(capacity_conflict());
    }
    if let Some(raw_allocations) = raw.get("tensor_allocations") {
        let rows = raw_allocations.as_array().ok_or_else(capacity_conflict)?;
        if rows.iter().any(|row| {
            row.get("host_resident")
                .is_some_and(|v| v.as_bool() != Some(false))
        }) {
            return Err(capacity_conflict());
        }
        let bound = cache["tensor_allocations"]
            .as_array()
            .ok_or_else(capacity_conflict)?;
        let layered = complete_plan
            || groups.iter().any(|g| g.get("layer_specs").is_some())
            || bound.iter().chain(rows).any(|a| a.get("layers").is_some());
        let (owner, other) = if layered {
            ("layers", "shared_by")
        } else {
            ("shared_by", "layers")
        };
        let fields = ["offset", "layer_stride", "block_stride", "size"];
        let compatible = |raw: &Value, bound: &Value| {
            raw.is_object()
                && raw.get(other).is_none()
                && match raw.get(owner) {
                    Some(names) => match (names.as_array(), bound[owner].as_array()) {
                        (Some(raw), Some(saved)) if !raw.is_empty() && raw.len() == saved.len() => {
                            if layered {
                                raw == saved
                            } else {
                                // shared_by names alias the same page and have no physical layer position.
                                shared_owners(raw).is_some_and(|aliases| {
                                    aliases.len() == raw.len()
                                        && shared_owners(saved).as_ref() == Some(&aliases)
                                })
                            }
                        }
                        _ => false,
                    },
                    None => !complete_plan && fields.iter().any(|key| raw.get(key).is_some()),
                }
                && fields.iter().all(|&key| match raw.get(key) {
                    Some(value) => value.is_u64() && value == &bound[key],
                    None => !complete_plan,
                })
        };
        // Custom writers may reorder allocations or omit names and project scalar geometry.
        // Original shared-slot observers could emit an empty raw plan.
        if (layered || !rows.is_empty())
            && (rows.len() != bound.len()
                || (!rows
                    .iter()
                    .zip(bound)
                    .all(|(raw, bound)| compatible(raw, bound))
                    && !can_pair(rows, bound, compatible)))
        {
            return Err(capacity_conflict());
        }
    }
    let hardware = pool_field("total_memory_bytes", &[&record["hardware"]])?;
    if hardware.is_some_and(|total| {
        ["allocated_cache_bytes", "available_cache_bytes"]
            .iter()
            .any(|key| cache[key].as_u64().is_some_and(|bytes| bytes > total))
    }) {
        return Err(capacity_conflict());
    }
    Ok(())
}

pub(super) const INDEXED_SCHEMA: &str = "aisimulate-runtime-observation/v1";

// Both v0.32.0 GPU runners use the common kernel selector and view constructor.
const V032_GPU_ALLOCATOR_SOURCES: [(&str, &str); 2] = [
    (
        "vllm/v1/worker/utils.py",
        "85b23497017e5db07ea8f3fa56807c44dd7dd269f1977031bd86acdadfb0b5ec",
    ),
    (
        "vllm/v1/kv_cache_interface.py",
        "39ea5be3054f97238f81ba070ea661f1b5975a6268ced5f413d4a057ea449d4a",
    ),
];

fn check_v032_gpu_allocator(record: &Value, runner: &Value) -> Option<bool> {
    let sources = &record["runtime"]["source_files"];
    if V032_GPU_ALLOCATOR_SOURCES
        .iter()
        .any(|&(path, digest)| sources[path] != digest)
    {
        return Some(false);
    }
    if runner["class"] == "vllm.v1.worker.gpu_model_runner.GPUModelRunner" {
        return Some(
            sources["vllm/v1/worker/gpu_model_runner.py"]
                == "4cf95efe4ea8caa3110dcd231ff95ceb97e8136f5056e6bdd388300a484c4a81",
        );
    }
    if record["runtime"]["version"] != "0.32.0"
        || runner["class"] != "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
        || sources["vllm/v1/worker/gpu/model_runner.py"]
            != "5240fe8d62d403e466a4aa07a28fb7af5c0f1e9b9c3bb08c4003185bde461f87"
        || sources["vllm/v1/worker/gpu/attn_utils.py"]
            != "4ff080ab9c815037b53daceae4bd4654b5e9077b02e534bfb86b40f2a0edbe82"
    {
        return Some(false);
    }
    // gpu/attn_utils.py:init_kv_cache selects HiSparse for any non-null config.
    // Its stock binding uses the common GPU allocator and requires an additional host tensor.
    let stock_hisparse = sources["vllm/v1/hisparse/binding.py"]
        == "56cbcbaa9e4b7c92b00efd93c8e828aaaf8b0ac2936fad52fa653c277507bada";
    match record.pointer("/resolved_config/attention_config/hisparse_config") {
        Some(Value::Null) => Some(true),
        Some(_) if stock_hisparse => None,
        _ => Some(stock_hisparse),
    }
}

const HYBRID_RAW_WRITER_IMPORTS: [(&str, &str); 2] = [
    (
        "instrumentation.vllm_033",
        "059f68d424a47f87b22d91bfbbd7d20119acb49f5040d9ef047781a785074fc9",
    ),
    (
        "instrumentation.hooks",
        "2323ea740d3c3c214bef01d52ed63908d16230f7d6d0876c9d59944d0e9f5d27",
    ),
];

pub(super) fn has_measured_worker_pool(record: &Value) -> bool {
    let cache = &record["cache"];
    cache["semantics"]["allocation"] == "shared_block_pool"
        || [
            "num_blocks",
            "storages",
            "tensor_allocations",
            "layer_tensors",
        ]
        .iter()
        .all(|field| cache.get(*field).is_some())
}

pub(super) fn check_measured_workers<'a>(
    records: impl Iterator<Item = &'a Value> + Clone,
) -> Result<(), AicError> {
    check_stock_cache_plans(records.clone(), false)?;
    for record in records {
        if has_measured_worker_pool(record) {
            check_indexed_worker(record)?;
        } else if stock_raw_writer(record) {
            let groups = record["cache"]["groups"]
                .as_array()
                .ok_or_else(capacity_conflict)?;
            check_raw_groups(record, groups, true)?;
        }
    }
    Ok(())
}

fn check_indexed_worker(record: &Value) -> Result<(), AicError> {
    if record["kind"] != "worker"
        || record
            .get("schema_version")
            .is_some_and(|schema| schema != INDEXED_SCHEMA)
    {
        return Err(invalid());
    }
    let worker = &record["cache"];
    let groups = worker["groups"].as_array().ok_or_else(capacity_conflict)?;
    // The 0.32 writer always emits a layer-strided GPU plan, even for a single layer.
    if record["runtime"]["version"]
        .as_str()
        .is_some_and(|v| v.starts_with("0.32."))
        && worker["tensor_allocations"]
            .as_array()
            .is_none_or(|rows| rows.iter().any(|row| !row["layers"].is_array()))
    {
        return Err(capacity_conflict());
    }
    check_raw_geometry(record, groups)?;
    let config = &record["resolved_config"];
    let dtype = match config["cache_config"]["cache_dtype"].as_str() {
        Some("auto") => config["model_config"]["dtype"].as_str(),
        dtype => dtype,
    };
    check_tensor_blocks(record, groups, dtype)
}

// When a historical writer omits one rank, measured ranks still bound the minimum.
fn rank_limits(entry: &Value, mut page: Option<u64>) -> Result<(Option<u64>, bool), AicError> {
    fn pool(r: &Value) -> (Option<&str>, Option<u64>) {
        (r["phase"].as_str(), r["dp_rank"].as_u64())
    }
    let mut workers = BTreeMap::new();
    let mut schedulers = BTreeMap::new();
    let records = entry["artifacts"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|f| &f["evidence"]);
    check_stock_cache_plans(records.clone(), true)?;
    for record in records {
        let cache = &record["cache"];
        let measured = has_measured_worker_pool(record);
        // Old summaries can carry only rank settings. A raw cache plan within the
        // indexed envelope identifies the actual observation even if its row omits the schema.
        let indexed = record["schema_version"] == INDEXED_SCHEMA
            || measured
            || (entry["observation_schema"] == INDEXED_SCHEMA
                && record["raw_cache_config"].get("num_blocks").is_some());
        if measured || indexed && record["kind"] == "worker" {
            check_indexed_worker(record)?;
        }
        if indexed || record["schema_name"] == "aisimulate_fpm_runtime_memory" {
            let required: &[&str] = match record["kind"].as_str() {
                Some("worker") => &[
                    "num_blocks",
                    "available_cache_bytes",
                    "allocated_cache_bytes",
                    "storages",
                ],
                Some("scheduler") => &[
                    "num_blocks",
                    "initial_free_blocks",
                    "reserved_blocks",
                    "pool_count",
                    "watermark_blocks",
                    "null_block_id",
                ],
                _ => continue,
            };
            if required.iter().any(|key| cache[key].is_null())
                || indexed
                    && record["kind"] == "scheduler"
                    && cache["permanent_reserved_block_ids"].is_null()
            {
                return Err(capacity_conflict());
            }
        }
        match record["kind"].as_str() {
            Some("worker") => {
                workers.insert(
                    (pool(record), record["tp_rank"].as_u64()),
                    (record, indexed),
                );
            }
            Some("scheduler") => {
                if stock_raw_writer(record) {
                    let groups = cache["groups"].as_array().ok_or_else(capacity_conflict)?;
                    check_raw_groups(record, groups, true)?;
                } else {
                    pool_field("num_blocks", &[cache, &record["raw_cache_config"]])?;
                }
                schedulers.insert(pool(record), cache);
            }
            _ => {}
        }
    }
    for ((key, _), &(record, indexed)) in &workers {
        let worker = &record["cache"];
        if indexed || record["schema_name"] == "aisimulate_fpm_runtime_memory" {
            let groups = worker["groups"].as_array().ok_or_else(capacity_conflict)?;
            if let Some(scheduler) = schedulers.get(key) {
                check_scheduler_groups(groups, scheduler)?;
                if indexed {
                    indexed_pool(worker, scheduler)?;
                }
            }
        }
    }
    let rows = entry["rank_capacities"].as_array();
    if identified_source(entry) {
        // These collectors normalize every group against the same shared pool page and
        // require the normalized groups to agree across workers and collected phases.
        for row in rows.into_iter().flatten() {
            super::merge_observed(
                &mut page,
                pool_field("page_size_bytes", &[row])?,
                "page_size_bytes",
            )?;
        }
    }
    // The formal memory collector identifies a single cell without writing a phase.
    let shared_pool = |(phase, dp): (Option<&str>, Option<u64>)| {
        dp.is_some()
            && (matches!(phase, Some("prefill" | "decode"))
                || phase.is_none() && entry["source"] == "vllm_initialized_cache")
    };
    let mut pools: BTreeMap<_, (Option<u64>, Option<u64>)> = BTreeMap::new();
    // Complete rank summaries already carry both scheduler counts.
    for row in rows.into_iter().flatten() {
        let key = pool(row);
        if shared_pool(key) {
            let shared = pools.entry(key).or_default();
            super::merge_observed(
                &mut shared.0,
                pool_field("num_blocks", &[row])?,
                "kv_cache_bytes",
            )?;
            super::merge_observed(
                &mut shared.1,
                pool_field("initial_free_blocks", &[row])?,
                "kv_cache_bytes",
            )?;
        }
    }
    let ranks = rows.into_iter().flatten().chain(
        workers
            .values()
            .map(|&(record, _)| record)
            .filter(|_| rows.is_none()),
    );
    // A sparse rank can establish a count from its byte measurements. Recheck
    // earlier ranks against it. Each phase/DP pool can gain only two counts.
    loop {
        let mut changed = false;
        let mut minimum = None;
        let mut complete = true;
        for row in ranks.clone() {
            let key = pool(row);
            let scheduler = schedulers.get(&key).copied().unwrap_or(&Value::Null);
            let mut unassigned = (None, None);
            let shared = if shared_pool(key) {
                pools.entry(key).or_default()
            } else {
                &mut unassigned
            };
            let before = *shared;
            let record = workers
                .get(&(key, row["tp_rank"].as_u64()))
                .map(|&(record, _)| record)
                .unwrap_or(&Value::Null);
            let worker = &record["cache"];
            let capacity = measured_rank_capacity(row, worker, scheduler, page, shared)?;
            changed |= shared_pool(key) && *shared != before;
            if let Some(limit) = capacity.limit {
                minimum = Some(minimum.map_or(limit, |n: u64| n.min(limit)));
            }
            complete &= capacity.exact;
        }
        if !changed {
            return Ok((minimum, complete));
        }
    }
}

#[cfg(test)]
fn rank_capacity(entry: &Value) -> Result<Option<u64>, AicError> {
    let (minimum, complete) = rank_limits(entry, None)?;
    Ok(minimum.filter(|_| complete))
}

pub(super) fn retain_bound(expected: &mut Value, limit: Option<u64>) {
    if let Some(limit) = limit {
        expected["kv_cache_bytes_limit"] = Value::from(
            expected["kv_cache_bytes_limit"]
                .as_u64()
                .map_or(limit, |n| n.min(limit)),
        );
    }
}

pub(super) fn bound_phases(
    entry: &Value,
) -> Result<Option<&serde_json::Map<String, Value>>, AicError> {
    if entry["source"] != "bound_collection_phases" {
        return Ok(entry["phases"].as_object());
    }
    let phases = entry["phases"]
        .as_object()
        .filter(|p| !p.is_empty())
        .ok_or_else(invalid)?;
    for (name, snapshot) in phases {
        let mut launches = std::iter::once(&snapshot["launch"])
            .chain(
                snapshot["artifacts"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|r| &r["evidence"]["launch"]),
            )
            .filter_map(Value::as_object)
            .peekable();
        if !matches!(name.as_str(), "prefill" | "decode")
            || snapshot["source"] != "runtime_observations"
            || !identified_source(snapshot)
            || phases.len() == 1 && launches.peek().is_none()
            || launches.any(|launch| match launch.get("worker_type") {
                None | Some(Value::Null) => phases.len() != 2,
                Some(role) if role == "aggregated" => phases.len() != 2,
                Some(role) => phases.len() != 1 || role != name.as_str(),
            })
        {
            return Err(invalid());
        }
        let mut identified = false;
        for marker in snapshot["rank_capacities"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|r| &r["phase"])
            .chain(
                snapshot["artifacts"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|r| &r["evidence"]["phase"]),
            )
        {
            if !marker.is_null() {
                if marker != name.as_str() {
                    return Err(invalid());
                }
                identified = true;
            }
        }
        if let Some(settings) = snapshot["prefix_caching"].as_object()
            && settings.keys().any(|phase| phase != name)
        {
            return Err(invalid());
        }
        if !identified || rank_limits(snapshot, None)?.0.is_none() {
            return Err(invalid());
        }
    }
    Ok(Some(phases))
}

fn check_scheduler_hash(record: &Value) -> Result<(), AicError> {
    let invalid = || super::conflict("hash_block_size_tokens");
    let cache = &record["cache"];
    let settings = &record["resolved_config"]["cache_config"];
    let groups = cache["groups"]
        .as_array()
        .filter(|g| !g.is_empty())
        .ok_or_else(invalid)?;
    let hash = super::positive(&cache["hash_block_size"]).ok_or_else(invalid)?;
    let scheduler_block = super::positive(&cache["block_size"]).ok_or_else(invalid)?;
    let unit = settings.get("prefix_match_unit").filter(|v| !v.is_null());
    if cache["prefix_caching"]["block_size"] != scheduler_block {
        return Err(invalid());
    }
    let mamba = |g: &Value| g["spec_type"] == "vllm.v1.kv_cache_interface.MambaSpec";
    let caching = settings["enable_prefix_caching"] == true;
    let split = groups.len() > 1
        && caching
        && !groups
            .iter()
            .any(|g| mamba(g) && g["state"]["mamba_cache_mode"] != "align");
    let alignment = if split
        && groups
            .iter()
            .any(|g| mamba(g) && g["block_size_tokens"].as_u64().is_some_and(|b| b > hash))
    {
        hash
    } else {
        scheduler_block
    };
    let mut lcm = 1;
    let mut all = 0;
    let mut participating = 0;
    let mut mandatory = false;
    for group in groups {
        let block = super::positive(&group["block_size_tokens"]).ok_or_else(invalid)?;
        lcm = (lcm / gcd(lcm, block))
            .checked_mul(block)
            .ok_or_else(invalid)?;
        all = gcd(all, block);
        if !split || group["spec_type"] == "vllm.v1.kv_cache_interface.CircularBufferSpec" {
            continue;
        }
        // A sliding MLA group may opt out. Include every eligible optional group
        // to test whether their GCD can reach the recorded hash size.
        let optional = group["spec_type"] == "vllm.v1.kv_cache_interface.SlidingWindowMLASpec";
        let fits = block.is_multiple_of(hash)
            && group["layer_specs"]
                .as_object()
                .into_iter()
                .flat_map(|layers| layers.values())
                .filter_map(|s| s["tokens_per_state"].as_u64().filter(|&n| n > 1))
                .all(|n| alignment.is_multiple_of(n));
        if !optional && !fits {
            return Err(invalid());
        }
        mandatory |= !optional;
        if fits {
            participating = gcd(participating, block);
        }
    }
    let valid_hash = if !split {
        hash == lcm && (groups.len() != 1 || !caching || unit.is_none_or(|v| *v == hash))
    } else if let Some(unit) = unit {
        *unit == hash && (participating > 0 || all.is_multiple_of(hash))
    } else {
        participating == hash || !mandatory && all == hash
    };
    if scheduler_block != lcm || !valid_hash {
        return Err(invalid());
    }
    Ok(())
}

// Importers retain the first collected phase's cache policy. Workers and schedulers
// from the other phase can legitimately use a different Mamba mode and hash size.
fn record_prefix_settings(expected: &mut Value, entry: &Value) -> Result<(), AicError> {
    let mut phases = entry["prefix_caching"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let records = entry["artifacts"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|f| &f["evidence"]);
    // The indexed importer reads the per-process prefix record only for hybrid captures.
    // Older adapters can carry an identically named extension with different semantics.
    let hybrid: BTreeSet<_> = records
        .clone()
        .filter(|r| {
            entry["source"] == "runtime_observations"
                && r["kind"] == "worker"
                && r["cache"]["groups"]
                    .as_array()
                    .is_some_and(|gs| gs.iter().any(|g| g.get("layer_specs").is_some()))
        })
        .filter_map(|r| r["phase"].as_str())
        .collect();
    for record in records {
        let Some(phase) = record["phase"].as_str().filter(|p| hybrid.contains(p)) else {
            continue;
        };
        let cache = &record["cache"];
        let prefix = &cache["prefix_caching"];
        if !prefix["enable_prefix_caching"].is_boolean() {
            return Err(super::conflict("prefix_caching"));
        }
        let settings = phases.entry(phase).or_insert_with(|| serde_json::json!({}));
        if !settings.is_object() {
            *settings = serde_json::json!({});
        }
        for key in ["enable_prefix_caching", "mamba_cache_mode"] {
            record_memory_field(settings, prefix, key)?;
            record_memory_field(settings, &record["resolved_config"]["cache_config"], key)?;
        }
        for group in cache["groups"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|g| g["kind"] == "state")
        {
            if record["kind"] == "worker"
                && Worker::contains_spec(group, "vllm.v1.kv_cache_interface.MambaSpec")
            {
                let block = &record["resolved_config"]["cache_config"]["mamba_block_size"];
                if group["state"]["mamba_cache_mode"].is_null()
                    || block.is_null()
                    || &group["block_size_tokens"] != block
                {
                    return Err(super::conflict("block_size_tokens"));
                }
            }
            record_memory_field(settings, &group["state"], "mamba_cache_mode")?;
        }
        if record["kind"] == "scheduler" {
            check_scheduler_hash(record)?;
            record_memory_field(settings, cache, "mamba_cache_mode")?;
            for source in [prefix, cache] {
                record_field(
                    settings,
                    "hash_block_size_tokens",
                    &source["hash_block_size"],
                )?;
            }
        }
    }
    for settings in phases.values() {
        if settings
            .get("enable_prefix_caching")
            .is_some_and(|v| !v.is_boolean())
        {
            return Err(super::conflict("prefix_caching"));
        }
        if let Some(mode) = settings.get("mamba_cache_mode").filter(|v| !v.is_null())
            && (!matches!(mode.as_str(), Some("none" | "align"))
                || mode == "align" && settings["enable_prefix_caching"] == false)
        {
            return Err(super::conflict("mamba_cache_mode"));
        }
    }
    if let Some(settings) = phases.get("prefill").or_else(|| phases.get("decode")) {
        record_memory_settings(expected, settings)?;
    }
    Ok(())
}

pub(super) fn same_memory_setting(key: &str, lhs: &Value, rhs: &Value) -> bool {
    lhs == rhs
        || key == "gpu_memory_utilization"
            && lhs.as_f64().zip(rhs.as_f64()).is_some_and(|(a, b)| a == b)
}

fn record_memory_field(expected: &mut Value, memory: &Value, key: &str) -> Result<(), AicError> {
    record_field(expected, key, &memory[key])
}

fn record_field(expected: &mut Value, key: &str, value: &Value) -> Result<(), AicError> {
    if !value.is_null() {
        if expected
            .get(key)
            .is_some_and(|old| !same_memory_setting(key, old, value))
        {
            return Err(super::conflict(key));
        }
        expected[key] = value.clone();
    }
    Ok(())
}

fn record_memory_settings(expected: &mut Value, memory: &Value) -> Result<(), AicError> {
    for key in [
        "enable_prefix_caching",
        "hash_block_size_tokens",
        "mamba_cache_mode",
        "gpu_memory_utilization",
    ] {
        record_memory_field(expected, memory, key)?;
    }
    Ok(())
}

fn record_collection_settings(expected: &mut Value, entry: &Value) -> Result<(), AicError> {
    let limits = [
        ("max_num_tokens", "max_num_batched_tokens"),
        ("max_batch_size", "max_num_seqs"),
    ];
    let artifacts = entry["artifacts"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|r| &r["evidence"])
        .filter(|r| matches!(r["kind"].as_str(), Some("worker" | "scheduler")));
    for settings in [&entry["runtime_settings"], &entry["resolved_config"]]
        .into_iter()
        .chain(artifacts.clone().map(|r| &r["resolved_config"]))
    {
        record_memory_field(expected, &settings["model_config"], "max_model_len")?;
        record_memory_field(
            expected,
            &settings["cache_config"],
            "gpu_memory_utilization",
        )?;
        for (key, serving) in limits {
            record_field(expected, key, &settings["scheduler_config"][serving])?;
        }
    }
    for launch in std::iter::once(&entry["launch"]).chain(artifacts.map(|r| &r["launch"])) {
        let collection = &launch["collection"];
        record_memory_field(expected, collection, "max_model_len")?;
        record_memory_field(expected, collection, "gpu_memory_utilization")?;
        for (key, serving) in limits {
            record_field(expected, key, &collection[serving])?;
        }
    }
    Ok(())
}

fn record_resource_limits(expected: &mut Value, resources: &Value) -> Result<(), AicError> {
    record_memory_field(expected, &resources["runtime_memory"], "max_model_len")?;
    for key in ["max_num_tokens", "max_batch_size"] {
        record_memory_field(expected, resources, key)?;
    }
    Ok(())
}

pub(super) fn record_cell_memory(
    cell: &Value,
    entry: &Value,
    compatibility: &Value,
    expected: &mut Value,
) -> Result<Option<u64>, AicError> {
    let memory = &cell["runtime_memory"];
    let mut page = None;
    if identified_source(entry) {
        for group in cell["cache_groups"].as_array().into_iter().flatten() {
            super::merge_observed(
                &mut page,
                pool_field("page_size_bytes", &[group])?,
                "page_size_bytes",
            )?;
        }
    }
    let (limit, complete) = rank_limits(entry, page)?;
    let observed = limit.filter(|_| complete);
    let saved = memory["kv_cache_bytes"].as_u64();
    let formal = (entry["source"] == "runtime_observations")
        .then(|| compatibility["observed_capacity_bytes"].as_u64())
        .flatten();
    if !complete {
        if saved.or(formal).zip(limit).is_some_and(|(s, l)| s > l) {
            return Err(capacity_conflict());
        }
        retain_bound(expected, limit);
    }
    for (a, b) in [(observed, saved), (formal, observed.or(saved))] {
        if a.zip(b).is_some_and(|(a, b)| a != b) {
            return Err(super::conflict("kv_cache_bytes"));
        }
    }
    if formal
        .zip(compatibility["accepted_capacity_bytes"].as_u64())
        .is_some_and(|(seen, accepted)| seen < accepted)
    {
        return Err(super::conflict("kv_cache_bytes"));
    }
    record_memory_settings(expected, memory)?;
    record_resource_limits(expected, cell)?;
    record_collection_settings(expected, entry)?;
    record_prefix_settings(expected, entry)?;
    Ok(observed.or(saved).or(formal))
}

/// The importer keeps the first collected phase's settings and the minimum usable rank
/// capacity. A registered draft can carry a separately labelled capacity override.
pub(super) fn selected_memory(evidence: &Value) -> Result<Value, AicError> {
    let mut expected = serde_json::json!({});
    let capacity = if matches!(
        evidence["schema_version"].as_str(),
        Some("aisimulate-onboarding-runtime-probe/v1" | "aisimulate-onboarding-runtime-probe/v2")
    ) {
        let resources = &evidence["observed_resources"];
        let memory = &resources["runtime_memory"];
        record_memory_settings(&mut expected, memory)?;
        record_resource_limits(&mut expected, resources)?;
        record_collection_settings(&mut expected, &evidence["nixl_observation"])?;
        let recorded = memory["kv_cache_bytes"].as_u64();
        // The released draft writers strip raw provenance from observed_resources. If an
        // archive also carries it, validate that measurement before applying a user override.
        if let Some(direct) = super::parse_provenance(memory["provenance"].as_str())? {
            let measured = selected_memory(&direct)?;
            for (key, value) in measured.as_object().into_iter().flatten() {
                if !matches!(key.as_str(), "kv_cache_bytes" | "kv_cache_bytes_limit") {
                    record_field(&mut expected, key, value)?;
                }
            }
            if measured["kv_cache_bytes"]
                .as_u64()
                .is_some_and(|n| recorded != Some(n))
                || measured["kv_cache_bytes_limit"]
                    .as_u64()
                    .zip(recorded)
                    .is_some_and(|(l, n)| n > l)
            {
                return Err(capacity_conflict());
            }
        }
        let (limit, complete) = rank_limits(&evidence["nixl_observation"], None)?;
        if limit
            .zip(recorded)
            .is_some_and(|(l, n)| n > l || complete && n != l)
        {
            return Err(capacity_conflict());
        }
        if let Some(change) = evidence["user_overrides"].get("runtime_memory.kv_cache_bytes") {
            if change["observed"].as_u64() != recorded
                || change["source"] != "user override; assumption, not a runtime measurement"
            {
                return Err(super::conflict("kv_cache_bytes"));
            }
            Some(
                change["value"]
                    .as_u64()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| super::conflict("kv_cache_bytes"))?,
            )
        } else {
            recorded
        }
    } else if evidence["source"] == "bound_collection_phases" {
        let phases = bound_phases(evidence)?.ok_or_else(invalid)?;
        let mut minimum = None;
        let mut complete = true;
        for (name, entry) in phases {
            record_collection_settings(&mut expected, entry)?;
            let mut settings = serde_json::json!({});
            record_prefix_settings(&mut settings, entry)?;
            if name == "prefill" || !phases.contains_key("prefill") {
                record_memory_settings(&mut expected, &settings)?;
            }
            let (limit, exact) = rank_limits(entry, None)?;
            if let Some(limit) = limit {
                minimum = Some(minimum.map_or(limit, |m: u64| m.min(limit)));
            }
            complete &= exact && limit.is_some();
        }
        if !complete {
            retain_bound(&mut expected, minimum);
        }
        minimum.filter(|_| complete)
    } else if identified_source(evidence) {
        record_collection_settings(&mut expected, evidence)?;
        record_prefix_settings(&mut expected, evidence)?;
        let (limit, complete) = rank_limits(evidence, None)?;
        if !complete {
            retain_bound(&mut expected, limit);
        }
        limit.filter(|_| complete)
    } else {
        None
    };
    if let Some(bytes) = capacity {
        expected["kv_cache_bytes"] = Value::from(bytes);
    }
    Ok(expected)
}

fn file_references(files: &Value, path_key: &str) -> Result<Value, AicError> {
    let mut sorted = BTreeMap::new();
    for file in files.as_array().ok_or_else(invalid)? {
        let path = file[path_key]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(invalid)?;
        if !file["sha256"].as_str().is_some_and(sha256)
            || file
                .get("kind")
                .is_some_and(|v| !v.is_null() && v.as_str().is_none_or(str::is_empty))
            || sorted.insert(path, file.clone()).is_some()
        {
            return Err(invalid());
        }
    }
    Ok(Value::Array(sorted.into_values().collect()))
}

/// Bind the entire portable observation and its recorded file associations. Only the order
/// of file references and worker/capacity rows is immaterial.
pub(crate) fn digest(
    entry: &Value,
    source: Option<&str>,
    inventory: &Value,
    draft: bool,
    cell: Option<&Value>,
) -> Result<String, AicError> {
    let formal = entry["source"] == "vllm_initialized_cache";
    let source = source
        .filter(|s| if formal { !s.is_empty() } else { sha256(s) })
        .ok_or_else(invalid)?;
    let mut observation = entry.as_object().cloned().ok_or_else(invalid)?;
    if draft {
        observation.remove("worker_observations_sha256");
    }
    for key in ["worker_observations", "rank_capacities"] {
        if let Some(rows) = observation.get_mut(key).and_then(Value::as_array_mut) {
            rows.sort_by_cached_key(Value::to_string);
        }
    }
    let mut files = serde_json::Map::new();
    if draft {
        let index = inventory["observations_index"]
            .as_str()
            .ok_or_else(invalid)?;
        let sources = inventory["source_artifacts"]
            .as_array()
            .ok_or_else(invalid)?;
        if !sources.iter().any(|r| {
            r["kind"] == "observations_index" && r["path"] == index && r["sha256"] == source
        }) || !["launch", "model_config"]
            .iter()
            .all(|kind| sources.iter().any(|r| r["kind"] == *kind))
        {
            return Err(invalid());
        }
        files.insert("observations_index".into(), Value::from(index));
    } else {
        if !formal {
            let index = &entry["observations_index"];
            if index["path"].as_str().is_none_or(str::is_empty) || index["sha256"] != source {
                return Err(invalid());
            }
        }
        if entry["artifacts"].as_array().is_none_or(Vec::is_empty) {
            return Err(invalid());
        }
        for key in ["artifacts", "runtime_artifacts", "launch_artifacts"] {
            if let Some(refs) = entry.get(key) {
                observation.insert(key.into(), file_references(refs, "path")?);
            }
        }
    }
    for (key, path_key) in [
        ("source_artifacts", "path"),
        ("formal_data", "relative_path"),
    ] {
        if let Some(refs) = inventory.get(key) {
            files.insert(key.into(), file_references(refs, path_key)?);
        }
    }
    if let Some(resources) = cell {
        let mut resources = resources.as_object().cloned().ok_or_else(invalid)?;
        resources.remove("provenance");
        resources
            .get_mut("runtime_memory")
            .and_then(Value::as_object_mut)
            .ok_or_else(invalid)?
            .remove("provenance");
        files.insert("resources".into(), Value::Object(resources));
    }
    let mut contents = serde_json::json!([source, observation, files]);
    contents.sort_all_objects();
    Ok(format!("{:x}", Sha256::digest(contents.to_string())))
}

/// Each multi-cell receipt also binds the complete set. Removing a cell and its own
/// receipt leaves every surviving receipt inconsistent, even when the source files are offline.
pub(super) fn bound_cell_digests(mut digests: Vec<String>) -> Result<Vec<String>, AicError> {
    digests.sort_unstable();
    if digests.is_empty()
        || digests.iter().any(|d| !sha256(d))
        || digests.windows(2).any(|w| w[0] == w[1])
    {
        return Err(invalid());
    }
    if digests.len() > 1 {
        let set = Sha256::digest(digests.concat());
        for digest in &mut digests {
            *digest = format!(
                "{:x}",
                Sha256::new()
                    .chain_update(set)
                    .chain_update(digest.as_bytes())
                    .finalize()
            );
        }
        digests.sort_unstable();
    }
    Ok(digests)
}

pub(super) fn identified_source(entry: &Value) -> bool {
    let formal = entry["source"] == "vllm_initialized_cache"
        && (entry["observer_schema_version"].is_string() || entry["plan_sha256"].is_string());
    let probe = entry["source"] == "runtime_observations"
        && (entry["observation_schema"] == INDEXED_SCHEMA
            || entry.pointer("/launch/topology").is_some()
            || entry.pointer("/observations_index/sha256").is_some());
    formal || probe
}

/// A full capture retains raw files for every worker and scheduler. A historical compact cell
/// may legitimately retain only file references and capacities. Validate each against the
/// recorded and selected topology, including when just one independent roster is available.
pub(super) fn validate_source(
    entry: &Value,
    capture: Capture,
    selected_width: Option<u64>,
    selected_tp: Option<u64>,
) -> Result<bool, AicError> {
    if !identified_source(entry) {
        return Ok(false);
    }
    let mut tp = selected_tp;
    let mut dp = None;
    for record in std::iter::once(entry).chain(
        entry["artifacts"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|file| &file["evidence"]),
    ) {
        let topology = &record["launch"]["topology"];
        let configs = [
            &record["runtime_settings"]["parallel_config"],
            &record["resolved_config"]["parallel_config"],
        ];
        for (axis, field, size) in [
            ("tp", "tensor_parallel_size", &mut tp),
            ("dp", "data_parallel_size", &mut dp),
        ] {
            for value in [
                topology.get(axis),
                configs[0].get(field),
                configs[1].get(field),
            ]
            .into_iter()
            .flatten()
            .filter(|v| !v.is_null())
            {
                let value = super::positive(value).ok_or_else(invalid)?;
                if size.replace(value).is_some_and(|saved| saved != value) {
                    return Err(invalid());
                }
            }
        }
        if ["pp", "cp"].iter().any(|key| {
            topology
                .get(*key)
                .is_some_and(|v| !v.is_null() && v.as_u64() != Some(1))
        }) || configs.iter().any(|p| {
            [
                "pipeline_parallel_size",
                "decode_context_parallel_size",
                "prefill_context_parallel_size",
            ]
            .iter()
            .any(|key| {
                p.get(*key)
                    .is_some_and(|v| !v.is_null() && v.as_u64() != Some(1))
            })
        }) || record
            .get("pp_rank")
            .is_some_and(|rank| !rank.is_null() && rank.as_u64() != Some(0))
        {
            return Err(invalid());
        }
    }
    let width = tp
        .zip(dp)
        .map(|(t, d)| t.checked_mul(d).ok_or_else(invalid))
        .transpose()?;
    if width.zip(selected_width).is_some_and(|(a, b)| a != b) {
        return Err(invalid());
    }
    let width = width.or(selected_width);
    let capacities = entry
        .get("rank_capacities")
        .map(|v| v.as_array().ok_or_else(invalid))
        .transpose()?;
    if capture != Capture::Full {
        let capacities = capacities.ok_or_else(invalid)?;
        if capture == Capture::References {
            if entry["source"] == "runtime_observations" {
                let index = &entry["observations_index"];
                if index["path"].as_str().is_none_or(str::is_empty)
                    || !index["sha256"].as_str().is_some_and(sha256)
                {
                    return Err(invalid());
                }
            }
            for key in ["artifacts", "runtime_artifacts", "launch_artifacts"] {
                if let Some(refs) = entry.get(key) {
                    file_references(refs, "path")?;
                }
            }
            // Both original writers retained one observation per worker and one scheduler per DP pool.
            let pools = capacities
                .iter()
                .map(|r| (r["phase"].as_str(), r["dp_rank"].as_u64()))
                .collect::<BTreeSet<_>>();
            if entry["artifacts"]
                .as_array()
                .is_none_or(|files| files.len() != capacities.len() + pools.len())
            {
                return Err(invalid());
            }
        }
        if entry.get("worker_observations").is_none() {
            validate(entry, capacities, width, tp, None, true)?;
            if entry["worker_attention_backends"]
                .as_array()
                .is_some_and(|names| names.len() != capacities.len())
            {
                return Err(invalid());
            }
        }
        return Ok(true);
    }
    let files = entry["artifacts"].as_array().ok_or_else(invalid)?;
    if files.iter().any(|f| f["evidence"].is_null()) {
        return Err(invalid());
    }
    let workers: Vec<_> = files
        .iter()
        .map(|f| &f["evidence"])
        .filter(|r| r["kind"] == "worker")
        .collect();
    validate(
        entry,
        workers.iter().copied(),
        width,
        tp,
        capacities.map(Vec::as_slice),
        true,
    )?;
    let pool = |row: &Value| -> Result<_, AicError> {
        Ok((
            phase(entry, &row["phase"])?,
            row["dp_rank"].as_u64().ok_or_else(invalid)?,
        ))
    };
    let worker_pools: BTreeSet<_> = workers.iter().map(|r| pool(r)).collect::<Result<_, _>>()?;
    // Every full captured pool must have all TP ranks, even when the total DP width
    // was omitted. validate() already proves every coordinate is distinct and in range.
    if tp.is_some_and(|tp| tp.checked_mul(worker_pools.len() as u64) != Some(workers.len() as u64))
    {
        return Err(invalid());
    }
    let mut schedulers = BTreeSet::new();
    for row in files
        .iter()
        .map(|f| &f["evidence"])
        .filter(|r| r["kind"] == "scheduler")
    {
        if !schedulers.insert(pool(row)?) {
            return Err(invalid());
        }
    }
    if schedulers != worker_pools {
        return Err(invalid());
    }
    Ok(true)
}

// The original formal memory collector measured one cell and omitted its phase name.
fn phase(entry: &Value, value: &Value) -> Result<&'static str, AicError> {
    match value.as_str() {
        Some("prefill") => Ok("prefill"),
        Some("decode") => Ok("decode"),
        None if value.is_null() && entry["source"] == "vllm_initialized_cache" => Ok(""),
        _ => Err(invalid()),
    }
}

/// The older compact projection retained TP and phase but omitted DP coordinates. Its per-TP
/// multiplicity is still known. Current projections retain all three coordinates.
pub(super) fn validate<'a>(
    entry: &Value,
    workers: impl IntoIterator<Item = &'a Value>,
    width: Option<u64>,
    tp: Option<u64>,
    capacities: Option<&[Value]>,
    require_dp: bool,
) -> Result<(), AicError> {
    let mut slots = BTreeMap::new();
    let mut full_slots = BTreeSet::new();
    let mut sizes = BTreeMap::new();
    for worker in workers {
        let phase = phase(entry, &worker["phase"])?;
        let rank = worker["tp_rank"].as_u64().ok_or_else(invalid)?;
        if tp.is_some_and(|t| rank >= t) {
            return Err(invalid());
        }
        *slots.entry((phase, rank)).or_insert(0_u64) += 1;
        *sizes.entry(phase).or_insert(0_u64) += 1;
        if require_dp || !worker["dp_rank"].is_null() {
            let dp = worker["dp_rank"].as_u64().ok_or_else(invalid)?;
            if !full_slots.insert((phase, rank, dp))
                || width.zip(tp).is_some_and(|(w, t)| t == 0 || dp >= w / t)
            {
                return Err(invalid());
            }
        }
    }
    if entry["source"] == "runtime_observations" {
        // The importer stores one phase-bound launch receipt per captured phase, including
        // for single-role imports. Some v0.33 phases also retained prefix-caching evidence.
        if entry["launch_artifacts"]
            .as_array()
            .is_some_and(|files| files.len() != sizes.len())
            || entry["prefix_caching"].as_object().is_some_and(|policies| {
                policies.keys().any(|p| {
                    matches!(p.as_str(), "prefill" | "decode") && !sizes.contains_key(p.as_str())
                })
            })
        {
            return Err(invalid());
        }
    }
    if slots.is_empty()
        || width.is_some_and(|w| sizes.values().any(|&n| n != w))
        || width.zip(tp).is_some_and(|(w, t)| {
            t == 0 || !w.is_multiple_of(t) || slots.values().any(|&n| n != w / t)
        })
    {
        return Err(invalid());
    }
    if let Some(capacities) = capacities {
        let mut expected = BTreeMap::new();
        let mut coordinates = BTreeSet::new();
        for row in capacities {
            let phase = phase(entry, &row["phase"])?;
            let rank = row["tp_rank"].as_u64().ok_or_else(invalid)?;
            let dp = row["dp_rank"].as_u64().ok_or_else(invalid)?;
            *expected.entry((phase, rank)).or_insert(0_u64) += 1;
            if !coordinates.insert((phase, rank, dp))
                || width.zip(tp).is_some_and(|(w, t)| t == 0 || dp >= w / t)
            {
                return Err(invalid());
            }
        }
        if expected != slots || !full_slots.is_subset(&coordinates) {
            return Err(invalid());
        }
    }
    Ok(())
}

/// An augmenting path lets a previously matched worker take a different peer. Every successful
/// iteration assigns one additional physical slot. Anonymous slots never acquire a guessed TP rank.
pub(super) fn can_pair<L, R>(
    prefill: &[L],
    decode: &[R],
    compatible: impl Fn(&L, &R) -> bool,
) -> bool {
    let mut left_peer = vec![None; prefill.len()];
    let mut right_peer = vec![None; decode.len()];
    for start in 0..prefill.len() {
        let mut parent = vec![None; decode.len()];
        let mut queue = VecDeque::from([start]);
        let free = 'search: loop {
            let Some(left) = queue.pop_front() else {
                return false;
            };
            for (right, peer) in decode.iter().enumerate() {
                if parent[right].is_some() || !compatible(&prefill[left], peer) {
                    continue;
                }
                parent[right] = Some(left);
                match right_peer[right] {
                    None => break 'search right,
                    Some(matched) => queue.push_back(matched),
                }
            }
        };
        let mut next = Some(free);
        while let Some(right) = next {
            let left = parent[right].expect("augmenting path reaches matched worker");
            right_peer[right] = Some(left);
            next = left_peer[left].replace(right);
        }
    }
    true
}

/// Assign one worker from each complete cell to each physical slot, retaining all their
/// common settings. A handoff also needs the merged workers to fit the remote deployment.
fn assign_workers(
    mut cells: Vec<Vec<Worker>>,
    handoff: Option<&dyn Fn(&[Worker]) -> bool>,
) -> bool {
    fn join(a: &Worker, b: &Worker) -> Option<Worker> {
        if a.tp_rank.zip(b.tp_rank).is_some_and(|(x, y)| x != y)
            || a.dp_rank.zip(b.dp_rank).is_some_and(|(x, y)| x != y)
        {
            return None;
        }
        let mut worker = a.clone();
        worker.combine(b).ok()?;
        worker.tp_rank = a.tp_rank.or(b.tp_rank);
        worker.dp_rank = a.dp_rank.or(b.dp_rank);
        (super::layout::possible_gpu(&worker) != 0).then_some(worker)
    }
    fn assign(
        slots: &mut [Worker],
        cells: &[Vec<Worker>],
        used: &mut [bool],
        i: usize,
        first_slot: usize,
        handoff: Option<&dyn Fn(&[Worker]) -> bool>,
    ) -> bool {
        let Some((cell, later)) = cells.split_first() else {
            return handoff.is_none_or(|fits| fits(slots));
        };
        if cell.len() != slots.len() {
            return false;
        }
        if i == 0 {
            if !can_pair(slots, cell, |a, b| join(a, b).is_some()) {
                return false;
            }
            if later.is_empty() && handoff.is_none() {
                return true;
            }
        }
        let Some(worker) = cell.get(i) else {
            return assign(slots, later, &mut vec![false; slots.len()], 0, 0, handoff);
        };
        let mut tried = BTreeSet::new();
        for j in first_slot..slots.len() {
            if used[j] || !tried.insert(slots[j].clone()) {
                continue;
            }
            if let Some(merged) = join(&slots[j], worker) {
                let old = std::mem::replace(&mut slots[j], merged);
                used[j] = true;
                // Swapping two identical rows yields the same merged deployment.
                let next_slot = if cell.get(i + 1) == Some(worker) {
                    j + 1
                } else {
                    0
                };
                if assign(slots, cells, used, i + 1, next_slot, handoff) {
                    return true;
                }
                slots[j] = old;
                used[j] = false;
            }
        }
        false
    }
    for cell in &mut cells {
        cell.sort_unstable();
    }
    cells.sort_unstable();
    cells.dedup();
    let Some(mut first) = cells.pop() else {
        return true;
    };
    let mut used = vec![false; first.len()];
    assign(&mut first, &cells, &mut used, 0, 0, handoff)
}

pub(super) fn handoff_workers_fit(
    rosters: &[Vec<Worker>],
    fits: &dyn Fn(&[Worker]) -> bool,
) -> bool {
    match rosters {
        [] => true,
        [one] => fits(one),
        _ => assign_workers(rosters.to_vec(), Some(fits)),
    }
}

pub(super) fn workers_fit(rosters: &[&[Worker]]) -> bool {
    if rosters
        .iter()
        .flat_map(|r| r.iter())
        .all(|w| w.tp_rank.is_some())
    {
        let ranks: BTreeSet<_> = rosters[0].iter().map(|w| w.tp_rank).collect();
        ranks.into_iter().all(|rank| {
            assign_workers(
                rosters
                    .iter()
                    .map(|r| r.iter().filter(|w| w.tp_rank == rank).cloned().collect())
                    .collect(),
                None,
            )
        })
    } else {
        assign_workers(rosters.iter().map(|r| r.to_vec()).collect(), None)
    }
}

/// All DP routes at one TP rank must admit the same checked handshake hash.
pub(super) fn handoff_backends_fit(
    rosters: &[&[Worker]],
    slots: usize,
    hash_layouts: Option<u8>,
    rule: super::BackendNameRule,
) -> bool {
    handoff_backends_fit_by_rank(rosters, slots, hash_layouts, rule, |w| w.tp_rank)
}

pub(super) fn routed_backends_fit<'a>(
    workers: impl Iterator<Item = (u64, &'a Worker)>,
    check: (u8, super::BackendNameRule),
) -> bool {
    partial_routed_backends_fit(
        workers.map(|(route, worker)| (Some(route), worker)),
        check,
        None,
    )
}

pub(super) fn partial_routed_backends_fit<'a>(
    workers: impl Iterator<Item = (Option<u64>, &'a Worker)>,
    (layouts, rule): (u8, super::BackendNameRule),
    route_count: Option<u64>,
) -> bool {
    let mut routes = BTreeMap::<_, Vec<_>>::new();
    let mut unranked = Vec::new();
    let check_packed = layouts & super::layout::BLOCK_FIRST != 0;
    let workers = workers.flat_map(move |(route, worker)| {
        let supplemental = worker
            .bound_packed_backends
            .iter()
            .filter(move |_| check_packed)
            .map(move |evidence| (route, evidence.as_ref()));
        std::iter::once((route, worker)).chain(supplemental)
    });
    for (route, worker) in workers.filter(|(_, worker)| {
        !worker.backends.is_empty()
            || layouts & super::layout::LAYER_FIRST != 0 && worker.has_first_names()
    }) {
        if let Some(route) = route {
            routes
                .entry(route)
                .or_default()
                .push(std::slice::from_ref(worker));
        } else if route_count.is_some()
            && worker.tp_rank.is_none()
            && worker.first_names_known(rule)
        {
            unranked.push(worker);
        }
    }
    let fits = |rosters: &[&[Worker]]| {
        rosters.len() < 2
            || handoff_backends_fit_by_rank(rosters, 1, Some(layouts), rule, |_| Some(0))
    };
    let Some(route_count) = route_count.filter(|_| !unranked.is_empty()) else {
        return routes.values().all(|rosters| fits(rosters));
    };
    // The handshake uses only the first backend. Only complete name evidence constrains a route.
    debug_assert!(layouts != 0 && layouts & !super::layout::LAYER_FIRST == 0);
    let mut names = BTreeSet::new();
    for worker in routes
        .values()
        .flatten()
        .flat_map(|rows| rows.iter())
        .chain(unranked.iter().copied())
    {
        if let Some(first) = worker.first_names() {
            names.extend(first.iter().map(String::as_str));
        } else {
            names.extend(worker.backends.iter().map(String::as_str));
        }
    }
    let mut choices: Vec<Vec<_>> = routes
        .values()
        .map(|observations| {
            names
                .iter()
                .copied()
                .filter(|name| {
                    observations
                        .iter()
                        .flat_map(|rows| rows.iter())
                        .all(|worker| {
                            !worker.first_names_known(rule) || worker.could_be_first(name)
                        })
                })
                .collect()
        })
        .collect();
    if choices.iter().any(Vec::is_empty) {
        return false;
    }
    let required: BTreeSet<Vec<_>> = unranked
        .iter()
        .map(|worker| {
            names
                .iter()
                .copied()
                .filter(|name| worker.could_be_first(name))
                .collect()
        })
        .collect();
    if required.iter().filter(|names| names.len() == 1).count() as u64 > route_count {
        return false;
    }
    // Each unobserved route can choose any name. Extra routes beyond the number
    // of distinct observations cannot affect feasibility.
    let missing = route_count
        .saturating_sub(choices.len() as u64)
        .min(required.len() as u64);
    choices.resize_with(choices.len() + missing as usize, || {
        names.iter().copied().collect()
    });
    joint_first_backends_fit(&mut choices, &required)
}

/// Pick one backend per route. Partial observations constrain that choice without reserving slots.
fn joint_first_backends_fit(choices: &mut [Vec<&str>], required: &BTreeSet<Vec<&str>>) -> bool {
    let Some(next) = required
        .iter()
        .filter(|names| {
            !choices
                .iter()
                .any(|route| matches!(route.as_slice(), [name] if names.contains(name)))
        })
        .min_by_key(|names| names.len())
    else {
        return true;
    };
    for index in 0..choices.len() {
        if choices[index].len() < 2 || choices[..index].contains(&choices[index]) {
            continue;
        }
        let available = std::mem::take(&mut choices[index]);
        for &name in available.iter().filter(|name| next.contains(name)) {
            choices[index] = vec![name];
            if joint_first_backends_fit(choices, required) {
                return true;
            }
        }
        choices[index] = available;
    }
    false
}

fn handoff_backends_fit_by_rank(
    rosters: &[&[Worker]],
    slots: usize,
    hash_layouts: Option<u8>,
    rule: super::BackendNameRule,
    rank: impl Fn(&Worker) -> Option<u64>,
) -> bool {
    let at_slot = |w: &Worker, i: usize| rank(w).is_none_or(|rank| rank == i as u64);
    let Some(layouts) = hash_layouts else {
        if rosters
            .iter()
            .flat_map(|r| r.iter())
            .any(|w| !w.backends.is_empty() && !w.selected_names_known(rule))
        {
            let names: Vec<Vec<_>> = rosters
                .iter()
                .map(|r| {
                    r.iter()
                        .map(|w| Worker {
                            backends: if w.selected_names_known(rule) {
                                w.backends.clone()
                            } else {
                                Vec::new()
                            },
                            tp_rank: rank(w),
                            dp_rank: w.dp_rank,
                            ..Default::default()
                        })
                        .collect()
                })
                .collect();
            return backends_fit(
                &names.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                slots,
                at_slot,
            );
        }
        return backends_fit(rosters, slots, at_slot);
    };
    let workers = rosters.iter().flat_map(|r| r.iter());
    let mut first = BTreeSet::new();
    let mut packed = BTreeSet::new();
    let mut by_rank = BTreeMap::<_, (BTreeSet<_>, BTreeSet<_>)>::new();
    for w in workers {
        if layouts & super::layout::LAYER_FIRST != 0 {
            if let Some(observed) = w.first_names() {
                first.extend(observed.iter());
            } else {
                first.extend(&w.backends);
            }
        }
        if !w.backends.is_empty() && layouts & super::layout::BLOCK_FIRST != 0 {
            let keys = w.packed_keys(rule);
            if let Some(rank) = rank(w).or_else(|| (slots == 1).then_some(0)) {
                let (complete, physical) = by_rank.entry(rank).or_default();
                if let [key] = keys.as_slice()
                    && key.exact
                {
                    complete.insert(*key);
                    if key.minimum_names.is_some()
                        && let Some(selection) = key.physical
                    {
                        physical.insert(selection);
                    }
                } else if keys.is_empty()
                    && let Some(selection) = w.physical_selection()
                {
                    physical.insert(selection);
                }
            }
            packed.extend(keys);
        }
    }
    // An unknown layout may still hash its first backend. Rule out only the
    // packed choice at ranks whose measured workers have no common packed wire.
    let no_packed_wire: BTreeSet<_> = by_rank
        .into_iter()
        .filter_map(|(rank, (keys, physical))| {
            (!super::backend_names::common_packed_wire(
                &keys,
                &physical,
                rule == super::BackendNameRule::DistinctNames,
            ))
            .then_some(rank)
        })
        .collect();
    // Pairwise overlap does not guarantee one hash for three or more DP peers.
    // Use every concrete wire of a bounded case or class inventory as a candidate.
    let mut words = BTreeSet::new();
    let mut expanded = BTreeSet::new();
    let mut budget = 65_536;
    packed.retain(|key| {
        if let Some(wires) = key.possible_wires(&mut budget) {
            words.extend(wires);
            expanded.insert(*key);
            false
        } else {
            true
        }
    });
    packed.extend(words.iter().map(|word| super::backend_names::Key {
        names: std::slice::from_ref(word),
        physical: None,
        exact: true,
        minimum_names: None,
        classes: None,
    }));
    let mut choices = Vec::new();
    for roster in rosters {
        let mut row = Vec::new();
        for w in *roster {
            let mut names = Vec::new();
            let first_wire = layouts & super::layout::LAYER_FIRST != 0 && w.has_first_names();
            let packed_wire = layouts & super::layout::BLOCK_FIRST != 0 && !w.backends.is_empty();
            if !w.backends.is_empty() || first_wire {
                if first_wire {
                    let observed = w.first_names_known(rule);
                    if !observed {
                        names.push("first:unknown".to_owned());
                    }
                    names.extend(
                        first
                            .iter()
                            .filter(|n| !observed || w.could_be_first(n))
                            .map(|n| format!("first:{n}")),
                    );
                }
                if packed_wire
                    && rank(w)
                        .or_else(|| (slots == 1).then_some(0))
                        .is_none_or(|rank| !no_packed_wire.contains(&rank))
                {
                    let own = w.packed_keys(rule);
                    // A shared unrecorded spelling remains possible after the
                    // known ranks' required wire endpoints were reconciled above.
                    if own.is_empty() {
                        names.push("packed:unknown".to_owned());
                    }
                    // A lossy candidate can stand for several incompatible exact strings.
                    // Only workers lacking an exact spelling can share that anonymous candidate.
                    names.extend(
                        packed
                            .iter()
                            .enumerate()
                            .filter(|(_, k)| {
                                own.is_empty() && w.permits_packed(k, rule)
                                    || own.iter().any(|a| {
                                        (!a.exact || k.exact)
                                            && (!(a.fixed() || expanded.contains(a)) || k.fixed())
                                            && (!a.classes.is_some_and(|n| n.upper_bound.is_some())
                                                || k.fixed()
                                                || k.classes
                                                    .is_some_and(|n| n.upper_bound.is_some()))
                                            && a.overlaps(k)
                                    })
                            })
                            .map(|(i, _)| format!("packed:{i}")),
                    );
                }
                if names.is_empty() {
                    return false;
                }
            }
            row.push(Worker {
                backends: names,
                tp_rank: rank(w),
                dp_rank: w.dp_rank,
                ..Default::default()
            });
        }
        choices.push(row);
    }
    backends_fit(
        &choices.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        slots,
        at_slot,
    )
}

/// Each slot needs one possible initialized backend. On one deployment a slot is a physical
/// TP/DP worker. Across a handoff it is a TP rank shared by every routable DP peer.
pub(super) fn backends_fit(
    rosters: &[&[Worker]],
    slots: usize,
    allowed: impl Fn(&Worker, usize) -> bool,
) -> bool {
    if slots == 0
        || rosters
            .iter()
            .any(|r| r.is_empty() || !r.len().is_multiple_of(slots))
    {
        return false;
    }
    if rosters.len() == 1 && rosters[0].len() == slots {
        return true;
    }
    let names: BTreeSet<_> = rosters
        .iter()
        .flat_map(|r| r.iter())
        .flat_map(|w| &w.backends)
        .collect();
    if names.len() <= 1
        || names.iter().any(|name| {
            rosters.iter().all(|r| {
                r.iter()
                    .all(|w| w.backends.is_empty() || w.backends.contains(name))
            })
        })
    {
        return true;
    }
    // Names that occur in exactly the same observed sets are interchangeable for the handshake.
    // Keep one representative even when hundreds of workers repeated a mixed per-layer set.
    let recorded: BTreeSet<_> = rosters
        .iter()
        .flat_map(|r| r.iter())
        .map(|w| &w.backends)
        .collect();
    let mut signatures = BTreeSet::new();
    let names: Vec<_> = names
        .into_iter()
        .filter(|name| {
            signatures.insert(
                recorded
                    .iter()
                    .map(|set| set.contains(name))
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    // Count forced names first. For anonymous singleton observations this is the entire
    // feasibility test: remaining slots in every roster have unobserved names.
    let mut required = BTreeMap::new();
    let mut anonymous_singletons = true;
    for roster in rosters {
        let copies = roster.len() / slots;
        let mut counts = BTreeMap::new();
        for worker in *roster {
            anonymous_singletons &= worker.tp_rank.is_none() && worker.dp_rank.is_none();
            if !worker.backends.is_empty() {
                let mut options = names
                    .iter()
                    .copied()
                    .filter(|n| worker.backends.contains(n));
                let first = options
                    .next()
                    .expect("each observed class has a representative");
                if options.next().is_none() {
                    *counts.entry(first).or_insert(0usize) += 1;
                } else {
                    anonymous_singletons = false;
                }
            }
        }
        for (name, n) in counts {
            let needed = required.entry(name).or_insert(0usize);
            *needed = (*needed).max(n.div_ceil(copies));
        }
    }
    if required.values().sum::<usize>() > slots || slots == 1 {
        return false;
    }
    if anonymous_singletons {
        return true;
    }

    // Equal-sized feasible rosters must have a perfect bipartite matching. When each
    // slot holds just one worker and one roster has no coordinates, this test is also sufficient.
    for (i, a) in rosters.iter().enumerate() {
        for b in &rosters[..i] {
            if a.len() != b.len() {
                continue;
            }
            if !can_pair(a, b, |x, y| {
                (x.tp_rank.is_none() || y.tp_rank.is_none() || x.tp_rank == y.tp_rank)
                    && !x.excludes_first(y, false, super::BackendNameRule::Unspecified)
            }) {
                return false;
            }
            if rosters.len() == 2
                && a.len() == slots
                && [*a, *b].iter().any(|rows| {
                    rows.iter()
                        .all(|w| w.tp_rank.is_none() && w.dp_rank.is_none())
                })
            {
                return true;
            }
        }
    }
    let placements: Vec<_> = rosters
        .iter()
        .map(|roster| {
            roster
                .iter()
                .map(|worker| {
                    let positions: Vec<_> = (0..slots).filter(|&i| allowed(worker, i)).collect();
                    let labels: Vec<_> = (0..names.len())
                        .filter(|&i| {
                            worker.backends.is_empty() || worker.backends.contains(names[i])
                        })
                        .collect();
                    (positions, labels)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut choices = vec![(0..names.len()).collect::<Vec<_>>(); slots];
    for (positions, labels) in placements.iter().flatten() {
        if let [slot] = positions[..] {
            choices[slot].retain(|i| labels.contains(i));
        }
    }
    let fits = |choices: &[Vec<usize>]| {
        placements.iter().all(|roster| {
            let copies = roster.len() / slots;
            let positions: Vec<_> = (0..slots)
                .flat_map(|i| std::iter::repeat_n(i, copies))
                .collect();
            can_pair(roster, &positions, |(positions, labels), slot| {
                positions.contains(slot) && choices[*slot].iter().any(|i| labels.contains(i))
            })
        })
    };
    // Equivalent positions differ only in their lost coordinates. Explore distinct backend
    // selections in sorted order in such slots, never permutations of the original workers.
    let mut previous = BTreeMap::new();
    let prev: Vec<_> = (0..slots)
        .map(|i| {
            let mask: Vec<_> = placements
                .iter()
                .flatten()
                .map(|(positions, _)| positions.contains(&i))
                .collect();
            previous.insert(mask, i)
        })
        .collect();
    fn assign(
        choices: &mut [Vec<usize>],
        prev: &[Option<usize>],
        start: usize,
        fits: &impl Fn(&[Vec<usize>]) -> bool,
    ) -> bool {
        if !fits(choices) {
            return false;
        }
        let Some(i) = (start..choices.len()).find(|&i| choices[i].len() > 1) else {
            return true;
        };
        let lower = prev[i].map_or(0, |j| choices[j][0]);
        let labels = std::mem::take(&mut choices[i]);
        for &name in labels.iter().filter(|&&n| n >= lower) {
            choices[i] = vec![name];
            if assign(choices, prev, i + 1, fits) {
                return true;
            }
        }
        choices[i] = labels;
        false
    }
    assign(&mut choices, &prev, 0, &fits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn stock_cache_normalizer_recognizes_current_and_archived_observers() {
        let binding = |sha: &str| json!({"instrumentation_binding": {"imports": {"fpm_memory_observer": {"sha256": sha}}}});
        // Both revisions implement the 0.33.0 probe's strict raw-spec comparison.
        for sha in [
            "abd6d5c8eef17d01822b704ba2b22fd93f993a7195017c16827bc8d0581de171",
            "e913d8402728d9202c3547f32234378a0d0c37154079305a1925e0a422d0c1dd",
        ] {
            assert!(stock_cache_normalizer(&binding(sha)));
        }
        assert!(!stock_cache_normalizer(&binding(&"0".repeat(64))));
    }

    #[test]
    fn every_dp_worker_must_admit_one_packed_wire_for_the_tp_rank() {
        let worker = |dp, names: &[&str], count: Option<usize>| Worker {
            tp_rank: Some(0),
            dp_rank: Some(dp),
            gpu_cache_layout: super::super::Layouts::named("BLHNC"),
            backend_class_groups: count.map(|count| super::super::backend_names::ClassGroups {
                groups: count,
                minimum: count,
                maximum: count,
            }),
            backend_selected_names: count.map(|_| super::super::backend_names::SelectedNames {
                minimum_observed: names.len(),
                maximum_unobserved: 0,
                class_bounds: None,
            }),
            backend_class_count: count.map(|count| super::super::backend_names::ClassCount {
                count,
                complete: true,
                upper_bound: Some(count),
            }),
            ..Worker::with_backends(&json!(names))
        };
        let fits = |left: &[Worker], right: &[Worker]| {
            handoff_backends_fit(
                &[left, right],
                1,
                Some(
                    left.iter()
                        .chain(right)
                        .fold(super::super::layout::ALL, |orders, w| {
                            orders & super::super::layout::possible_gpu(w)
                        }),
                ),
                super::super::BackendNameRule::DistinctClasses,
            )
        };
        let two = worker(0, &["A", "B"], Some(3));
        let three = worker(1, &["A", "B"], Some(4));
        let unknown = worker(0, &["A", "B"], None);
        assert!(fits(
            std::slice::from_ref(&two),
            std::slice::from_ref(&unknown)
        ));
        assert!(!fits(&[two, three], &[unknown]));
        // Each pair can pick an assignment, but the three have no common joined key.
        let a = worker(0, &["A", "A,a"], Some(4));
        let b = worker(1, &["A,a", "A,A"], Some(3));
        let c = worker(0, &["A", "a", "A,A"], Some(4));
        for (left, right) in [(&a, &b), (&b, &c), (&a, &c)] {
            assert!(fits(
                std::slice::from_ref(left),
                std::slice::from_ref(right)
            ));
        }
        assert!(!fits(&[a, b], &[c]));

        // These complete class counts each admit thousands of assignments.
        // The remote can match either prefix, but only one wire on the same TP rank.
        let left = worker(0, &["A,B", "C", "D", "E", "F", "G", "H"], Some(14));
        let other = worker(1, &["A,A,B", "C", "D", "E", "F", "G", "H"], Some(13));
        let peer = [worker(
            0,
            &["A", "B", "C", "D", "E", "F", "G", "H"],
            Some(15),
        )];
        assert!(fits(std::slice::from_ref(&left), &peer));
        assert!(fits(std::slice::from_ref(&other), &peer));
        // Former compacts also lost group layer counts. Multi-layer registrations
        // can select a name absent from the measured union, including a compound.
        let archived = |mut w: Worker| {
            w.backend_class_groups = None;
            w.backend_selected_names = None;
            w
        };
        assert!(fits(
            &[archived(left.clone()), archived(other.clone())],
            &peer.clone().map(archived)
        ));
        assert!(!fits(&[left, other], &peer));

        // Every pair has a common wire. Different placements of repeated prefix
        // names leave the same remaining class counts on all three workers.
        let with_prefix = |dp, names: &[&str], count| {
            let mut observed = vec!["00", "01", "02", "03", "04", "05", "06", "07"];
            observed.extend(names);
            worker(dp, &observed, Some(count))
        };
        let a = with_prefix(0, &["A", "B,B"], 16);
        let b = with_prefix(1, &["A", "B", "A,A"], 17);
        let c = with_prefix(0, &["A", "B", "A,A"], 19);
        for (left, right) in [(&a, &b), (&b, &c), (&a, &c)] {
            assert!(fits(
                std::slice::from_ref(left),
                std::slice::from_ref(right)
            ));
        }
        // Both peers may omit the eight ordinary names in a detached old row.
        // Twelve A components and eight B components then take 16/17/19 classes
        // with respectively 4/0/0 "B,B" and 0/3/1 "A,A" registrations.
        assert!(fits(
            &[archived(a.clone()), archived(b.clone())],
            &[archived(c.clone())]
        ));
        let mut ambiguous_peer = c.clone();
        ambiguous_peer.gpu_cache_layout = None;
        let prefill = [a, b];
        assert!(!fits(&prefill, &[c]));
        assert!(!fits(&prefill, std::slice::from_ref(&ambiguous_peer)));
        assert!(fits(&prefill[..1], std::slice::from_ref(&ambiguous_peer)));
        let unknown_layouts = prefill.map(|mut w| {
            w.gpu_cache_layout = None;
            w
        });
        assert!(fits(&unknown_layouts, &[ambiguous_peer]));
    }

    #[test]
    fn sparse_kernel_states_use_the_entire_numeric_wire_range() {
        let maximum = serde_json::json!(u64::MAX);
        assert!(recorded_token_state(&maximum));
        assert!(kernel_states_match(&maximum, u64::MAX, 1));
        assert!(!kernel_states_match(&maximum, 2176, 2176));
        assert!(kernel_states_match(&serde_json::json!(i64::MIN), 2176, 1));
    }

    #[test]
    fn finalized_pool_keeps_its_captured_scheduler_and_context_limits() {
        let cell = json!({"max_num_tokens":1024,"max_batch_size":64,
            "runtime_memory":{"max_model_len":4096,"kv_cache_bytes":1622016}});
        let entry = json!({"runtime_settings":{
            "model_config":{"max_model_len":4096}, "scheduler_config":{"max_num_batched_tokens":1024,"max_num_seqs":64}}});
        let mut identity = super::super::NixlIdentity::default();
        assert_eq!(
            record_cell_memory(&cell, &entry, &Value::Null, &mut identity.recorded_memory).unwrap(),
            Some(1622016)
        );
        let memory = &cell["runtime_memory"];
        let caps = Some((Some(1024), Some(64)));
        assert!(identity.selected_memory(memory, caps).is_ok());
        assert!(
            identity
                .selected_memory(memory, Some((Some(512), Some(64))))
                .is_err()
        );
        assert!(
            identity
                .selected_memory(memory, Some((Some(1024), Some(32))))
                .is_err()
        );
        assert!(
            identity
                .selected_memory(&json!({"max_model_len":8192}), caps)
                .is_err()
        );
        let mut edited = cell.clone();
        edited["max_num_tokens"] = json!(512);
        assert!(record_cell_memory(&edited, &entry, &Value::Null, &mut json!({})).is_err());
    }

    #[test]
    fn selected_memory_retains_the_measured_limits_in_raw_and_draft_records() {
        let settings = json!({"model_config":{"max_model_len":4096},"scheduler_config":{"max_num_batched_tokens":1024,"max_num_seqs":64}});
        let limits = json!({"max_model_len":4096,"max_num_tokens":1024,"max_batch_size":64});
        let raw = json!({"source":"runtime_observations","observation_schema":"aisimulate-runtime-observation/v1","runtime_settings":settings});
        let draft = json!({"schema_version":"aisimulate-onboarding-runtime-probe/v2","observed_resources":{
            "max_num_tokens":1024,"max_batch_size":64,"runtime_memory":{"max_model_len":4096}}});
        assert_eq!(selected_memory(&raw).unwrap(), limits);
        assert_eq!(selected_memory(&draft).unwrap(), limits);
        assert_eq!(
            selected_memory(&json!({"source":"runtime_observations"})).unwrap(),
            json!({})
        );
    }

    #[test]
    fn measured_pool_retains_its_gpu_memory_fraction() {
        let mut expected = json!({});
        let cell = json!({"runtime_memory":{"kv_cache_bytes":1024,"gpu_memory_utilization":0.9}});
        let mut source =
            json!({"runtime_settings":{"cache_config":{"gpu_memory_utilization":0.9}}});
        assert_eq!(
            record_cell_memory(&cell, &source, &Value::Null, &mut expected).unwrap(),
            Some(1024)
        );
        assert_eq!(expected["gpu_memory_utilization"], 0.9);
        source["runtime_settings"]["cache_config"]["gpu_memory_utilization"] = json!(0.5);
        assert!(record_cell_memory(&cell, &source, &Value::Null, &mut expected).is_err());
        let mut full = json!({"gpu_memory_utilization":1});
        record_memory_field(
            &mut full,
            &json!({"gpu_memory_utilization":1.0}),
            "gpu_memory_utilization",
        )
        .unwrap();
    }

    #[test]
    fn bound_collection_retains_each_phases_limits_and_minimum_capacity() {
        let phase = |bytes, phase| {
            json!({"source":"runtime_observations","observation_schema":"aisimulate-runtime-observation/v1",
            "runtime_settings":{"scheduler_config":{"max_num_batched_tokens":1024}},
            "artifacts":[{"evidence":{"kind":"scheduler","resolved_config":{
                "cache_config":{"gpu_memory_utilization":0.9}}}}],
            "rank_capacities":[{"kv_cache_bytes":bytes,"phase":phase}]})
        };
        let mut entry = json!({"source":"bound_collection_phases",
            "phases":{"prefill":phase(4096, "prefill"),"decode":phase(2048, "decode")}});
        assert_eq!(
            selected_memory(&entry).unwrap(),
            json!({
            "max_num_tokens":1024,"gpu_memory_utilization":0.9,"kv_cache_bytes":2048})
        );
        entry["phases"]["decode"]["launch"] = json!({"collection":{"gpu_memory_utilization":0.8}});
        assert!(selected_memory(&entry).is_err());
        entry["phases"]["decode"] = phase(2048, "decode");
        entry["phases"]["prefill"]["launch"] = json!({"worker_type":"aggregated"});
        assert!(selected_memory(&entry).is_ok());
        entry["phases"].as_object_mut().unwrap().remove("decode");
        assert!(selected_memory(&entry).is_err());
        entry["phases"]["prefill"]["launch"] = json!({});
        assert!(selected_memory(&entry).is_err());
        entry["phases"]["prefill"]["launch"]["worker_type"] = json!("prefill");
        assert!(selected_memory(&entry).is_ok());
        entry["phases"]["prefill"] = json!({"source":"runtime_observations","observation_schema":"aisimulate-runtime-observation/v1",
            "prefix_caching":{"prefill":{}},"rank_capacities":[{"phase":"prefill"}]});
        assert!(selected_memory(&entry).is_err());
    }

    #[test]
    fn partially_recorded_ranks_preserve_usable_upper_bounds() {
        let raw = |partial| {
            json!({"rank_capacities":[{"phase":"prefill","dp_rank":0,"tp_rank":0,
            "kv_cache_bytes":3211264},partial]})
        };
        assert_eq!(
            rank_limits(
                &raw(json!({"phase":"decode","dp_rank":0,"tp_rank":0,
            "num_blocks":80,"page_size_bytes":32768,"allocated_cache_bytes":2621440})),
                None
            )
            .unwrap(),
            (Some(2588672), false)
        );
        let invalid =
            raw(json!({"phase":"decode","dp_rank":0,"tp_rank":0,"allocated_cache_bytes":2621441}));
        assert!(rank_limits(&invalid, Some(32768)).is_err());
        let entry =
            raw(json!({"phase":"decode","dp_rank":0,"tp_rank":0,"available_cache_bytes":2621440}));
        assert_eq!(rank_limits(&entry, None).unwrap(), (Some(2_621_439), false));
    }

    #[test]
    fn sparse_rank_byte_measurements_check_each_budget_in_the_same_pool() {
        const PAGE: u64 = 32_768;
        // TP1 retained 98 usable pages. Only ranks sharing its scheduler inherit
        // that count and its physical allocation.
        for (budget, physical, phase, dp, exact) in [
            (99, 100, "decode", Some(0), None),
            (99, 99, "decode", Some(0), Some(true)),
            (100, 100, "decode", Some(0), Some(true)),
            (99, 100, "prefill", Some(0), Some(false)),
            (99, 100, "decode", Some(1), Some(false)),
            (99, 100, "decode", None, Some(false)),
        ] {
            let tp0 = json!({"phase":"decode","dp_rank":0,"tp_rank":0,
                "available_cache_bytes":budget * PAGE});
            let tp1 = json!({"phase":phase,"dp_rank":dp,"tp_rank":1,
                "allocated_cache_bytes":physical * PAGE,"kv_cache_bytes":98 * PAGE});
            for ranks in [[&tp0, &tp1], [&tp1, &tp0]] {
                let entry = json!({"rank_capacities":ranks});
                assert_eq!(
                    rank_limits(&entry, Some(PAGE)).ok(),
                    exact.map(|e| (Some(98 * PAGE), e)),
                    "{entry}"
                );
            }
        }
    }

    #[test]
    fn the_formal_collector_identifies_an_unnamed_single_phase_pool() {
        let mut entry = json!({"rank_capacities":[
            {"dp_rank":0,"tp_rank":0,"available_cache_bytes":99*32},
            {"dp_rank":0,"tp_rank":1,"allocated_cache_bytes":100*32,"kv_cache_bytes":98*32}
        ]});
        assert_eq!(
            rank_limits(&entry, Some(32)).unwrap(),
            (Some(98 * 32), false)
        );
        entry["source"] = json!("vllm_initialized_cache");
        assert!(rank_limits(&entry, Some(32)).is_err());
    }

    #[test]
    fn capacity_agrees_with_the_scheduler_for_each_rank_before_taking_the_minimum() {
        let sizes = |free| {
            json!({"dp_rank":0,"tp_rank":1,"phase":"prefill","num_blocks":100,
            "page_size_bytes":32,"allocated_cache_bytes":3200,"available_cache_bytes":3200,
            "initial_free_blocks":free,"kv_cache_bytes":free * 32})
        };
        let mut evidence = json!({"rank_capacities":[sizes(98),sizes(98)], "artifacts":[{"evidence":{
            "kind":"scheduler","dp_rank":0,"phase":"prefill","cache":{"num_blocks":100,"initial_free_blocks":98,
            "reserved_blocks":2,"null_block_id":0,"permanent_reserved_block_ids":[0,1]}}}]});
        evidence["rank_capacities"][0]["tp_rank"] = json!(0);
        assert_eq!(rank_capacity(&evidence).unwrap(), Some(3136));
        let mut sparse = evidence.clone();
        let pool = sparse["artifacts"][0]["evidence"]["cache"]
            .as_object_mut()
            .unwrap();
        pool.remove("reserved_blocks");
        pool.remove("initial_free_blocks");
        assert_eq!(rank_capacity(&sparse).unwrap(), Some(3136));
        sparse["rank_capacities"] = json!([sizes(99)]);
        assert!(rank_capacity(&sparse).is_err());

        for (field, bad) in [
            ("available_cache_bytes", 3199),
            ("initial_free_blocks", 100),
        ] {
            let mut changed = evidence.clone();
            changed["rank_capacities"][1][field] = json!(bad);
            assert!(rank_capacity(&changed).is_err());
        }
        evidence["rank_capacities"][1] = sizes(99);
        assert!(rank_capacity(&evidence).is_err());
    }

    #[test]
    fn indexed_worker_measurements_match_their_scheduler_and_tensor_block_axis() {
        let spec = json!({"spec_type":"vllm.v1.kv_cache_interface.FullAttentionSpec","dtype":"torch.bfloat16","page_size_bytes":96});
        let group = json!({"kind":"attention","spec_type":super::super::UNIFORM_SPEC,"dtype":null,
            "spec_page_size_bytes":192,"pool_id":"pool","block_size_tokens":8,"layer_names":["a","b"],
            "layer_classes":{"a":"Attention","b":"Attention"},"layer_specs":{"a":spec,"b":spec}});
        let mut scheduler = json!({"groups":[{"spec_type":spec["spec_type"],"dtype":spec["dtype"],
            "spec_page_size_bytes":96,"pool_id":"pool","block_size_tokens":8,"layer_names":["a","b"],
            "layer_specs":{"a":spec,"b":spec}}]});
        let mut worker = json!({"num_blocks":100,"layer_tensors":{"a":[{"block_axis":0,
            "kernel_block_size_tokens":4,"kernel_block_stride":3,"element_size_bytes":2,"shape":[299,2],"stride_bytes":[32,2],"storage_id":"s","storage_offset_bytes":4}]},
            "storages":[{"storage_id":"s","size_bytes":9600}],"model_runner":{"kernel_block_sizes":[4]},
            "tensor_allocations":[{"layers":["a"],"layer_stride":96,"block_stride":96,"offset":0,"storage_id":"s","size":9600}]});
        let groups = [group];
        check_scheduler_groups(&groups, &scheduler).unwrap();
        let measured = [
            json!({"block_size_tokens":8,"layer_names":["a"],"layer_specs":{"a":{"tokens_per_state":2,"page_size_bytes":96}}}),
        ];
        check_tensor_blocks(&json!({"cache": worker}), &measured, None).unwrap();
        let mut shared = worker.clone();
        shared["tensor_allocations"] =
            json!([{"shared_by":["a"],"storage_id":"s","size":9600,"block_stride":0,"offset":0}]);
        shared["layer_tensors"]["a"] = json!({"storage_id":"s","storage_offset_bytes":0,"block_axis":0,
            "kernel_block_size_tokens":8,"shape":[100,2],"stride_bytes":[96,2]});
        check_tensor_blocks(
            &json!({"cache": shared}),
            &[json!({"block_size_tokens":8,"layer_names":["a"]})],
            None,
        )
        .unwrap();
        for (offset, valid) in [(92, true), (94, false)] {
            let mut shaped = shared.clone();
            shaped["tensor_allocations"][0]["offset"] = json!(offset);
            shaped["layer_tensors"]["a"]["storage_offset_bytes"] = json!(offset);
            shaped["layer_tensors"]["a"]["element_size_bytes"] = json!(2);
            assert_eq!(
                check_tensor_blocks(
                    &json!({"cache":shaped}),
                    &[json!({"block_size_tokens":8,"layer_names":["a"]})],
                    None
                )
                .is_ok(),
                valid
            );
        }
        for (path, value) in [
            ("/layer_tensors", json!({})),
            ("/tensor_allocations/0/size", json!(4800)),
            ("/layer_tensors/a/0/storage_id", json!("other")),
            ("/layer_tensors/a/0/block_axis", json!(1)),
            ("/layer_tensors/a/0/kernel_block_stride", Value::Null),
        ] {
            let mut bad = worker.clone();
            *bad.pointer_mut(path).unwrap() = value;
            assert!(
                check_tensor_blocks(&json!({"cache": bad}), &measured, None).is_err(),
                "{path}"
            );
        }
        let record = json!({"cache":{"num_blocks":100,"available_cache_bytes":9600},
            "hardware":{"total_memory_bytes":9600},"raw_cache_config":{"num_blocks":100,"groups":[{"block_size":8}]}});
        check_raw_geometry(&record, &measured).unwrap();
        for (path, value) in [
            ("/raw_cache_config/num_blocks", 50),
            ("/raw_cache_config/groups/0/block_size", 4),
            ("/hardware/total_memory_bytes", 4800),
        ] {
            let mut bad = record.clone();
            *bad.pointer_mut(path).unwrap() = json!(value);
            assert!(check_raw_geometry(&bad, &measured).is_err(), "{path}");
        }
        scheduler["groups"][0]["block_size_tokens"] = json!(16);
        assert!(check_scheduler_groups(&groups, &scheduler).is_err());
        worker["num_blocks"] = json!(200);
        assert!(check_tensor_blocks(&json!({"cache": worker}), &measured, None).is_err());
        assert!(
            measured_rank_capacity(
                &json!({"available_cache_bytes":3201}),
                &json!({"available_cache_bytes":3202}),
                &Value::Null,
                None,
                &mut (None, None)
            )
            .is_err()
        );
    }

    #[test]
    fn indexed_mamba_subviews_fit_each_page_and_do_not_overlap() {
        let groups = [
            json!({"block_size_tokens":4,"layer_names":["s"],"layer_specs":{"s":{
            "spec_type":"vllm.v1.kv_cache_interface.MambaSpec","page_size_bytes":96}}}),
        ];
        let view = |offset| {
            json!({"block_axis":0,"kernel_block_size_tokens":4,"kernel_block_stride":0,
            "element_size_bytes":2,"shape":[100,2],"stride_bytes":[96,2],"storage_id":"pool","storage_offset_bytes":offset})
        };
        let mut worker = json!({"num_blocks":100,"model_runner":{"kernel_block_sizes":[4]},
            "tensor_allocations":[{"storage_id":"pool","size":9600,"layers":["s"],"layer_stride":96,"block_stride":96,"offset":0}],
            "storages":[{"storage_id":"pool","size_bytes":9600}]});
        for (second, valid) in [(92, true), (94, false), (2, false)] {
            worker["layer_tensors"]["s"] = json!([view(0), view(second)]);
            assert_eq!(
                check_tensor_blocks(&json!({"cache": worker}), &groups, None).is_ok(),
                valid,
                "offset {second}"
            );
        }
        // Both views fit in page 0, but the next block begins at byte 92.
        let mut packed = worker.clone();
        packed["layer_tensors"]["s"] = json!([view(0), view(92)]);
        packed["tensor_allocations"][0]["block_stride"] = json!(92);
        for tensor in packed["layer_tensors"]["s"].as_array_mut().unwrap() {
            tensor["stride_bytes"][0] = json!(92);
        }
        assert!(check_tensor_blocks(&json!({"cache": packed}), &groups, None).is_err());
        let mut record = json!({"cache":worker,"raw_cache_config":{"tensor_allocations":[{
            "size":9600,"layers":["s"],"offset":0,"block_stride":96,"layer_stride":96}]}});
        check_raw_geometry(&record, &groups).unwrap();
        for field in ["offset", "layer_stride", "block_stride", "size"] {
            let original = record["raw_cache_config"]["tensor_allocations"][0][field].take();
            record["raw_cache_config"]["tensor_allocations"][0][field] = json!(9601);
            assert!(check_raw_geometry(&record, &groups).is_err(), "{field}");
            record["raw_cache_config"]["tensor_allocations"][0][field] = original;
        }
    }

    #[test]
    fn indexed_layers_of_one_group_own_disjoint_physical_pages() {
        let spec = json!({"spec_type":"vllm.v1.kv_cache_interface.MambaSpec","page_size_bytes":96});
        let groups = [
            json!({"block_size_tokens":4,"layer_names":["a","b"],"layer_specs":{"a":spec,"b":spec}}),
        ];
        let view = |offset| {
            json!([{"block_axis":0,"kernel_block_size_tokens":4,"kernel_block_stride":0,
            "element_size_bytes":2,"shape":[100,2],"stride_bytes":[192,2],
            "storage_id":"pool","storage_offset_bytes":offset}])
        };
        let mut worker = json!({"num_blocks":100,"model_runner":{"kernel_block_sizes":[4]},
            "storages":[{"storage_id":"pool","size_bytes":19200}],
            "tensor_allocations":[{"storage_id":"pool","size":19200,"layers":["a","b"],
                "layer_stride":96,"block_stride":192,"offset":0}],
            "layer_tensors":{"a":view(0),"b":view(96)}});
        // The views themselves occupy only four bytes. Their entire 96-byte pages are reserved.
        for (second, size, valid) in [
            (96, 19200, true),
            (0, 19200, false),
            (94, 19200, false),
            (192, 38400, false),
            (19200, 38400, true),
        ] {
            worker["storages"][0]["size_bytes"] = json!(size);
            worker["tensor_allocations"][0]["size"] = json!(size);
            worker["tensor_allocations"][0]["layer_stride"] = json!(second);
            worker["layer_tensors"]["b"] = view(second);
            assert_eq!(
                check_tensor_blocks(&json!({"cache": worker}), &groups, None).is_ok(),
                valid,
                "offset {second}"
            );
        }
        let separate_groups = ["a", "b"].map(|layer| {
            json!({"block_size_tokens":4,
            "layer_names":[layer],"layer_specs":{(layer):spec}})
        });
        worker["model_runner"]["kernel_block_sizes"] = json!([4, 4]);
        // Different groups may share the same block. A page that crosses into
        // its neighbor or starts one block later overlaps a different block ID.
        for (second, valid) in [(0, true), (94, true), (96, true), (98, false), (192, false)] {
            worker["layer_tensors"]["b"] = view(second);
            worker["tensor_allocations"][0]["layer_stride"] = json!(second);
            assert_eq!(
                check_tensor_blocks(&json!({"cache": worker}), &separate_groups, None).is_ok(),
                valid
            );
        }
        // At the final block no successor exists. A disjoint adjacent page is valid.
        worker["layer_tensors"]["b"] = view(99 * 192 + 96);
        worker["tensor_allocations"][0]["layer_stride"] = json!(99 * 192 + 96);
        check_tensor_blocks(&json!({"cache": worker}), &separate_groups, None).unwrap();
        let allocation = worker["tensor_allocations"][0].as_object_mut().unwrap();
        allocation.remove("layers");
        allocation.remove("layer_stride");
        allocation.insert("shared_by".into(), json!(["a", "b"]));
        assert!(check_tensor_blocks(&json!({"cache": worker}), &separate_groups, None).is_err());
    }

    #[test]
    fn scheduler_hash_matches_its_groups_and_explicit_prefix_match_unit() {
        let mut record = json!({"resolved_config":{"cache_config":{"enable_prefix_caching":true}},
            "cache":{"groups":[{"block_size_tokens":64,"spec_type":"vllm.v1.kv_cache_interface.FullAttentionSpec"},
                {"block_size_tokens":64,"spec_type":"vllm.v1.kv_cache_interface.MambaSpec","state":{"mamba_cache_mode":"align"}}],
                "block_size":64,"hash_block_size":64,"prefix_caching":{"block_size":64}}});
        check_scheduler_hash(&record).unwrap();
        record["cache"]["hash_block_size"] = json!(32);
        assert!(check_scheduler_hash(&record).is_err());
        record["resolved_config"]["cache_config"]["prefix_match_unit"] = json!(32);
        check_scheduler_hash(&record).unwrap();
        record["cache"]["groups"][1]["state"]["mamba_cache_mode"] = json!("none");
        assert!(check_scheduler_hash(&record).is_err());
    }

    #[test]
    fn measured_rank_bytes_agree_with_retained_block_accounting() {
        for (bytes, consistent) in [(95, false), (96, true), (98, true), (100, false)] {
            let row =
                json!({"allocated_cache_bytes":100, "kv_cache_bytes":bytes, "reserved_blocks":2});
            assert_eq!(
                measured_rank_capacity(&row, &Value::Null, &Value::Null, None, &mut (None, None))
                    .is_ok(),
                consistent
            );
        }
        let mut rows = json!({"rank_capacities":[{"initial_free_blocks":98,"num_blocks":100,
            "page_size_bytes":32768,"kv_cache_bytes":3211264,"allocated_cache_bytes":3276800}]});
        assert_eq!(rank_capacity(&rows).unwrap(), Some(3211264));
        for bytes in [0, 6422528] {
            rows["rank_capacities"][0]["kv_cache_bytes"] = json!(bytes);
            assert!(rank_capacity(&rows).is_err());
        }
        rows["rank_capacities"][0]["page_size_bytes"] = Value::Null;
        assert!(rank_capacity(&rows).is_err());
        assert_eq!(
            rank_capacity(&json!({"rank_capacities":[{}]})).unwrap(),
            None
        );
    }

    #[test]
    fn inventoried_formal_index_requires_the_recorded_path_and_digest() {
        let index = json!({"path":"index","sha256":"0".repeat(64)});
        let cell = json!({"observations_index":index});
        let mut manifest = json!({"source_artifacts":[index],"runtime_compatibility":{
            "observations_index":"index","observations_sha256":"0".repeat(64)}});
        assert!(validate_formal_index(&cell, &manifest).is_ok());
        for key in ["observations_index", "observations_sha256"] {
            let saved = manifest["runtime_compatibility"]
                .as_object_mut()
                .unwrap()
                .remove(key)
                .unwrap();
            assert!(validate_formal_index(&cell, &manifest).is_err());
            manifest["runtime_compatibility"][key] = saved;
        }
        assert!(validate_formal_index(&cell, &json!({})).is_ok());
    }

    #[test]
    fn large_anonymous_rosters_keep_multiplicity_of_disjoint_backend_classes() {
        let class = |names: &[&str]| Worker {
            backends: names.iter().map(|n| n.to_string()).collect(),
            ..Default::default()
        };
        let a = class(&["flash_attn", "flashinfer"]);
        let b = class(&["flex_attention", "triton_attn"]);
        let roster = |size, left| {
            std::iter::repeat_n(a.clone(), left)
                .chain(std::iter::repeat_n(b.clone(), size - left))
                .collect::<Vec<_>>()
        };
        for size in [64, 128] {
            let p = roster(size, size * 3 / 4);
            let mut d = roster(size, size / 4);
            assert!(!backends_fit(&[&p, &d], size, |_, _| true));
            d.clone_from(&p);
            d.reverse();
            assert!(backends_fit(&[&p, &d], size, |_, _| true));
            d[0] = Worker::default();
            assert!(backends_fit(&[&p, &d], size, |_, _| true));
        }
    }

    #[test]
    fn captured_topology_checks_raw_workers_without_an_independent_capacity_list() {
        let workers = json!([{"evidence":{"kind":"worker","phase":"prefill","dp_rank":0,"tp_rank":0}},
            {"evidence":{"kind":"worker","phase":"prefill","dp_rank":0,"tp_rank":1}},
            {"evidence":{"kind":"scheduler","phase":"prefill","dp_rank":0}}]);
        let mut entry = json!({"source":"runtime_observations","launch":{"topology":{"tp":2,"dp":1}},
            "artifacts":workers});
        assert!(validate_source(&entry, Capture::Full, None, None).unwrap());
        for value in [json!({}), json!(true), Value::Null, json!([])] {
            let mut malformed = entry.clone();
            malformed["rank_capacities"] = value;
            assert!(validate_source(&malformed, Capture::Full, None, None).is_err());
        }
        let mut legacy = entry.clone();
        legacy["launch"]["topology"]
            .as_object_mut()
            .unwrap()
            .remove("dp");
        assert!(validate_source(&legacy, Capture::Full, Some(2), Some(2)).unwrap());
        let mut overflowing = entry.clone();
        overflowing["launch"]["topology"] = json!({"tp":2,"dp":1_u64 << 63});
        for selected in [None, Some(2)] {
            assert!(validate_source(&overflowing, Capture::Full, selected, Some(2)).is_err());
        }
        entry["launch_artifacts"] = json!([{"path":"a"}, {"path":"b"}]);
        assert!(validate_source(&entry, Capture::Full, None, None).is_err());
        entry["launch_artifacts"] = json!([{"path":"a"}]);
        assert!(validate_source(&entry, Capture::Full, None, None).unwrap());
        entry["artifacts"][0]["evidence"]["tp_rank"] = json!(1);
        assert!(validate_source(&entry, Capture::Full, None, None).is_err());
        entry.as_object_mut().unwrap().remove("artifacts");
        assert!(validate_source(&entry, Capture::Full, None, None).is_err());
        entry["artifacts"] = json!([{"path":"worker.json","sha256":"old"}]);
        assert!(validate_source(&entry, Capture::References, None, None).is_err());
        entry["rank_capacities"] = json!([
            {"phase":"prefill","dp_rank":0,"tp_rank":0}, {"phase":"prefill","dp_rank":0,"tp_rank":1}
        ]);
        assert!(validate_source(&entry, Capture::References, None, None).is_err());
        entry["launch_artifacts"][0]["sha256"] = json!("0".repeat(64));
        entry["artifacts"] = json!(
            ["worker-a", "worker-b", "scheduler"]
                .map(|path| json!({"path":path, "sha256":"0".repeat(64)}))
        );
        assert!(validate_source(&entry, Capture::References, None, None).is_err());
        entry["observations_index"] = json!({"path":"observations.json","sha256":"0".repeat(64)});
        assert!(validate_source(&entry, Capture::References, None, None).unwrap());
    }

    #[test]
    fn anonymous_cells_need_one_assignment_of_backend_and_layout_together() {
        let w = |backend: &str, layout: &str| Worker {
            tp_rank: Some(0),
            backends: vec![backend.to_string()],
            kv_cache_layout: super::super::Layouts::named(layout),
            ..Default::default()
        };
        let a = vec![w("a", "BLHNC"), w("b", "BLNHC")];
        let mut b = a.clone();
        b.reverse();
        assert!(workers_fit(&[&a, &b]));
        let c = vec![w("a", "BLNHC"), w("b", "BLHNC")];
        assert!(!workers_fit(&[&a, &c]));
        b[0].kv_cache_layout = None;
        assert!(workers_fit(&[&a, &b]));
        b[0].kv_cache_layout = super::super::Layouts::named("BLHNC");
        assert!(!workers_fit(&[&a, &b]));
    }

    #[test]
    fn formal_memory_requires_each_dp_scheduler_once_without_a_phase_label() {
        let worker =
            |dp| serde_json::json!({"evidence":{"kind":"worker","tp_rank":0,"dp_rank":dp}});
        let scheduler = |dp| serde_json::json!({"evidence":{"kind":"scheduler","dp_rank":dp}});
        let mut entry = serde_json::json!({"source":"vllm_initialized_cache","plan_sha256":"plan",
            "artifacts":[worker(0),worker(1),scheduler(0),scheduler(1)]});
        assert!(validate_source(&entry, Capture::Full, Some(2), Some(1)).unwrap());
        entry["artifacts"][3] = scheduler(0);
        assert!(validate_source(&entry, Capture::Full, Some(2), Some(1)).is_err());
        entry["artifacts"].as_array_mut().unwrap().pop();
        assert!(validate_source(&entry, Capture::Full, Some(2), Some(1)).is_err());
    }

    #[test]
    fn a_compact_cell_with_no_worker_identity_still_binds_its_rank_capacities() {
        let source = "a".repeat(64);
        let first = json!({"phase":"decode","tp_rank":0,"dp_rank":0,"kv_cache_bytes":256});
        let second = json!({"phase":"decode","tp_rank":1,"dp_rank":0,"kv_cache_bytes":128});
        let mut cell = json!({"rank_capacities":[first,second],"observations_index":{"path":"index","sha256":source},
            "artifacts":[{"path":"worker","kind":"worker","sha256":source}]});
        let original = digest(&cell, Some(&source), &json!({}), false, None).unwrap();
        cell["rank_capacities"].as_array_mut().unwrap().reverse();
        assert_eq!(
            digest(&cell, Some(&source), &json!({}), false, None).unwrap(),
            original
        );
        cell["rank_capacities"][0]["phase"] = json!("prefill");
        assert_ne!(
            digest(&cell, Some(&source), &json!({}), false, None).unwrap(),
            original
        );
    }
}
