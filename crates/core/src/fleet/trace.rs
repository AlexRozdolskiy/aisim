// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real trace loaders for open-loop fleet playback.
//!
//! Supports **JSONL** traces (canonical traffic records, flat JSON request rows,
//! or Mooncake-style `timestamp` + `input_length` + `output_length` + `hash_ids`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Serialize;
use serde_json::Value;

use crate::fleet::config::{TraceFormat, TraceRequestConfig, TraceSourceConfig};

/// Metadata summarizing the trace playback inputs used for a simulation run.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TracePlaybackSummary {
    pub source_path: Option<String>,
    pub format: Option<String>,
    pub loaded_requests: usize,
    pub original_start_ms: Option<f64>,
    pub original_end_ms: Option<f64>,
    pub effective_start_ms: Option<f64>,
    pub effective_end_ms: Option<f64>,
    pub time_scale: f64,
    pub models: BTreeMap<String, usize>,
    pub sla_tiers: BTreeMap<String, usize>,
    pub regions: BTreeMap<String, usize>,
}

/// Load open-loop requests from an external JSONL trace file.
pub fn load_trace_requests(
    cfg: &TraceSourceConfig,
    fallback_region: &str,
    fallback_model: &str,
    default_prefix_block_tokens: usize,
) -> Result<(Vec<TraceRequestConfig>, TracePlaybackSummary)> {
    let path = Path::new(&cfg.path);
    let format = resolve_format(cfg.format);
    let prefix_block_tokens = cfg
        .prefix_block_tokens
        .unwrap_or(default_prefix_block_tokens)
        .max(1);
    let default_region = cfg.default_region.as_deref().unwrap_or(fallback_region);
    let default_model = cfg.default_model.as_deref().unwrap_or(fallback_model);

    let mut requests = match format {
        TraceFormat::Jsonl | TraceFormat::Auto => load_jsonl(
            path,
            cfg,
            default_region,
            default_model,
            prefix_block_tokens,
        )?,
    };

    // Sort deterministically by original arrival timestamp, then request_id.
    requests.sort_by(|a, b| {
        a.arrival_ms
            .total_cmp(&b.arrival_ms)
            .then_with(|| a.request_id.cmp(&b.request_id))
    });

    if let Some(limit) = cfg.max_requests {
        requests.truncate(limit);
    }

    let original_start_ms = requests.first().map(|r| r.arrival_ms);
    let original_end_ms = requests.last().map(|r| r.arrival_ms);

    let scale = if cfg.time_scale.is_finite() && cfg.time_scale > 0.0 {
        cfg.time_scale
    } else {
        bail!("trace.time_scale must be positive, got {}", cfg.time_scale);
    };

    let base_ms = if cfg.normalize_timestamps {
        original_start_ms.unwrap_or(0.0)
    } else {
        0.0
    };

    for req in &mut requests {
        req.arrival_ms = ((req.arrival_ms - base_ms) / scale) + cfg.start_offset_ms;
    }

    let mut summary = TracePlaybackSummary {
        source_path: Some(cfg.path.clone()),
        format: Some("jsonl".into()),
        loaded_requests: requests.len(),
        original_start_ms,
        original_end_ms,
        effective_start_ms: requests.first().map(|r| r.arrival_ms),
        effective_end_ms: requests.last().map(|r| r.arrival_ms),
        time_scale: scale,
        ..TracePlaybackSummary::default()
    };

    for req in &requests {
        *summary.models.entry(req.model.clone()).or_insert(0) += 1;
        *summary
            .regions
            .entry(req.client_region.clone())
            .or_insert(0) += 1;
        if let Some(tier) = &req.sla_tier {
            *summary.sla_tiers.entry(tier.clone()).or_insert(0) += 1;
        }
    }

    Ok((requests, summary))
}

fn resolve_format(requested: TraceFormat) -> TraceFormat {
    match requested {
        TraceFormat::Auto => TraceFormat::Jsonl,
        other => other,
    }
}

fn load_jsonl(
    path: &Path,
    cfg: &TraceSourceConfig,
    default_region: &str,
    default_model: &str,
    prefix_block_tokens: usize,
) -> Result<Vec<TraceRequestConfig>> {
    let file = File::open(path).with_context(|| format!("open jsonl trace {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut requests = Vec::new();

    for (idx, line_res) in reader.lines().enumerate() {
        let line =
            line_res.with_context(|| format!("read line {} of {}", idx + 1, path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)
            .with_context(|| format!("parse jsonl line {} of {}", idx + 1, path.display()))?;
        let req = parse_json_row(
            &val,
            idx + 1,
            cfg,
            default_region,
            default_model,
            prefix_block_tokens,
        )?;
        requests.push(req);
    }

    Ok(requests)
}

fn parse_json_row(
    val: &Value,
    seq: usize,
    cfg: &TraceSourceConfig,
    default_region: &str,
    default_model: &str,
    prefix_block_tokens: usize,
) -> Result<TraceRequestConfig> {
    let arrival = val.get("arrival");
    let ground_truth = val.get("ground_truth");
    let req_obj = val.get("request");
    let replay_obj = req_obj.and_then(|r| r.get("replay"));

    let arrival_ms = val
        .get("timestamp_ms")
        .or_else(|| val.get("request_received_ms"))
        .or_else(|| req_obj.and_then(|r| r.get("request_received_ms")))
        .or_else(|| val.get("arrival_ms"))
        .or_else(|| val.get("timestamp"))
        .with_context(|| format!("trace row {seq}: missing arrival timestamp"))?;
    let arrival_ms = arrival_ms
        .as_f64()
        .filter(|ms| ms.is_finite() && *ms >= 0.0)
        .with_context(|| {
            format!("trace row {seq}: arrival timestamp {arrival_ms} must be a non-negative number")
        })?;

    let input_tokens = json_count(
        arrival
            .and_then(|a| a.get("input_tokens"))
            .or_else(|| replay_obj.and_then(|r| r.get("input_length")))
            .or_else(|| val.get("input_tokens"))
            .or_else(|| val.get("input_length"))
            .or_else(|| val.get("isl")),
        "input token count",
        seq,
    )?
    .unwrap_or(1) as usize;

    let output_tokens = json_count(
        ground_truth
            .and_then(|g| g.get("output_tokens"))
            .or_else(|| req_obj.and_then(|r| r.get("output_tokens")))
            .or_else(|| val.get("output_tokens"))
            .or_else(|| val.get("output_length"))
            .or_else(|| val.get("osl")),
        "output token count",
        seq,
    )?
    .unwrap_or(1) as usize;

    let raw_model = arrival
        .and_then(|a| a.get("model"))
        .or_else(|| req_obj.and_then(|r| r.get("model")))
        .or_else(|| val.get("model"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let model = cfg
        .override_model
        .clone()
        .or(raw_model)
        .unwrap_or_else(|| default_model.to_owned());

    let raw_region = arrival
        .and_then(|a| a.get("region"))
        .or_else(|| val.get("client_region"))
        .or_else(|| val.get("region"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let client_region = cfg
        .override_region
        .clone()
        .or(raw_region)
        .unwrap_or_else(|| default_region.to_owned());

    let request_id = val
        .get("request_id")
        .or_else(|| val.get("id"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("req-{seq}"));

    let tenant_id = arrival
        .and_then(|a| a.get("org_id"))
        .or_else(|| val.get("org_id"))
        .or_else(|| val.get("tenant_id"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| "default".to_owned());

    let app_id = arrival
        .and_then(|a| a.get("app_id"))
        .or_else(|| val.get("app_id"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    let sla_tier = arrival
        .and_then(|a| a.get("sla_tier"))
        .or_else(|| val.get("sla_tier"))
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);

    let max_tokens = json_count(
        arrival
            .and_then(|a| a.get("max_tokens"))
            .or_else(|| val.get("max_tokens")),
        "max_tokens",
        seq,
    )?;

    let stream = arrival
        .and_then(|a| a.get("stream"))
        .or_else(|| val.get("stream"))
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let session_id = val
        .get("session_id")
        .or_else(|| arrival.and_then(|a| a.get("session_id")))
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);

    let has_session = arrival
        .and_then(|a| a.get("has_session"))
        .or_else(|| val.get("has_session"))
        .and_then(Value::as_bool)
        .unwrap_or_else(|| session_id.is_some());

    let prefix_reuse = arrival
        .and_then(|a| a.get("prefix_reuse"))
        .or_else(|| val.get("prefix_reuse"))
        .and_then(Value::as_f64);

    let prefix_hashes = replay_obj
        .and_then(|r| r.get("input_sequence_hashes"))
        .or_else(|| val.get("input_sequence_hashes"))
        .or_else(|| val.get("prefix_hashes"))
        .or_else(|| val.get("hash_ids"))
        .map(|v| parse_json_u64_list(v, seq))
        .transpose()?
        .unwrap_or_default();

    let trace_block_size = json_count(
        replay_obj
            .and_then(|r| r.get("trace_block_size"))
            .or_else(|| val.get("trace_block_size"))
            .or_else(|| val.get("prefix_block_tokens")),
        "trace block size",
        seq,
    )?
    .map(|v| v as usize)
    .filter(|&v| v > 0)
    .or_else(|| {
        (!prefix_hashes.is_empty())
            .then_some(cfg.prefix_block_tokens.unwrap_or(prefix_block_tokens))
    });

    let request_params = arrival
        .and_then(|a| a.get("request_params"))
        .or_else(|| val.get("request_params"))
        .and_then(Value::as_object)
        .map(|obj| {
            obj.iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect::<BTreeMap<_, _>>()
        })
        .or_else(|| {
            val.get("request_params_json")
                .and_then(Value::as_str)
                .and_then(parse_request_params)
        })
        .unwrap_or_default();

    Ok(TraceRequestConfig {
        request_id,
        arrival_ms,
        model,
        input_tokens: input_tokens.max(1),
        output_tokens: output_tokens.max(1),
        client_region,
        stream_id: app_id
            .clone()
            .unwrap_or_else(|| cfg.default_stream_id.clone()),
        tenant_id,
        credential_id: val
            .get("credential_id")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned),
        app_id,
        sla_tier,
        max_tokens,
        stream,
        has_session,
        session_id,
        prefix_reuse,
        prefix_hashes,
        trace_block_size,
        request_params,
    })
}

fn parse_request_params(raw: &str) -> Option<BTreeMap<String, Value>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "{}" {
        return None;
    }
    serde_json::from_str::<BTreeMap<String, Value>>(trimmed).ok()
}

/// A non-negative integer count; integral floats such as `256.0` are accepted.
fn json_count(val: Option<&Value>, field: &str, seq: usize) -> Result<Option<u64>> {
    let Some(val) = val else {
        return Ok(None);
    };
    if val.is_null() {
        return Ok(None);
    }
    if let Some(n) = val.as_u64() {
        return Ok(Some(n));
    }
    match val.as_f64() {
        Some(f) if f >= 0.0 && f.fract() == 0.0 && f <= u64::MAX as f64 => Ok(Some(f as u64)),
        _ => bail!("trace row {seq}: {field} {val} must be a non-negative integer"),
    }
}

/// Parse a list written as a string, such as `"[1, 2, 3]"` or `"1 2 3"`.
fn parse_u64_list_str(raw: &str, seq: usize) -> Result<Vec<u64>> {
    raw.split(|c: char| c == ',' || c == '[' || c == ']' || c.is_whitespace())
        .filter(|tok| !tok.is_empty())
        .map(|tok| {
            tok.parse::<u64>().with_context(|| {
                format!("trace row {seq}: hash {tok:?} must be a non-negative integer")
            })
        })
        .collect()
}

fn parse_json_u64_list(val: &Value, seq: usize) -> Result<Vec<u64>> {
    if let Some(arr) = val.as_array() {
        arr.iter()
            .map(|v| match v.as_str() {
                Some(s) => s.parse::<u64>().with_context(|| {
                    format!("trace row {seq}: hash {s:?} must be a non-negative integer")
                }),
                None => json_count(Some(v), "hash", seq)?
                    .with_context(|| format!("trace row {seq}: hash list contains null")),
            })
            .collect()
    } else if let Some(s) = val.as_str() {
        parse_u64_list_str(s, seq)
    } else if val.is_null() {
        Ok(Vec::new())
    } else {
        bail!("trace row {seq}: hash list {val} must be an array or string")
    }
}
