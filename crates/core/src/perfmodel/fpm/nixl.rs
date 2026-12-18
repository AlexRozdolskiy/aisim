// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0

//! Observable NIXL handshake fields for a selected grouped prefill or decode deployment.
//! Modified from the vLLM NIXL worker and metadata checks. Source revisions:
//! <https://github.com/vllm-project/vllm/tree/db9527a46873454610df6dbedf79a36d6bf1a7f6>
//! <https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be>
//! <https://github.com/vllm-project/vllm/tree/4ba787ec9959e566d3b587a796dff07673324da5>
//! See THIRD_PARTY_NOTICES.md for upstream paths and the Apache-2.0 license.

mod backend_names;
mod heads;
mod layout;
mod registry;
mod roster;
mod transfer_widths;

use std::collections::{BTreeMap, BTreeSet};

use heads::{Decoder, HeadGeometry, UniformAttention};
use layout::Layouts;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{FpmCacheGroup, FpmCacheKind, FpmRuntimeMemoryConfig};
use crate::AicError;

const FINALIZATION: &str = "aisimulate-onboarding-finalization/v1";
const PROBE_FAMILY: &str = "aisimulate-onboarding-runtime-probe/";
const UNIFORM_SPEC: &str = "vllm.v1.kv_cache_interface.UniformTypeKVCacheSpecs";

#[derive(Clone, Copy, PartialEq, Eq)]
enum BackendNameRule {
    Unspecified,
    DistinctClasses,
    DistinctNames,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum BackendNameSource {
    Declared,
    StaticContext,
}

fn physical_observation(entry: &Value) -> bool {
    matches!(
        entry["source"].as_str(),
        Some("runtime_observations" | "vllm_initialized_cache")
    )
}

// The v1 settings writer saved physical names alongside these two filtered
// configuration sections, without an outer source label or worker coordinates.
fn v1_backend_settings(entry: &Value) -> bool {
    entry["runtime_settings"]
        .as_object()
        .is_some_and(|settings| {
            settings.iter().all(|(section, values)| {
                let keys: &[&str] = match section.as_str() {
                    "model_config" => &["model", "dtype"],
                    "cache_config" => &["cache_dtype"],
                    _ => return false,
                };
                values
                    .as_object()
                    .is_some_and(|v| v.keys().all(|k| keys.contains(&k.as_str())))
            })
        })
}

fn conflict(field: &str) -> AicError {
    AicError::InvalidEngineConfig(format!(
        "grouped {field} conflicts with observed runtime settings"
    ))
}

fn known(value: &str) -> bool {
    !value.trim().is_empty() && !value.eq_ignore_ascii_case("unknown")
}

fn collector_version(row: &Value, formal_source: bool) -> Option<&str> {
    let observer = row["schema_name"] == "aisimulate_fpm_runtime_memory"
        && row["schema_version"].as_u64() == Some(1);
    row["backend_version"]
        .as_str()
        .filter(|v| (formal_source || observer) && known(v))
}

fn bracketed_note(text: &str) -> bool {
    let Some((label, rest)) = text.strip_prefix('[').and_then(|s| s.split_once(']')) else {
        return false;
    };
    // The first unquoted word distinguishes a label such as "on-call, GPU 0" from
    // an array starting with a JSON value. A date or build identifier is a whole word.
    let first = label
        .trim_start()
        .split(|c: char| c == ',' || c.is_whitespace())
        .next()
        .unwrap_or_default();
    let (mantissa, exponent) = first.split_once(['e', 'E']).unwrap_or((first, ""));
    let numeric = mantissa.bytes().any(|c| c.is_ascii_digit())
        && mantissa.parse::<f64>().is_ok()
        && exponent
            .strip_prefix(['+', '-'])
            .unwrap_or(exponent)
            .bytes()
            .all(|c| c.is_ascii_digit());
    !first.is_empty()
        && !numeric
        && !first.starts_with(['"', '[', '{', '}'])
        && !matches!(first, "NaN" | "Infinity" | "-Infinity")
        && !label.contains(['\r', '\n'])
        && label.chars().any(char::is_alphanumeric)
        && serde_json::from_str::<serde::de::IgnoredAny>(first).is_err()
        && (rest.is_empty() || rest.starts_with(char::is_whitespace))
}

/// Parse saved JSON before a duplicate member can overwrite earlier evidence.
pub(crate) fn parse_observation_json(text: &str) -> Result<Value, serde_json::Error> {
    // Use the same recursively duplicate-checking visitor as ForwardPassPerfModelConfig.
    let value: serde_yaml::Value = serde_json::from_str(text)?;
    Value::deserialize(value).map_err(serde::de::Error::custom)
}

fn parse_provenance(provenance: Option<&str>) -> Result<Option<Value>, AicError> {
    let text = provenance.unwrap_or_default();
    let json = text
        .trim_start_matches([' ', '\t', '\r', '\n'])
        .strip_prefix('\u{feff}')
        .unwrap_or(text);
    match parse_observation_json(json) {
        Ok(Value::Array(_)) => Err(AicError::InvalidEngineConfig(
            "structured runtime memory provenance must be an object".into(),
        )),
        Ok(value) => Ok(Some(value)),
        Err(error) => {
            let start = text.trim_start_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
            if !start.starts_with(['{', '[']) || bracketed_note(start) {
                return Ok(None);
            }
            Err(AicError::InvalidEngineConfig(format!(
                "invalid structured runtime memory provenance: {error}"
            )))
        }
    }
}

/// Match the importer’s Kubernetes mount and revision-bound Hugging Face snapshot aliases.
fn matches_launched_model(actual: &str, public: &str, launch: &Value) -> bool {
    use std::path::{Component, Path};

    if let Some(cache) = launch
        .pointer("/deployment/model_cache")
        .and_then(Value::as_str)
        && !cache.is_empty()
    {
        let parts: Vec<_> = cache.split(':').collect();
        if launch
            .pointer("/deployment/executor")
            .and_then(Value::as_str)
            != Some("kubernetes")
            || parts[0].is_empty()
        {
            return false;
        }
        match parts.as_slice() {
            [_] | [_, ""] | [_, "", ""] => {}
            [_, mount, subpath] if !mount.is_empty() && !subpath.is_empty() => {
                let relative = Path::new(subpath);
                return !relative.is_absolute()
                    && !relative.components().any(|c| c == Component::ParentDir)
                    && Path::new(actual) == Path::new(mount).join(relative);
            }
            _ => return false,
        }
    }
    if actual == public {
        return true;
    }
    let Some(revision) = launch
        .pointer("/identity/model_revision")
        .and_then(Value::as_str)
    else {
        return false;
    };
    let valid_name = |s: &str| {
        s.as_bytes().first().is_some_and(u8::is_ascii_alphanumeric)
            && s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
    };
    let path = Path::new(actual);
    let repo = format!("models--{}", public.replace('/', "--"));
    public.split('/').count() <= 2
        && public.split('/').all(valid_name)
        && !public.contains("--")
        && !public.contains("..")
        && revision.len() == 40
        && revision.bytes().all(|c| c.is_ascii_hexdigit())
        && path.is_absolute()
        && !path.components().any(|c| c == Component::ParentDir)
        && path.ends_with(Path::new(&repo).join("snapshots").join(revision))
}

fn record(slot: &mut Option<String>, value: Option<&str>, field: &str) -> Result<(), AicError> {
    if let Some(value) = value.filter(|s| known(s)) {
        if slot.as_deref().is_some_and(|other| other != value) {
            return Err(conflict(field));
        }
        if slot.is_none() {
            *slot = Some(value.to_owned());
        }
    }
    Ok(())
}

fn merge_observed<T: Copy + Eq>(
    stored: &mut Option<T>,
    value: Option<T>,
    field: &str,
) -> Result<(), AicError> {
    if let Some(value) = value {
        if stored.is_some_and(|s| s != value) {
            return Err(conflict(field));
        }
        *stored = Some(value);
    }
    Ok(())
}

fn positive(value: &Value) -> Option<u64> {
    value.as_u64().filter(|&n| n > 0)
}

fn mamba_element_bytes(dtype: &Value) -> Option<u64> {
    match dtype.as_str()? {
        "torch.float32" => Some(4),
        "torch.float16" | "torch.bfloat16" => Some(2),
        _ => None,
    }
}

pub(crate) fn canonical_cache_dtype(dtype: &str) -> Option<String> {
    let name = FpmRuntimeMemoryConfig::normalize_model_dtype(dtype)?;
    Some(match name.as_str() {
        "fp8_e4m3" | "fp8_e4m3fn" => "fp8".into(),
        _ => name,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum TransferMode {
    Pull,
    Push,
}

impl TransferMode {
    fn configured(config: &Value) -> Option<Self> {
        let transfer = &config["kv_transfer_config"];
        // An explicitly configured external module overrides vLLM's connector registry.
        if !matches!(
            transfer["kv_connector_module_path"].as_str(),
            None | Some(
                "vllm.distributed.kv_transfer.kv_connector.v1.nixl"
                    | "vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector"
            )
        ) {
            return None;
        }
        match transfer["kv_connector"].as_str()? {
            "NixlConnector" | "NixlPullConnector" => Some(Self::Pull),
            "NixlPushConnector" => Some(Self::Push),
            _ => None,
        }
    }
}

#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub(crate) struct TransferMetadata {
    #[serde(skip_serializing_if = "Option::is_none")]
    transfer_mode: Option<TransferMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    enforce_handshake_compat: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    num_hidden_layers: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speculative: Option<bool>,
    // The model reports global KV heads. A cache spec or a view describes one layer on one TP rank.
    #[serde(default, skip_serializing_if = "HeadGeometry::is_empty")]
    model_heads: HeadGeometry,
    #[serde(skip_serializing_if = "Option::is_none")]
    possible_model_kv_heads: Option<BTreeSet<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    possible_model_layers: Option<BTreeSet<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    possible_head_sizes: Option<BTreeSet<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    uniform_attention: Option<UniformAttention>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    layer_heads: BTreeMap<String, HeadGeometry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    registered_layers: Option<BTreeSet<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nemotron_attention_layers: Option<Vec<usize>>,
    // A compact writer can retain the top-level override without the checkpoint architecture.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    hybrid_attention_positions: BTreeSet<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nemotron_state_regions: Option<layout::LayerRegions>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    configured_state_layers: BTreeSet<Vec<usize>>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    measured_state_layers: BTreeSet<usize>,
}

impl TransferMetadata {
    fn configured(
        config: &Value,
        use_mla: Option<bool>,
        architecture: Option<&str>,
        source: &Value,
    ) -> Result<Self, AicError> {
        let model = &config["model_config"];
        let resolved = &model["model_arch_config"];
        let release = source
            .pointer("/runtime/version")
            .and_then(Value::as_str)
            .or_else(|| {
                (source["source"] == "vllm_initialized_cache")
                    .then(|| source["backend_version"].as_str())
                    .flatten()
            });
        let checkpoint = heads::checkpoint(model, source, release).transpose()?;
        let top = heads::HfConfig::observed(model, checkpoint.as_ref());
        let names = resolved
            .get("architectures")
            .or_else(|| top.fields.get("architectures"));
        let model_impl = model["model_impl"].as_str().unwrap_or("auto");
        let native = matches!(model_impl, "auto" | "vllm");
        let registered = names
            .filter(|_| native)
            .and_then(Value::as_array)
            .and_then(|names| {
                registry::select(
                    names.iter().map(Value::as_str),
                    release,
                    model_impl == "vllm",
                    top.may_load_dynamic_model(model),
                )
            });
        let decoder = if native && names.is_none_or(Value::is_null) {
            Decoder::inferred(top.fields, architecture)
        } else {
            registered.and_then(registry::Registration::decoder)
        };
        top.validate_text_config(model)?;
        let text = top.text_config(
            model,
            source["launch"]["model_config"].is_object(),
            registered,
        );
        let family = resolved["model_type"]
            .as_str()
            .or_else(|| top.model_type(model))
            .or_else(|| decoder.map(Decoder::family));
        let (configured_heads, configured_layers) =
            text.model_geometry(family, use_mla, resolved, top);
        let rw_converter = matches!(family, Some("falcon" | "RefinedWeb" | "RefinedWebModel"))
            && top.fields["is_heterogeneous"] != true
            && text.fields["is_heterogeneous"] != true;
        let mut facts = Self {
            transfer_mode: TransferMode::configured(config),
            // vLLM tests the JSON option directly in Python's `if enforce_compat_hash`.
            enforce_handshake_compat: config
                .pointer("/kv_transfer_config/kv_connector_extra_config/enforce_handshake_compat")
                .map(|value| match value {
                    Value::Null => false,
                    Value::Bool(value) => *value,
                    Value::Number(number) => number.as_f64() != Some(0.0),
                    Value::String(value) => !value.is_empty(),
                    Value::Array(value) => !value.is_empty(),
                    Value::Object(value) => !value.is_empty(),
                }),
            num_hidden_layers: resolved["total_num_hidden_layers"]
                .as_u64()
                .or(configured_layers)
                .or_else(|| {
                    let pattern = heads::hybrid_pattern(top.fields)?;
                    (family.is_none()
                        && architecture.is_none()
                        && top.fields["num_hidden_layers"].as_u64() == Some(pattern.len() as u64))
                    .then_some(pattern.len() as u64)
                }),
            speculative: config["speculative_config"].is_object().then_some(true),
            possible_model_kv_heads: (rw_converter && configured_heads.num_kv_heads.is_none())
                .then(|| text.rw_candidates(&model["hf_overrides"], "num_kv_heads", "n_head_kv"))
                .flatten(),
            possible_model_layers: (rw_converter && configured_layers.is_none())
                .then(|| text.rw_candidates(&model["hf_overrides"], "num_hidden_layers", "n_layer"))
                .flatten(),
            possible_head_sizes: (rw_converter
                && use_mla != Some(true)
                && configured_heads.head_size.is_none())
            .then(|| {
                let hidden = positive(&text.fields["hidden_size"])?;
                let heads =
                    text.rw_candidates(&model["hf_overrides"], "num_attention_heads", "n_head")?;
                Some(heads.into_iter().map(|n| hidden / n).collect())
            })
            .flatten(),
            model_heads: HeadGeometry {
                num_kv_heads: resolved["total_num_kv_heads"]
                    .as_u64()
                    .or(configured_heads.num_kv_heads),
                head_size: resolved["head_size"]
                    .as_u64()
                    .or(configured_heads.head_size),
                ..Default::default()
            },
            ..Self::default()
        };
        if use_mla != Some(true) {
            let ordered = names.is_some_and(Value::is_array);
            facts.uniform_attention =
                decoder.and_then(|d| d.physical_heads(top, text, ordered, &model["hf_overrides"]));
        }
        // NemotronHModel constructs its layers from the top-level HF pattern. A nested text
        // config and the separate hidden-layer count do not select its attention mixers.
        let top = top.fields;
        let top_family = top["model_type"].as_str();
        let explicit =
            registered.and_then(registry::Registration::decoder) == Some(Decoder::NemotronH);
        if native
            && (explicit
                || top_family.is_none_or(|name| name == "nemotron_h")
                    && (decoder == Some(Decoder::NemotronH)
                        || (names.is_none() && decoder.is_none())))
            && let Some(pattern) = heads::hybrid_pattern(top)
        {
            let positions = pattern
                .match_indices('*')
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            let states: Vec<_> = pattern.match_indices('M').map(|(i, _)| i).collect();
            facts.nemotron_state_regions = Some(layout::LayerRegions::new(
                states.iter().copied().collect(),
                positions.first().copied(),
            ));
            facts.configured_state_layers.insert(states);
            if top_family == Some("nemotron_h") || names.is_some() {
                facts.nemotron_attention_layers = Some(positions);
            } else {
                facts.hybrid_attention_positions.insert(positions);
            }
        }
        Ok(facts)
    }

    fn possible_mismatch(
        &self,
        other: &Self,
        check_head_size: bool,
    ) -> Option<(&'static str, String, String)> {
        let fields = |m: &Self| {
            [
                (
                    "num_kv_heads",
                    m.model_heads.num_kv_heads,
                    m.possible_model_kv_heads.clone(),
                ),
                (
                    "num_hidden_layers",
                    m.num_hidden_layers,
                    m.possible_model_layers.clone(),
                ),
                (
                    "head_size",
                    m.model_heads.head_size,
                    m.possible_head_sizes.clone(),
                ),
            ]
        };
        fields(self)
            .into_iter()
            .zip(fields(other))
            .find_map(|((name, a, left), (_, b, right))| {
                if (left.is_none() && right.is_none()) || (name == "head_size" && !check_head_size)
                {
                    return None;
                }
                let left = a.map(|n| BTreeSet::from([n])).or(left)?;
                let right = b.map(|n| BTreeSet::from([n])).or(right)?;
                left.is_disjoint(&right)
                    .then(|| (name, format!("{left:?}"), format!("{right:?}")))
            })
    }

    fn merge(&mut self, other: &Self) -> Result<(), AicError> {
        merge_observed(
            &mut self.enforce_handshake_compat,
            other.enforce_handshake_compat,
            "enforce_handshake_compat",
        )?;
        merge_observed(
            &mut self.transfer_mode,
            other.transfer_mode,
            "transfer_mode",
        )?;
        merge_observed(
            &mut self.num_hidden_layers,
            other.num_hidden_layers,
            "num_hidden_layers",
        )?;
        merge_observed(
            &mut self.speculative,
            other.speculative,
            "speculative_config",
        )?;
        self.model_heads.merge(&other.model_heads)?;
        for (options, other, exact, name) in [
            (
                &mut self.possible_model_kv_heads,
                &other.possible_model_kv_heads,
                self.model_heads.num_kv_heads,
                "num_kv_heads",
            ),
            (
                &mut self.possible_model_layers,
                &other.possible_model_layers,
                self.num_hidden_layers,
                "num_hidden_layers",
            ),
            (
                &mut self.possible_head_sizes,
                &other.possible_head_sizes,
                self.model_heads.head_size,
                "head_size",
            ),
        ] {
            if let Some(other) = other {
                options
                    .get_or_insert_with(|| other.clone())
                    .retain(|n| other.contains(n));
            }
            if options.as_ref().is_some_and(|values| {
                values.is_empty() || exact.is_some_and(|n| !values.contains(&n))
            }) {
                return Err(conflict(name));
            }
        }
        if let Some(attention) = &other.uniform_attention {
            let saved = self
                .uniform_attention
                .get_or_insert_with(|| attention.clone());
            record(
                &mut saved.architecture,
                attention.architecture.as_deref(),
                "attention architecture",
            )?;
            merge_observed(
                &mut saved.divided_head_size,
                attention.divided_head_size,
                "head_size",
            )?;
            saved.heads.merge(&attention.heads)?;
            saved.ordered_architecture |= attention.ordered_architecture;
            saved.query_head_candidates |= attention.query_head_candidates;
            if let Some(other) = &attention.query_heads {
                let counts = saved.query_heads.get_or_insert_with(|| other.clone());
                counts.retain(|n| other.contains(n));
                if counts.is_empty() {
                    return Err(conflict("query heads"));
                }
            }
        }
        if let Some(names) = &other.registered_layers
            && self.registered_layers.get_or_insert_with(|| names.clone()) != names
        {
            return Err(conflict("cache region names"));
        }
        self.hybrid_attention_positions
            .extend(other.hybrid_attention_positions.iter().cloned());
        self.configured_state_layers
            .extend(other.configured_state_layers.iter().cloned());
        self.measured_state_layers
            .extend(&other.measured_state_layers);
        if let Some(other) = &other.nemotron_state_regions {
            self.nemotron_state_regions
                .get_or_insert_with(|| other.clone())
                .merge(other);
        }
        if let Some(layers) = &other.nemotron_attention_layers
            && self
                .nemotron_attention_layers
                .get_or_insert_with(|| layers.clone())
                != layers
        {
            return Err(conflict("attention layer positions"));
        }
        for (name, heads) in &other.layer_heads {
            self.layer_heads
                .entry(name.clone())
                .or_default()
                .merge(heads)?;
        }
        Ok(())
    }
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum FirstBackendConstraint {
    Exact(BTreeSet<String>),
    Folded(BTreeSet<String>),
}

#[derive(Default, Clone, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub(crate) struct Worker {
    #[serde(flatten)]
    metadata: TransferMetadata,
    #[serde(skip_serializing_if = "Option::is_none")]
    transfer_widths: Option<transfer_widths::Evidence>,
    // A missing entry keeps the group index without asserting its membership.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    group_layers: BTreeSet<Vec<Option<BTreeSet<String>>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    packed_mla_members: Option<BTreeMap<String, (u64, u64)>>,
    // The earlier PP1 compact projection saved the group count without the full GPU page geometry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    packed_mla_group_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    gpu_mla_pages: Option<layout::MlaPages>,
    tp_rank: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dp_rank: Option<u64>,
    phase: Option<String>,
    // The old compact format lowercased these names. Keep them for configured backend selectors.
    backends: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    recorded_backend_sets: BTreeSet<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    backend_class_count: Option<backend_names::ClassCount>,
    #[serde(skip_serializing_if = "Option::is_none")]
    backend_class_groups: Option<backend_names::ClassGroups>,
    #[serde(skip_serializing_if = "Option::is_none")]
    backend_selected_names: Option<backend_names::SelectedNames>,
    // Concrete 0.31 wires when physical groups limit which declared names can repeat.
    #[serde(skip)]
    declared_class_wires: Option<std::sync::Arc<[String]>>,
    // An external worker may directly declare its selected NIXL backend names.
    // The standard observer reports physical cache groups and can omit cacheless layers.
    #[serde(skip_serializing_if = "Option::is_none")]
    backend_name_source: Option<BackendNameSource>,
    #[serde(skip)]
    first_backend_names: Option<BTreeSet<String>>,
    // A supplemental capture can constrain the first name of a placed slot.
    #[serde(skip)]
    bound_first_backends: Option<FirstBackendConstraint>,
    // Supplemental packed-wire evidence stays separate from the slot's inventory.
    #[serde(skip)]
    bound_packed_backends: Vec<std::sync::Arc<Worker>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    runtime_version: Option<String>,
    // A repeated worker can narrow the possible first backend without changing its recorded packed hash.
    #[serde(skip)]
    packed_backends: Option<Vec<String>>,
    // Older summaries can omit the phase boundaries between several workers' backend lists.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    unphased_backend_sets: BTreeSet<Vec<String>>,
    // An old anonymous projection can contain only the union, with the worker boundaries lost.
    #[serde(skip)]
    unphased_backend_union: bool,
    kv_cache_layout: Option<Layouts>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gpu_cache_layout: Option<Layouts>,
    host_buffer: Option<bool>,
    use_mla: Option<bool>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    single_head_mla: bool,
    permit_permute: Option<bool>,
    requires_hma: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    requires_gpu_buffer: bool,
}

impl Worker {
    fn names(value: &Value) -> Vec<String> {
        let values = value
            .as_array()
            .map_or(std::slice::from_ref(value), Vec::as_slice);
        let mut names = Vec::new();
        for value in values {
            let Some(name) = value
                .as_str()
                .filter(|s| known(s) && !s.eq_ignore_ascii_case("auto"))
            else {
                return Vec::new();
            };
            names.push(name.to_owned());
        }
        names.sort_unstable();
        names.dedup();
        names
    }

    fn with_backend_sets(sets: BTreeSet<Vec<String>>, unphased: bool) -> Self {
        let first: BTreeSet<_> = sets.iter().flatten().cloned().collect();
        let backends: Vec<_> = backend_names::folded(first.iter());
        let unphased_backend_sets = if unphased && first.len() > 1 {
            sets.iter()
                .map(|s| backend_names::folded(s.iter()))
                .collect()
        } else {
            BTreeSet::new()
        };
        Self {
            backends,
            recorded_backend_sets: sets,
            first_backend_names: (!first.is_empty()).then_some(first),
            unphased_backend_sets,
            ..Default::default()
        }
    }

    fn with_backends(value: &Value) -> Self {
        let names = Self::names(value);
        if names.is_empty() {
            Self::default()
        } else {
            Self::with_backend_sets(BTreeSet::from([names]), false)
        }
    }

    fn observed(rank: &Value, architecture: Option<&str>) -> Result<Self, AicError> {
        Self::observed_with_version(rank, architecture, rank["runtime"]["version"].as_str())
    }

    fn observed_with_version(
        rank: &Value,
        architecture: Option<&str>,
        writer_version: Option<&str>,
    ) -> Result<Self, AicError> {
        let config = &rank["resolved_config"];
        let groups = rank.pointer("/cache/groups").and_then(Value::as_array);
        // Only an entirely identified ordinary attention stack establishes non-MLA operation.
        let mut ordinary = None;
        let mut hybrid = false;
        let mut mamba = false;
        let mut group_layers = Vec::new();
        if let Some(groups) = groups {
            for (index, group) in groups.iter().enumerate() {
                let layers = group
                    .get("layer_names")
                    .map(BTreeSet::<String>::deserialize)
                    .transpose()
                    .map_err(|_| {
                        AicError::InvalidEngineConfig(format!(
                            "cache group {index} layer_names must be an array of strings"
                        ))
                    })?;
                group_layers.push(layers);
                layout::check_layer_specs(group)?;
                mamba |= Self::contains_spec(group, "vllm.v1.kv_cache_interface.MambaSpec");
                hybrid |= group["kind"] == "state" || group["sliding_window"].as_u64().is_some();
                if group["kind"] == "attention" {
                    let mut layers = layout::decoder_layers(group).peekable();
                    let standard = layers.peek().is_some() && layers.all(|(_, ordinary)| ordinary);
                    ordinary = Some(ordinary.unwrap_or(true) && standard);
                }
            }
        }
        let permute = config
            .pointer("/kv_transfer_config/enable_permute_local_kv")
            .and_then(Value::as_bool);
        let host = config
            .pointer("/kv_transfer_config/kv_buffer_device")
            .and_then(Value::as_str)
            .filter(|device| known(device))
            .map(|device| device == "cpu");
        let raw_groups = rank["raw_cache_config"]["groups"].as_array();
        let mla_groups = layout::mla_groups(groups, raw_groups);
        let use_mla = config
            .pointer("/model_config/use_mla")
            .and_then(Value::as_bool)
            .or_else(|| (ordinary == Some(true)).then_some(false))
            .or_else(|| {
                (mla_groups
                    && groups.is_some_and(|groups| {
                        groups.iter().all(layout::records_one_head)
                            || raw_groups.is_some_and(|raw| {
                                raw.len() == groups.len()
                                    && raw.iter().all(layout::records_one_head)
                            })
                    }))
                .then_some(true)
            });
        let single_head_mla = mla_groups && use_mla == Some(true);
        let mut metadata = TransferMetadata::configured(config, use_mla, architecture, rank)?;
        // An ordinary cache spec identifies the layer even if its view shares a NIXL region.
        if metadata.nemotron_attention_layers.is_some()
            || !metadata.hybrid_attention_positions.is_empty()
        {
            for group in groups
                .into_iter()
                .flatten()
                .filter(|g| g["kind"] == "attention")
            {
                for (name, ordinary) in layout::decoder_layers(group) {
                    if ordinary
                        && name.starts_with("model.layers.")
                        && name.ends_with(".mixer.attn")
                    {
                        metadata.layer_heads.entry(name.to_owned()).or_default();
                    }
                }
            }
        }
        let block_first = layout::block_first_probe(writer_version);
        metadata.registered_layers = layout::registered_layers(rank, block_first);
        if let Some(regions) = groups.and_then(|g| {
            layout::nemotron_state_regions(
                rank,
                block_first,
                g,
                host != Some(false),
                metadata.registered_layers.as_ref(),
                &mut metadata.measured_state_layers,
            )
        }) {
            metadata
                .nemotron_state_regions
                .get_or_insert_with(|| regions.clone())
                .merge(&regions);
        }

        let physical = if groups.is_some() {
            layout::from_strides(rank, &mut metadata.layer_heads, block_first)?
        } else {
            None
        };
        let named = Self::named_layout(rank)?;
        if let (Some(name), Some(possible)) = (&named, &physical)
            && !possible.names().contains(&name.names()[0])
        {
            return Err(conflict("kv_cache_layout"));
        }
        let layout = named.or(physical);
        let mut worker = Self {
            metadata,
            tp_rank: rank["tp_rank"].as_u64(),
            dp_rank: rank["dp_rank"].as_u64(),
            phase: rank["phase"].as_str().map(str::to_owned),
            gpu_cache_layout: layout,
            group_layers: group_layers
                .iter()
                .any(Option::is_some)
                .then_some(group_layers)
                .into_iter()
                .collect(),
            host_buffer: host,
            use_mla,
            single_head_mla,
            permit_permute: permute,
            requires_gpu_buffer: groups.is_some_and(|groups| {
                groups.iter().any(|g| {
                    Self::contains_spec(g, "vllm.v1.kv_cache_interface.CircularBufferSpec")
                })
            }),
            // Mamba requires HMA. A runtime that initialized hybrid groups with HMA enabled also
            // establishes the requirement for that capture.
            requires_hma: mamba
                || (hybrid
                    && config
                        .pointer("/scheduler_config/disable_hybrid_kv_cache_manager")
                        .and_then(Value::as_bool)
                        == Some(false)),
            ..Self::with_backends(
                rank.get("attention_backend")
                    .filter(|name| !name.is_null())
                    .unwrap_or(&rank["cache"]["attention_backends"]),
            )
        };
        worker.kv_cache_layout = worker.registration_layout();
        if worker.is_bare_backend_list() {
            // Earlier projections used this field for declarations and unphased summaries alike.
            worker.unphased_backend_sets.insert(worker.backends.clone());
        }
        Ok(worker)
    }

    fn registration_layout(&self) -> Option<Layouts> {
        let layout = self.gpu_cache_layout.clone()?;
        if self.host_buffer == Some(false) || self.use_mla == Some(true) {
            return Some(layout);
        }
        let permute = if (self.use_mla.is_none() || self.host_buffer.is_none())
            && self.permit_permute == Some(true)
        {
            None
        } else {
            self.permit_permute
        };
        layout.host(permute)
    }

    fn check_registration_buffer(&self) -> Result<(), AicError> {
        if self.requires_gpu_buffer && self.host_buffer == Some(true) {
            return Err(conflict("CSA-linear NIXL host buffer"));
        }
        Ok(())
    }

    fn constrain_registration_layout(&mut self) -> Result<(), AicError> {
        self.check_registration_buffer()?;
        if let Some(derived) = self.registration_layout() {
            self.kv_cache_layout = Some(match &self.kv_cache_layout {
                Some(recorded) => recorded.intersect(&derived)?,
                None => derived,
            });
        }
        Ok(())
    }

    fn is_bare_backend_list(&self) -> bool {
        self.first_backend_names
            .as_ref()
            .map_or(self.backends.len(), BTreeSet::len)
            > 1
            && self.phase.is_none()
            && self.tp_rank.is_none()
            && self
                == &Self {
                    group_layers: self.group_layers.clone(),
                    backends: self.backends.clone(),
                    recorded_backend_sets: self.recorded_backend_sets.clone(),
                    backend_class_count: self.backend_class_count,
                    backend_class_groups: self.backend_class_groups,
                    backend_selected_names: self.backend_selected_names,
                    backend_name_source: self.backend_name_source,
                    first_backend_names: self.first_backend_names.clone(),
                    ..Self::default()
                }
    }

    fn named_layout(rank: &Value) -> Result<Option<Layouts>, AicError> {
        let mut named = None;
        for path in [
            "/cache/kv_cache_layout",
            "/raw_cache_config/kv_cache_layout",
            "/resolved_config/cache_config/kv_cache_layout",
        ] {
            if let Some(value) = rank.pointer(path).filter(|v| !v.is_null()) {
                let name = match value.as_str() {
                    Some("NHD") => Layouts::named("LBNHC"),
                    Some("HND") => Layouts::named("LBHNC"),
                    Some(name) => Layouts::named(name),
                    None => None,
                }
                .ok_or_else(|| conflict("kv_cache_layout"))?;
                if named.as_ref().is_some_and(|other| other != &name) {
                    return Err(conflict("kv_cache_layout"));
                }
                named = Some(name);
            }
        }
        Ok(named)
    }

    fn contains_spec(spec: &Value, wanted: &str) -> bool {
        match spec["spec_type"].as_str() {
            Some(name) if name == wanted => true,
            Some(UNIFORM_SPEC) => spec["layer_specs"]
                .as_object()
                .is_some_and(|layers| layers.values().any(|s| Self::contains_spec(s, wanted))),
            _ => false,
        }
    }

    fn observed_tp_rank(&self, width: u64) -> Option<u64> {
        self.tp_rank
            .or((width == 1).then_some(0))
            .filter(|&rank| rank < width)
    }

    fn observed_tp_route(&self, width: u64, ranks_per_route: u64) -> Option<u64> {
        self.observed_tp_rank(width)
            .map(|rank| rank / ranks_per_route)
            .or((self.tp_rank.is_none() && width == ranks_per_route).then_some(0))
    }

    fn coordinate(&self, single_dp: bool) -> Option<(bool, u64, u64)> {
        let decode = match self.phase.as_deref()? {
            "prefill" => false,
            "decode" => true,
            _ => return None,
        };
        Some((
            decode,
            self.dp_rank.or(single_dp.then_some(0))?,
            self.tp_rank?,
        ))
    }

    fn combine_backend_names(&mut self, other: &Self) -> Result<(), AicError> {
        // The directly selected names take precedence over a cache group's display
        // names. Bind their class counts after collecting all cells for this worker.
        let declared = |w: &Self| w.backend_name_source == Some(BackendNameSource::Declared);
        let selected = if declared(self) { &*self } else { other };
        if declared(self) != declared(other) && selected.recorded_backend_sets.len() == 1 {
            if declared(other) {
                self.recorded_backend_sets
                    .clone_from(&other.recorded_backend_sets);
                self.backends.clone_from(&other.backends);
                self.first_backend_names
                    .clone_from(&other.first_backend_names);
                self.backend_name_source = other.backend_name_source;
                self.backend_class_count = other.backend_class_count;
                self.backend_class_groups = None;
                self.backend_selected_names = None;
            }
            return Ok(());
        }
        if other.has_backend_inventory() && other.recorded_backend_sets.len() == 1 {
            if self.has_backend_inventory() && self.recorded_backend_sets.len() == 1 {
                if self.recorded_backend_sets != other.recorded_backend_sets {
                    return Err(conflict("attention_backend"));
                }
            } else {
                // Keep the first complete declaration across repeats with missing names.
                self.recorded_backend_sets
                    .clone_from(&other.recorded_backend_sets);
                self.backend_name_source = other.backend_name_source;
                self.backend_class_count = other.backend_class_count;
                self.backend_class_groups = other.backend_class_groups;
                self.backend_selected_names = other.backend_selected_names;
            }
        }
        if let Some(first) = &mut self.first_backend_names {
            first.retain(|name| other.could_be_first(name));
        } else if let Some(first) = &other.first_backend_names {
            self.first_backend_names = Some(
                first
                    .iter()
                    .filter(|n| self.could_be_first(n))
                    .cloned()
                    .collect(),
            );
        }
        if self.backends.is_empty() {
            self.backends.clone_from(&other.backends);
        } else if !other.backends.is_empty() {
            self.backends.retain(|name| other.backends.contains(name));
            if self.backends.is_empty() {
                return Err(conflict("attention_backend"));
            }
        }
        Ok(())
    }

    fn bind_declared_classes(&mut self, observations: &[&Self]) -> Result<(), AicError> {
        if observations.len() < 2
            || self.backend_name_source != Some(BackendNameSource::Declared)
            || self.recorded_backend_sets.len() != 1
        {
            return Ok(());
        }
        let names = self.recorded_backend_sets.first().unwrap();
        let mut minimum = names.len();
        let mut maximum = usize::MAX;
        let mut limits = BTreeMap::new();
        for observation in observations {
            if let Some(p) = observation.physical_selection() {
                minimum = minimum.max(p.classes.0);
                maximum = maximum.min(p.classes.1);
                // Every declared name occurs at least once. Count the extra 0.31
                // classes selecting names absent from this physical observation.
                let missing: Vec<_> = names
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| p.names.binary_search(n).is_err())
                    .map(|(i, _)| i)
                    .collect();
                if names.len() - missing.len() < p.selected.minimum_observed
                    || missing.len() > p.selected.maximum_unobserved
                {
                    return Err(conflict("attention_backend"));
                }
                maximum = maximum.min(p.maximum_classes_with(names.len() - missing.len()));
                let minimum_present = p
                    .minimum_observed_classes()
                    .saturating_sub(names.len() - missing.len());
                minimum = minimum.max(names.len().saturating_add(minimum_present));
                if missing.len() == names.len() {
                    maximum = maximum.min(p.selected.maximum_unobserved);
                } else if !missing.is_empty() {
                    let extra = p.selected.maximum_unobserved - missing.len();
                    let limit = limits.entry(missing).or_insert((extra, minimum_present));
                    limit.0 = limit.0.min(extra);
                    limit.1 = limit.1.max(minimum_present);
                }
            } else if observation.backend_name_source == Some(BackendNameSource::Declared)
                && let Some(n) = observation.backend_class_count
            {
                minimum = minimum.max(n.count);
                maximum = maximum.min(n.upper_bound.unwrap_or(usize::MAX));
            }
        }
        if minimum > maximum {
            return Err(conflict("attention_backend"));
        }
        if maximum != usize::MAX || minimum > names.len() {
            let classes = backend_names::ClassCount {
                count: minimum,
                complete: true,
                upper_bound: (maximum != usize::MAX).then_some(maximum),
            };
            self.backend_class_count = Some(classes);
            limits.retain(|_, &mut (maximum_missing, minimum_present)| {
                maximum_missing < maximum - names.len() || minimum_present > 0
            });
            if !limits.is_empty() {
                self.declared_class_wires = classes
                    .possible_wires(names, &limits, &mut 65_536)
                    .map(Into::into);
                if self
                    .declared_class_wires
                    .as_deref()
                    .is_some_and(<[_]>::is_empty)
                {
                    return Err(conflict("attention_backend"));
                }
            }
        }
        Ok(())
    }

    fn combine(&mut self, other: &Self) -> Result<(), AicError> {
        self.metadata.merge(&other.metadata)?;
        self.combine_backend_names(other)?;
        self.group_layers.extend(other.group_layers.iter().cloned());
        if let Some(members) = &other.packed_mla_members {
            if self
                .packed_mla_members
                .as_ref()
                .is_some_and(|ours| ours != members)
            {
                return Err(conflict("packed MLA member pages"));
            }
            self.packed_mla_members = Some(members.clone());
        }
        if let Some(count) = other.packed_mla_group_count {
            if self
                .packed_mla_group_count
                .is_some_and(|ours| ours != count)
            {
                return Err(conflict("packed MLA transfer groups"));
            }
            self.packed_mla_group_count = Some(count);
        }
        if let Some(pages) = &other.gpu_mla_pages {
            self.gpu_mla_pages
                .get_or_insert_with(Default::default)
                .merge(pages)?;
        }
        if let Some(widths) = &other.transfer_widths {
            self.transfer_widths = Some(match &self.transfer_widths {
                Some(ours) if ours != widths => transfer_widths::Evidence::Contradictory,
                _ => widths.clone(),
            });
        }
        for (ours, theirs) in [
            (&mut self.kv_cache_layout, &other.kv_cache_layout),
            (&mut self.gpu_cache_layout, &other.gpu_cache_layout),
        ] {
            if let Some(theirs) = theirs {
                *ours = Some(match ours {
                    None => theirs.clone(),
                    Some(ours) => ours.intersect(theirs)?,
                });
            }
        }
        for (field, old, new) in [
            ("kv_buffer_device", &mut self.host_buffer, other.host_buffer),
            ("use_mla", &mut self.use_mla, other.use_mla),
            (
                "enable_permute_local_kv",
                &mut self.permit_permute,
                other.permit_permute,
            ),
        ] {
            if let Some(value) = new {
                if old.is_some_and(|v| v != value) {
                    return Err(conflict(field));
                }
                *old = Some(value);
            }
        }
        self.requires_gpu_buffer |= other.requires_gpu_buffer;
        self.constrain_registration_layout()?;
        self.requires_hma |= other.requires_hma;
        self.single_head_mla |= other.single_head_mla;
        Ok(())
    }

    fn first_names(&self) -> Option<&BTreeSet<String>> {
        match &self.bound_first_backends {
            Some(FirstBackendConstraint::Exact(names) | FirstBackendConstraint::Folded(names)) => {
                Some(names)
            }
            None => self.first_backend_names.as_ref(),
        }
    }

    fn exact_first_names(&self) -> Option<&BTreeSet<String>> {
        match &self.bound_first_backends {
            Some(FirstBackendConstraint::Exact(names)) => Some(names),
            Some(FirstBackendConstraint::Folded(_)) => None,
            None => self.first_backend_names.as_ref(),
        }
    }

    fn has_first_names(&self) -> bool {
        !self.backends.is_empty() || self.bound_first_backends.is_some()
    }

    fn first_names_known(&self, rule: BackendNameRule) -> bool {
        self.bound_first_backends.is_some() || self.selected_names_known(rule)
    }

    fn could_be_first(&self, name: &str) -> bool {
        if let Some(first) = self.exact_first_names() {
            return first.contains(name);
        }
        if let Some(FirstBackendConstraint::Folded(names)) = &self.bound_first_backends {
            return names.iter().any(|s| s.eq_ignore_ascii_case(name));
        }
        self.backends.is_empty() || self.backends.iter().any(|s| s.eq_ignore_ascii_case(name))
    }

    fn has_backend_inventory(&self) -> bool {
        self.backend_name_source.is_some()
            || self.backend_class_groups.is_some()
            || self.backend_class_count.is_some_and(|n| n.complete)
    }

    fn selected_names_known(&self, rule: BackendNameRule) -> bool {
        rule == BackendNameRule::Unspecified
            || self.backend_name_source == Some(BackendNameSource::Declared)
            || self
                .backend_selected_names
                .is_some_and(|n| n.maximum_unobserved == 0)
    }

    fn physical_selection(&self) -> Option<backend_names::PhysicalSelection<'_>> {
        if self.backend_name_source == Some(BackendNameSource::Declared)
            || !self.has_backend_inventory()
        {
            return None;
        }
        let names = self.recorded_backend_sets.first()?;
        // Old compacts retained the class count but erased the number of layers per group.
        let mut selected = self
            .backend_selected_names
            .unwrap_or(backend_names::SelectedNames {
                minimum_observed: 0,
                maximum_unobserved: usize::MAX,
                class_bounds: None,
            });
        if let (Some(bound), Some(groups)) = (selected.class_bounds, self.backend_class_groups) {
            selected.maximum_unobserved = bound.maximum_unobserved;
            selected.minimum_observed = selected.minimum_observed.max(
                names
                    .len()
                    .saturating_sub(groups.groups - bound.minimum_observed),
            );
        }
        let classes = self
            .backend_class_groups
            .map(|g| (g.minimum, g.maximum))
            .or_else(|| {
                self.backend_class_count.map(|n| {
                    (
                        if n.upper_bound.is_some() && n.count == names.len() {
                            1
                        } else {
                            n.count
                        },
                        n.upper_bound.unwrap_or(usize::MAX),
                    )
                })
            })
            .unwrap_or((1, usize::MAX));
        Some(backend_names::PhysicalSelection {
            names,
            selected,
            classes,
            groups: self.backend_class_groups.map(|g| g.groups),
        })
    }

    fn permits_packed(&self, key: &backend_names::Key<'_>, rule: BackendNameRule) -> bool {
        self.selected_names_known(rule)
            || self.physical_selection().is_none_or(|physical| {
                key.can_include(physical, rule == BackendNameRule::DistinctNames)
            })
    }

    fn excludes_first(&self, peer: &Self, checked: bool, rule: BackendNameRule) -> bool {
        let known = |worker: &Self| {
            if checked {
                worker.first_names_known(rule)
            } else {
                worker.selected_names_known(rule)
            }
        };
        if !known(self) || !known(peer) {
            return false;
        }
        if checked {
            // Test exact spellings against folded evidence, regardless of role.
            let (source, target) =
                if self.exact_first_names().is_none() && peer.first_names().is_some() {
                    (peer, self)
                } else {
                    (self, peer)
                };
            if let Some(first) = source.first_names() {
                return !first.iter().any(|name| target.could_be_first(name));
            }
        }
        !self.backends.is_empty()
            && !peer.backends.is_empty()
            && !self
                .backends
                .iter()
                .any(|name| peer.backends.contains(name))
    }

    fn packed_keys(&self, rule: BackendNameRule) -> Vec<backend_names::Key<'_>> {
        use backend_names::Key;
        if !self.selected_names_known(rule) {
            return Vec::new();
        }
        if rule == BackendNameRule::DistinctClasses
            && let Some(wires) = &self.declared_class_wires
        {
            return wires
                .iter()
                .map(|wire| Key {
                    names: std::slice::from_ref(wire),
                    physical: None,
                    exact: true,
                    minimum_names: None,
                    classes: None,
                })
                .collect();
        }
        let classes = |names: usize, minimum: usize| {
            (rule == BackendNameRule::DistinctClasses).then(|| {
                if let Some(g) = self.backend_class_groups {
                    return backend_names::ClassCount {
                        count: g.minimum.max(minimum),
                        complete: true,
                        upper_bound: Some(g.maximum),
                    };
                }
                let mut n = self
                    .backend_class_count
                    .unwrap_or(backend_names::ClassCount {
                        count: minimum,
                        complete: false,
                        upper_bound: None,
                    });
                // The writer that added an upper bound took the greater of the dotted
                // class count and the physical name count. Earlier writers stored
                // the distinct dotted class count itself as a verified lower bound.
                if n.upper_bound.is_some() && n.count == names {
                    n.count = minimum;
                }
                n
            })
        };
        let exact = !self.recorded_backend_sets.is_empty();
        let physical = self.physical_selection().filter(|_| {
            rule != BackendNameRule::Unspecified && self.recorded_backend_sets.len() == 1
        });
        let sets = if exact {
            &self.recorded_backend_sets
        } else {
            &self.unphased_backend_sets
        };
        let mut keys = if sets.is_empty() {
            let names = self.packed_backends.as_ref().unwrap_or(&self.backends);
            let minimum = self.unphased_backend_union.then_some(1);
            vec![Key {
                names,
                physical: None,
                exact: false,
                minimum_names: minimum,
                classes: classes(names.len(), minimum.unwrap_or(names.len())),
            }]
        } else {
            sets.iter()
                .map(|names| {
                    let selected = if rule == BackendNameRule::Unspecified
                        || self.backend_name_source == Some(BackendNameSource::Declared)
                    {
                        names.len()
                    } else if let Some(groups) = self.backend_class_groups {
                        // Each overwritten physical class registration can remove at most one name.
                        names
                            .len()
                            .saturating_sub(groups.groups - groups.minimum)
                            .max(1)
                    } else {
                        1
                    };
                    Key {
                        names,
                        physical: physical.filter(|_| selected < names.len()),
                        exact,
                        minimum_names: (selected < names.len()).then_some(selected),
                        classes: classes(names.len(), selected),
                    }
                })
                .collect()
        };
        // An unidentified historical peer could use a layer-outer layout and hash its first backend.
        if !self.unphased_backend_sets.is_empty()
            && layout::possible_gpu(self) & layout::LAYER_FIRST != 0
        {
            if let Some(first) = &self.first_backend_names {
                keys.extend(first.iter().map(|n| Key {
                    names: std::slice::from_ref(n),
                    classes: None,
                    physical: None,
                    exact: true,
                    minimum_names: None,
                }));
            } else {
                keys.extend(self.backends.iter().map(|n| Key {
                    names: std::slice::from_ref(n),
                    classes: None,
                    physical: None,
                    exact: false,
                    minimum_names: None,
                }));
            }
        }
        keys
    }

    fn excludes_packed(&self, peer: &Self, rule: BackendNameRule) -> bool {
        if self.backends.is_empty() || peer.backends.is_empty() {
            return false;
        }
        let local = self.packed_keys(rule);
        let remote = peer.packed_keys(rule);
        if local.is_empty() {
            return !remote.is_empty() && !remote.iter().any(|key| self.permits_packed(key, rule));
        }
        if remote.is_empty() {
            return !local.iter().any(|key| peer.permits_packed(key, rule));
        }
        !local
            .iter()
            .any(|key| remote.iter().any(|other| key.overlaps(other)))
    }

    fn has_layout(&self) -> bool {
        self.gpu_cache_layout.is_some() || self.kv_cache_layout.is_some()
    }

    fn contiguous_gpu_blocks(&self, groups: &[FpmCacheGroup]) -> bool {
        let Some(layout) = self.kv_cache_layout.as_ref() else {
            return false;
        };
        if self.host_buffer != Some(false) {
            return false;
        }
        if layout.has_contiguous_blocks() {
            return true;
        }
        // LHBNC and BHLNC separate blocks by head. A singleton head introduces no gap.
        for (index, group) in groups.iter().enumerate() {
            if group.kind == FpmCacheKind::State {
                continue;
            }
            let layers = self
                .group_layers
                .iter()
                .find_map(|plan| plan.get(index)?.as_ref());
            if group.kind != FpmCacheKind::Attention
                || !layers.is_some_and(|layers| {
                    layers.len() == group.num_layers as usize
                        && layers.iter().all(|name| {
                            self.metadata
                                .layer_heads
                                .get(name)
                                .and_then(|heads| heads.num_kv_heads)
                                == Some(1)
                        })
                })
            {
                return false;
            }
        }
        true
    }

    fn accepts_layout(
        &self,
        remote: &str,
        local: &str,
        version: Option<&str>,
        no_repack: bool,
    ) -> bool {
        // 0.31 only tests the remote layout in its permute branch. A probe with no connector
        // does not determine a later serving deployment's permute setting.
        remote == local
            || (remote == "LBHNC"
                && (local == "LBNHC" || version == Some("0.31.0") || version.is_none())
                && self.permit_permute != Some(false)
                && !self.requires_hma
                && !no_repack)
    }

    fn excludes_layout(&self, decode: &Self, version: Option<&str>, no_repack: bool) -> bool {
        let (Some(remote), Some(local)) = (&self.kv_cache_layout, &decode.kv_cache_layout) else {
            return false;
        };
        decode.use_mla == Some(false)
            && !remote.names().iter().any(|r| {
                local
                    .names()
                    .iter()
                    .any(|l| decode.accepts_layout(r, l, version, no_repack))
            })
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Capture {
    Full,
    References,
    BoundReferences,
}

type CaptureLabels<'a> = [Option<&'a str>; 3];

fn proper_capture_subsets(id: CaptureLabels<'_>) -> impl Iterator<Item = CaptureLabels<'_>> {
    (0..7)
        .map(move |mask| std::array::from_fn(|i| if mask & (1 << i) != 0 { id[i] } else { None }))
        .filter(move |subset| *subset != id)
}

#[derive(Default)]
struct SchedulerLayouts<'a> {
    captures: BTreeSet<CaptureLabels<'a>>,
    layouts: BTreeMap<CaptureLabels<'a>, Layouts>,
}

impl<'a> SchedulerLayouts<'a> {
    fn retain_distinct_captures(&mut self) {
        // Drop the proper subsets of each observed identity. A row missing some
        // of those three labels does not, by itself, establish another capture.
        for id in self.captures.iter().copied().collect::<Vec<_>>() {
            for subset in proper_capture_subsets(id) {
                self.captures.remove(&subset);
            }
        }
    }

    fn candidates(&self, id: CaptureLabels<'a>) -> impl Iterator<Item = CaptureLabels<'a>> + '_ {
        self.captures.iter().copied().filter(move |other| {
            id.iter()
                .zip(other)
                .all(|(a, b)| !matches!((a, b), (Some(a), Some(b)) if a != b))
        })
    }

    fn record(&mut self, id: CaptureLabels<'a>, layout: Layouts) -> Result<(), AicError> {
        let target = if id.contains(&None) {
            let mut candidates = self.candidates(id);
            let first = candidates.next();
            first.filter(|_| candidates.next().is_none())
        } else {
            Some(id)
        };
        if let Some(id) = target
            && let Some(previous) = self.layouts.insert(id, layout.clone())
            && previous != layout
        {
            return Err(conflict("kv_cache_layout"));
        }
        Ok(())
    }

    fn layout(&self, id: CaptureLabels<'a>) -> Option<&Layouts> {
        if !id.contains(&None) || self.layouts.is_empty() {
            return self.layouts.get(&id);
        }
        // Every possible observed capture must independently establish the same layout.
        let mut candidates = self.candidates(id);
        let layout = self.layouts.get(&candidates.next()?)?;
        candidates
            .all(|other| self.layouts.get(&other) == Some(layout))
            .then_some(layout)
    }
}

#[derive(Default)]
pub(crate) struct NixlIdentity {
    pub(crate) metadata: TransferMetadata,
    pub model: Option<String>,
    pub(crate) initialized_model: Option<String>,
    // A bound launch can name the same checkpoint by its public ID and its worker-side path.
    pub(crate) model_aliases: BTreeSet<String>,
    pub architecture: Option<String>,
    pub kv_cache_dtype: Option<String>,
    pub(crate) physical_kv_dtype: Option<String>,
    pub attention_backend: Option<String>,
    pub model_dtype: Option<String>,
    pub version: Option<String>,
    pub(crate) modeled_version: Option<String>,
    pub(crate) disable_hma: Option<String>,
    pub(crate) measured_mamba: bool,
    pub(crate) recorded_groups: Option<Vec<Value>>,
    pub(crate) complete_pp1_groups: bool,
    pub(crate) rank_page_size: Option<u64>,
    pub(crate) recorded_memory: Value,
    pub(crate) hybrid_groups: bool,
    pub(crate) workers: Vec<Worker>,
    pub(crate) engines: layout::Deployment,
    pub(crate) rosters: Vec<Vec<Worker>>,
    pub(crate) phase_width: Option<u64>,
    pub(crate) tp_size: Option<u64>,
    pub(crate) recorded_tp_size: Option<u64>,
}

impl NixlIdentity {
    fn observed_group_layers(&self) -> impl Iterator<Item = (usize, &BTreeSet<String>)> {
        self.workers
            .iter()
            .flat_map(|w| &w.group_layers)
            .flat_map(|plan| plan.iter().enumerate())
            .filter_map(|(index, layers)| Some((index, layers.as_ref()?)))
    }

    pub(crate) fn check_group_layer_membership(&self, decode: &Self) -> Result<(), AicError> {
        let mut by_group = BTreeMap::new();
        let mut by_layer = BTreeMap::new();
        for (index, layers) in self
            .observed_group_layers()
            .chain(decode.observed_group_layers())
        {
            for layer in layers {
                let previous = *by_layer.entry(layer).or_insert(index);
                if previous != index {
                    return Err(AicError::InvalidEngineConfig(format!(
                        "grouped cross-TP cache layer {layer:?} is recorded in groups {previous} and {index}"
                    )));
                }
            }
            if *by_group.entry(index).or_insert(layers) != layers {
                return Err(AicError::InvalidEngineConfig(format!(
                    "grouped cross-TP requires matching cache group layer memberships for group {index}"
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn group_layer_counts_match(&self, groups: &[FpmCacheGroup]) -> bool {
        self.observed_group_layers().all(|(index, layers)| {
            groups
                .get(index)
                .is_some_and(|group| group.num_layers as usize == layers.len())
        })
    }

    /// Compare recorded layers and any uniform rank geometry from the role configurations.
    pub(crate) fn check_cross_tp_heads(&self, wide: &Self, shards: u32) -> Result<(), AicError> {
        if shards > 1
            && self
                .workers
                .iter()
                .chain(&wide.workers)
                .any(|worker| worker.single_head_mla)
        {
            return Err(AicError::InvalidEngineConfig(
                "grouped cross-TP single-head MLA requires replicated token-cache widths".into(),
            ));
        }
        let check = |layer: &str, heads: &HeadGeometry, peer: &HeadGeometry| {
            if let Some(field) = heads.shard_mismatch(peer, shards) {
                return Err(AicError::InvalidEngineConfig(format!(
                    "grouped cross-TP attention {layer} has incompatible {field} for {shards} shards per narrow rank"
                )));
            }
            Ok(())
        };
        let narrow_config = self.configured_rank_heads();
        let wide_config = wide.configured_rank_heads();
        if narrow_config.is_some() || wide_config.is_some() {
            // One uniform geometry and a fixed shard ratio require a common
            // logical head shape on both sides. Storage widths are layer-local.
            let uniform = |role: &Self, configured: Option<HeadGeometry>| {
                let mut heads = configured.unwrap_or_default();
                for observed in role.metadata.layer_heads.values() {
                    heads.merge(&HeadGeometry {
                        content_size: None,
                        ..observed.clone()
                    })?;
                }
                Ok::<_, AicError>(heads)
            };
            check(
                "configuration",
                &uniform(self, narrow_config)?,
                &uniform(wide, wide_config)?,
            )?;
        }
        let unknown = HeadGeometry::default();
        for (layer, heads) in &self.metadata.layer_heads {
            check(
                layer,
                heads,
                wide.metadata.layer_heads.get(layer).unwrap_or(&unknown),
            )?;
        }
        Ok(())
    }

    pub(crate) fn push(&self) -> bool {
        self.metadata.transfer_mode == Some(TransferMode::Push)
            || self
                .workers
                .iter()
                .any(|worker| worker.metadata.transfer_mode == Some(TransferMode::Push))
    }

    pub(crate) fn contiguous_gpu_blocks(&self, groups: &[FpmCacheGroup]) -> bool {
        !self.workers.is_empty()
            && self
                .workers
                .iter()
                .all(|worker| worker.contiguous_gpu_blocks(groups))
    }

    pub(crate) fn compact_observation(
        entry: &Value,
        architecture: Option<&str>,
        kv_cache_bytes: Option<u64>,
        cache_groups: Option<&Value>,
        previous_layouts: bool,
    ) -> Result<Value, AicError> {
        if let Some(records) = entry.as_array() {
            if previous_layouts || kv_cache_bytes.is_some() || cache_groups.is_some() {
                return Err(AicError::InvalidEngineConfig(
                    "checking resource constraints or a previous layout projection requires an observation envelope".into(),
                ));
            }
            return Self::compact_workers(records, architecture);
        }
        // As in a raw cell, reconcile the stated groups with all worker phases before
        // projecting them. Historical imports may omit optional normalized group fields.
        let mut identity = Self {
            architecture: architecture.map(str::to_owned),
            ..Self::default()
        };
        if let Some(groups) = cache_groups {
            identity.normalized_groups(groups)?;
        }
        let artifacts = entry["artifacts"].as_array().ok_or_else(roster::invalid)?;
        identity.observation(entry, None, Capture::Full, false, None)?;
        if let (Some(selected), Some(measured)) = (
            cache_groups.and_then(Value::as_array),
            &identity.recorded_groups,
        ) {
            identity.check_transfer_widths(selected)?;
            // Checkpoint markers were recorded by the original grouped importer. A fresh
            // projection must preserve even a measured zero in the groups it will save.
            for (group, observed) in selected.iter().zip(measured) {
                for field in ["prefill_checkpoint_blocks", "prefill_checkpoint_alignment"] {
                    if observed.get(field).is_some_and(|v| v != &group[field]) {
                        return Err(conflict(field));
                    }
                }
            }
        }
        let measured = roster::selected_memory(entry)?;
        if let Some(bytes) = kv_cache_bytes
            && (measured["kv_cache_bytes"]
                .as_u64()
                .is_some_and(|n| n != bytes)
                || measured["kv_cache_bytes_limit"]
                    .as_u64()
                    .is_some_and(|n| bytes > n))
        {
            return Err(conflict("kv_cache_bytes"));
        }
        if previous_layouts {
            // Reproduce the v2 writer for byte comparisons against immutable source records.
            // The semantic and resource checks above always use the current projection.
            identity.workers = Self::project_workers(
                artifacts
                    .iter()
                    .map(|a| &a["evidence"])
                    .filter(|r| matches!(r["kind"].as_str(), Some("worker" | "scheduler"))),
                architecture,
                Some(entry),
                identity.version.as_deref(),
                true,
            )?;
        }
        Ok(serde_json::json!(identity.workers))
    }

    pub(crate) fn compact_workers(
        records: &[Value],
        architecture: Option<&str>,
    ) -> Result<Value, AicError> {
        roster::check_measured_workers(records.iter())?;
        Ok(serde_json::json!(Self::project_workers(
            records.iter(),
            architecture,
            None,
            None,
            false,
        )?))
    }

    fn project_workers<'a>(
        records: impl Iterator<Item = &'a Value> + Clone,
        architecture: Option<&str>,
        envelope: Option<&'a Value>,
        observed_version: Option<&str>,
        previous_layouts: bool,
    ) -> Result<Vec<Worker>, AicError> {
        let source = envelope.filter(|entry| roster::identified_source(entry));
        let field = |row: &'a Value, key: &str| {
            row[key]
                .as_str()
                .or_else(|| source?[key].as_str())
                .filter(|s| known(s))
        };
        let capture = |row: &'a Value| {
            ["configuration", "attempt_id", "bundle_sha256"].map(|key| field(row, key))
        };
        let pool = |row: &'a Value| (row["phase"].as_str(), row["dp_rank"].as_u64());
        let mut pools: BTreeMap<_, SchedulerLayouts> = BTreeMap::new();
        if records.clone().any(|row| capture(row).contains(&None)) {
            for row in records.clone() {
                pools
                    .entry(pool(row))
                    .or_default()
                    .captures
                    .insert(capture(row));
            }
            for schedulers in pools.values_mut() {
                schedulers.retain_distinct_captures();
            }
        }
        for row in records.clone().filter(|r| r["kind"] == "scheduler") {
            if let Some(layout) = Worker::named_layout(row)? {
                pools
                    .entry(pool(row))
                    .or_default()
                    .record(capture(row), layout)?;
            }
        }
        let engine = |row: &'a Value| {
            let runtime = &row["runtime"];
            if !matches!(row["phase"].as_str(), Some("prefill" | "decode"))
                || !(row["tp_rank"].is_null() || row["tp_rank"].is_u64())
                || ["framework", "name"]
                    .iter()
                    .any(|key| runtime[key].as_str().is_some_and(|name| name != "vllm"))
            {
                return None;
            }
            Some((
                field(row, "configuration")?,
                field(row, "attempt_id")?,
                field(row, "bundle_sha256")?,
                row["phase"].as_str()?,
                row["dp_rank"].as_u64()?,
            ))
        };
        let mut broadcasts = BTreeMap::<_, Layouts>::new();
        let mut workers = Vec::new();
        let mut versions = BTreeMap::new();
        let formal = envelope.is_some_and(|entry| entry["source"] == "vllm_initialized_cache");
        let runtime_version =
            |row: &'a Value| row["runtime"]["version"].as_str().filter(|s| known(s));
        // The old compact writer retained runtime.version but omitted formal collector labels.
        let formal_version =
            |row: &'a Value| collector_version(row, formal).filter(|_| !previous_layouts);
        for row in records.clone().filter(|r| r["kind"] != "scheduler") {
            let runtime = runtime_version(row);
            let observed = formal_version(row);
            if let Some(measured) = observed
                && [runtime, observed_version]
                    .into_iter()
                    .flatten()
                    .any(|v| v != measured)
            {
                return Err(conflict("vllm_version"));
            }
            if let (Some(id), Some(version)) = (engine(row), runtime.or(observed)) {
                record(
                    versions.entry(id).or_default(),
                    Some(version),
                    "vllm_version",
                )?;
            }
        }
        for row in records.filter(|r| r["kind"] != "scheduler") {
            let engine = engine(row);
            let measured = runtime_version(row).or_else(|| formal_version(row));
            let executor = engine.and_then(|id| versions.get(&id)?.as_deref());
            let installed = measured.or(executor.filter(|_| !previous_layouts));
            let mut worker = Worker::observed_with_version(row, architecture, installed)?;
            if previous_layouts {
                worker.group_layers.clear();
            } else if source.is_some() {
                worker.transfer_widths = transfer_widths::observed(row);
            }
            worker.runtime_version = installed.map(str::to_owned);
            if let Some(layout) = pools.get(&pool(row)).and_then(|p| p.layout(capture(row))) {
                if worker
                    .gpu_cache_layout
                    .as_ref()
                    .is_some_and(|gpu| !gpu.names().contains(&layout.names()[0]))
                {
                    return Err(conflict("kv_cache_layout"));
                }
                worker.gpu_cache_layout = Some(layout.clone());
            }
            // Stock EngineCore broadcasts one GPU layout to every TP worker in its executor.
            // A different phase, DP engine or capture cannot supply that fact.
            let source_version = measured.or(executor).or(observed_version);
            let broadcast_version = if previous_layouts {
                installed
                    .or(row["backend_version"].as_str())
                    .or_else(|| source?["runtime"]["version"].as_str())
                    .or_else(|| source?["backend_version"].as_str())
            } else {
                source_version
            };
            let key = engine.zip(broadcast_version.filter(|v| {
                matches!(
                    FpmRuntimeMemoryConfig::modeled_release(v),
                    "0.31.0" | "0.32.0" | "0.33.0"
                )
            }));
            if let (Some(key), Some(layout)) = (key, &worker.gpu_cache_layout) {
                let saved = broadcasts.entry(key).or_insert_with(|| layout.clone());
                if saved != layout {
                    *saved = saved.intersect(layout)?;
                }
            }
            workers.push((key, row, worker, source_version));
        }
        Ok(workers
            .into_iter()
            .map(|(key, row, mut worker, source_version)| {
                // Selected runtime memory may supply the release after this projection.
                // Retain complete class evidence until its version-specific rule is selected.
                if let Some(names) = worker.recorded_backend_sets.first() {
                    (worker.backend_class_groups, worker.backend_selected_names) =
                        backend_names::ClassGroups::observed(row, names).unzip();
                    let inventory = worker
                        .backend_class_groups
                        .and_then(|g| g.former_count(names.len()));
                    // A standalone name declaration supplies the selected NIXL names. The
                    // physical observers retained cache groups, even in unindexed archives.
                    worker.backend_name_source = if inventory.is_some() {
                        Some(BackendNameSource::StaticContext)
                    } else if !envelope.is_some_and(physical_observation)
                        && !physical_observation(row)
                        && row["schema_version"] != roster::INDEXED_SCHEMA
                        && row["schema_name"] != "aisimulate_fpm_runtime_memory"
                        && row["raw_cache_config"].is_null()
                        && row["attention_groups"].is_null()
                        && row["cache"]["groups"].is_null()
                        && row["cache"]["attention_groups"].is_null()
                        && row["cache"]["attention_backends"].is_null()
                    {
                        Some(BackendNameSource::Declared)
                    } else {
                        None
                    };
                    if !previous_layouts
                        && worker.backend_name_source == Some(BackendNameSource::Declared)
                    {
                        // This raw row declares the names for one worker, even without coordinates.
                        // Leave unphased alternatives for archives that lost worker boundaries.
                        worker.unphased_backend_sets.clear();
                    }
                    let release = source_version.or_else(|| {
                        row["backend_version"]
                            .as_str()
                            .filter(|v| previous_layouts && known(v))
                    });
                    if release
                        .is_none_or(|v| FpmRuntimeMemoryConfig::modeled_release(v) == "0.31.0")
                    {
                        worker.backend_class_count = inventory;
                        worker.runtime_version = source_version.map(str::to_owned);
                    }
                }
                if let Some(layout) = key.and_then(|key| broadcasts.get(&key)) {
                    worker.gpu_cache_layout = Some(layout.clone());
                }
                if !previous_layouts {
                    worker.kv_cache_layout = worker.registration_layout();
                    let order = layout::possible_gpu(&worker);
                    if worker.single_head_mla {
                        worker.packed_mla_members = layout::packed_mla_members(row, order);
                    }
                    worker.gpu_mla_pages =
                        layout::MlaPages::observed(row, order, worker.runtime_version.as_deref());
                    if worker.gpu_mla_pages.is_some()
                        && worker
                            .packed_mla_members
                            .as_ref()
                            .is_some_and(|members| !members.is_empty())
                    {
                        worker.packed_mla_group_count = row["cache"]["groups"]
                            .as_array()
                            .map(|groups| layout::packed_mla_group_count(groups));
                    }
                }
                worker
            })
            .collect())
    }

    pub(crate) fn bound_cell_digests(digests: Vec<String>) -> Result<Vec<String>, AicError> {
        roster::bound_cell_digests(digests)
    }

    pub(crate) fn observation_digest(
        entry: &Value,
        source: &str,
        inventory: &Value,
        draft: bool,
        cell: Option<&Value>,
    ) -> Result<String, AicError> {
        roster::digest(entry, Some(source), inventory, draft, cell)
    }

    fn record_model(&mut self, actual: Option<&str>, launch: &Value) -> Result<(), AicError> {
        let actual = actual.filter(|s| known(s));
        record(&mut self.initialized_model, actual, "initialized model")?;
        let Some(public) = launch
            .pointer("/identity/model")
            .and_then(Value::as_str)
            .filter(|s| known(s))
        else {
            if actual.is_none_or(|s| !self.model_aliases.contains(s)) {
                record(&mut self.model, actual, "model")?;
            }
            return Ok(());
        };
        if actual.is_some_and(|s| !matches_launched_model(s, public, launch))
            || self.model.as_deref().is_some_and(|prior| {
                prior != public
                    && (!self.model_aliases.is_empty()
                        || !matches_launched_model(prior, public, launch))
            })
        {
            return Err(conflict("model"));
        }
        // A compact probe can precede the cell that binds its initialized path.
        if self.model.as_deref() != Some(public) {
            if let Some(prior) = self.model.take() {
                self.model_aliases.insert(prior);
            }
            self.model = Some(public.to_owned());
        }
        self.model_aliases.insert(public.to_owned());
        if let Some(actual) = actual {
            self.model_aliases.insert(actual.to_owned());
        }
        Ok(())
    }

    pub(crate) fn accepts_declared_model(&self, declared: &str) -> bool {
        self.model.as_deref().is_none_or(|actual| {
            declared == actual
                || self.model_aliases.contains(declared)
                || self.model_aliases.is_empty()
                    && (std::path::Path::new(declared).is_absolute()
                        || std::path::Path::new(actual).is_absolute())
        })
    }

    pub(crate) fn check_declared_model(&self, declared: Option<&str>) -> Result<(), AicError> {
        if let (Some(declared), Some(actual)) = (declared, self.model.as_deref())
            && ![declared, actual]
                .iter()
                .any(|id| id.eq_ignore_ascii_case("auto") || id.eq_ignore_ascii_case("unknown"))
            && !self.accepts_declared_model(declared)
        {
            return Err(AicError::InvalidEngineConfig(format!(
                "grouped timing model ({declared}) must match the observed model ({actual})"
            )));
        }
        Ok(())
    }

    fn settings(&mut self, config: &Value, source: &Value) -> Result<(), AicError> {
        self.record_model(
            config
                .pointer("/model_config/model")
                .and_then(Value::as_str),
            &source["launch"],
        )?;
        record(
            &mut self.kv_cache_dtype,
            config
                .pointer("/cache_config/cache_dtype")
                .and_then(Value::as_str),
            "kv_cache_dtype",
        )?;
        self.record_dtype(&config["model_config"]["dtype"])?;
        let hma = config
            .pointer("/scheduler_config/disable_hybrid_kv_cache_manager")
            .and_then(Value::as_bool);
        record(
            &mut self.disable_hma,
            hma.map(|v| if v { "true" } else { "false" }),
            "disable_hybrid_kv_cache_manager",
        )
    }

    fn common_settings(&mut self, config: &Value, source: &Value) -> Result<(), AicError> {
        self.settings(config, source)?;
        let configured = TransferMetadata::configured(
            config,
            config["model_config"]["use_mla"].as_bool(),
            self.architecture.as_deref(),
            source,
        )?;
        self.metadata.merge(&configured)
    }

    fn record_dtype(&mut self, value: &Value) -> Result<(), AicError> {
        if !value.is_null() && !value.is_string() {
            return Err(conflict("model_dtype"));
        }
        let dtype = FpmRuntimeMemoryConfig::initialized_model_dtype(value.as_str())?;
        record(&mut self.model_dtype, dtype.as_deref(), "model_dtype")
    }

    fn memory<'a>(&mut self, data: &'a Value) -> Result<Option<&'a str>, AicError> {
        self.record_dtype(&data["model_dtype"])?;
        let version = data["runtime_framework_version"]
            .as_str()
            .filter(|v| known(v));
        record(&mut self.version, version, "vllm_version")?;
        Ok(version)
    }

    fn checked_backend_sets(worker: &Worker) -> Result<BTreeSet<String>, AicError> {
        let sets = &worker.recorded_backend_sets;
        let first: BTreeSet<_> = sets.iter().flatten().cloned().collect();
        if sets.iter().any(|set| {
            set.is_empty()
                || set.windows(2).any(|p| p[0] >= p[1])
                || set
                    .iter()
                    .any(|n| !known(n) || n.eq_ignore_ascii_case("auto"))
        }) || backend_names::folded(first.iter()) != worker.backends
            || if worker.unphased_backend_sets.is_empty() {
                sets.len() != 1 && worker.backends.len() > 1
            } else {
                sets.iter()
                    .map(|s| backend_names::folded(s.iter()))
                    .collect::<BTreeSet<_>>()
                    != worker.unphased_backend_sets
            }
        {
            return Err(roster::invalid());
        }
        Ok(first)
    }

    fn observation(
        &mut self,
        entry: &Value,
        v1_phase_width: Option<u64>,
        capture: Capture,
        skip_state_block_size: bool,
        memory_version: Option<&str>,
    ) -> Result<bool, AicError> {
        if capture == Capture::References
            && (entry.get("worker_observations").is_some()
                || entry.get("worker_observations_sha256").is_some()
                || entry.get("worker_attention_backends").is_some_and(|v| {
                    v.as_array().is_none_or(|names| {
                        names.iter().any(|n| {
                            !(n.is_null()
                                || n.is_string()
                                || n.as_array().is_some_and(|a| a.iter().all(Value::is_string)))
                        })
                    })
                }))
        {
            return Err(roster::invalid());
        }
        if capture != Capture::Full
            && entry["artifacts"]
                .as_array()
                .is_some_and(|files| files.iter().any(|file| file.get("evidence").is_some()))
        {
            return Err(roster::invalid());
        }
        let settings = &entry["runtime_settings"];
        if !settings.is_null()
            && (!settings.is_object()
                || ["model_config", "cache_config", "kv_transfer_config"]
                    .iter()
                    .any(|section| !settings[section].is_null() && !settings[section].is_object()))
        {
            return Err(conflict("runtime_settings"));
        }
        self.common_settings(&entry["runtime_settings"], entry)?;
        let formal = entry["source"] == "vllm_initialized_cache";
        if formal {
            self.common_settings(&entry["resolved_config"], entry)?;
        }
        record(
            &mut self.version,
            entry.pointer("/runtime/version").and_then(Value::as_str),
            "vllm_version",
        )?;
        if entry["source"] == "vllm_initialized_cache" {
            record(
                &mut self.version,
                entry["backend_version"].as_str(),
                "vllm_version",
            )?;
        }
        let identified = roster::validate_source(entry, capture, self.phase_width, self.tp_size)?;
        let mut complete = identified || capture == Capture::BoundReferences;
        if identified {
            for row in entry["rank_capacities"].as_array().into_iter().flatten() {
                merge_observed(
                    &mut self.rank_page_size,
                    row["page_size_bytes"].as_u64(),
                    "page_size_bytes",
                )?;
            }
            let launch_pp = entry.pointer("/launch/topology/pp").and_then(Value::as_u64);
            let configured_pp = entry
                .pointer("/runtime_settings/parallel_config/pipeline_parallel_size")
                .and_then(Value::as_u64);
            self.complete_pp1_groups |= launch_pp.or(configured_pp) == Some(1);
        }
        let start = self.workers.len();
        // The original finalizer kept the initialized common settings and capacity coordinates,
        // but omitted every worker view. A resolved cache layout still applies to those ranks.
        if capture == Capture::References && complete {
            let mut config = entry["runtime_settings"].clone();
            if formal {
                // The formal writer retained both copies of these initialized worker settings.
                // Its normalized copy deliberately omits phase-specific cache policy.
                for (section, key) in [
                    ("cache_config", "kv_cache_layout"),
                    ("model_config", "use_mla"),
                    ("kv_transfer_config", "enable_permute_local_kv"),
                    ("kv_transfer_config", "kv_buffer_device"),
                ] {
                    let other = &entry["resolved_config"][section][key];
                    if !other.is_null() {
                        if !config[section][key].is_null() && config[section][key] != *other {
                            return Err(conflict(key));
                        }
                        if !config[section].is_null() && !config[section].is_object() {
                            return Err(conflict(key));
                        }
                        config[section][key] = other.clone();
                    }
                }
            }
            let common = Worker::observed(
                &serde_json::json!({"resolved_config":config,"launch":entry["launch"],
                    "runtime":entry["runtime"], "source": entry["source"], "backend_version":entry["backend_version"]}),
                self.architecture.as_deref(),
            )?;
            if common.gpu_cache_layout.is_some()
                || common.use_mla.is_some()
                || common.permit_permute.is_some()
                || common.host_buffer == Some(true)
            {
                for rank in entry["rank_capacities"].as_array().into_iter().flatten() {
                    self.workers.push(Worker {
                        phase: rank["phase"].as_str().map(str::to_owned),
                        dp_rank: rank["dp_rank"].as_u64(),
                        tp_rank: rank["tp_rank"].as_u64(),
                        ..common.clone()
                    });
                }
            }
        }
        if let Some(workers) = entry.get("worker_observations") {
            let workers = workers.as_array().ok_or_else(|| {
                AicError::InvalidEngineConfig("grouped worker_observations must be an array".into())
            })?;
            for worker in workers {
                // New snapshots spell unavailable optional fields as null or an empty name list.
                // A missing key means a stored observation was lost.
                if [
                    "tp_rank",
                    "phase",
                    "backends",
                    "kv_cache_layout",
                    "use_mla",
                    "permit_permute",
                    "requires_hma",
                ]
                .iter()
                .any(|field| worker.get(*field).is_none())
                {
                    return Err(AicError::InvalidEngineConfig(
                        "incomplete grouped worker observation".into(),
                    ));
                }
                if capture == Capture::BoundReferences && worker.get("host_buffer").is_none() {
                    return Err(roster::invalid());
                }
                for field in ["kv_cache_layout", "gpu_cache_layout"] {
                    match &worker[field] {
                        Value::Null => {}
                        Value::String(s) if Layouts::named(s).is_some() => {}
                        Value::Array(names)
                            if names.len() > 1
                                && names
                                    .iter()
                                    .all(|n| n.as_str().and_then(Layouts::named).is_some())
                                && names.windows(2).all(|n| n[0].as_str() < n[1].as_str()) => {}
                        _ => return Err(roster::invalid()),
                    }
                }
                let mut worker: Worker = serde_json::from_value(worker.clone()).map_err(|e| {
                    AicError::InvalidEngineConfig(format!(
                        "invalid grouped worker observation: {e}"
                    ))
                })?;
                // Older writers saved the broadcast GPU layout after recording registration.
                // The stored registration and the transfer settings both constrain its layout.
                worker.constrain_registration_layout()?;
                if worker.backend_name_source.is_some() && worker.recorded_backend_sets.is_empty() {
                    return Err(roster::invalid());
                }
                if let Some(selected) = worker.backend_selected_names
                    && worker.backend_class_groups.is_none_or(|g| {
                        selected.maximum_unobserved > g.maximum
                            || selected.class_bounds.is_some_and(|c| {
                                c.minimum_observed > g.minimum
                                    || c.maximum_unobserved > selected.maximum_unobserved
                                    || c.maximum_unobserved
                                        > g.maximum.saturating_sub(c.minimum_observed)
                            })
                            || selected.minimum_observed > g.maximum
                            || selected.maximum_unobserved == 0 && selected.minimum_observed == 0
                            || worker
                                .recorded_backend_sets
                                .first()
                                .is_none_or(|n| selected.minimum_observed > n.len())
                    })
                {
                    return Err(roster::invalid());
                }
                if let Some(g) = worker.backend_class_groups
                    && (g.minimum == 0
                        || g.minimum > g.maximum
                        || g.maximum > g.groups
                        || worker.backend_name_source == Some(BackendNameSource::Declared)
                        || worker.recorded_backend_sets.len() != 1
                        || worker.recorded_backend_sets.first().is_none_or(|names| {
                            names.is_empty()
                                || names.len() > g.groups
                                || worker
                                    .backend_class_count
                                    .is_some_and(|n| Some(n) != g.former_count(names.len()))
                        }))
                {
                    return Err(roster::invalid());
                }
                if let Some(n) = worker.backend_class_count
                    && (worker.recorded_backend_sets.len() != 1
                        || n.upper_bound
                            .is_some_and(|max| !n.complete || max < n.count)
                        || worker
                            .recorded_backend_sets
                            .first()
                            .is_none_or(|names| names.is_empty() || n.count < names.len())
                        || worker.runtime_version.as_deref().is_some_and(|v| {
                            FpmRuntimeMemoryConfig::modeled_release(v) != "0.31.0"
                        }))
                {
                    return Err(roster::invalid());
                }
                worker.backend_class_count = worker.backend_class_count.filter(|n| n.complete);
                worker.backends.sort_unstable();
                worker.backends.dedup();
                worker.unphased_backend_union =
                    worker.recorded_backend_sets.is_empty() && worker.is_bare_backend_list();
                if !worker.recorded_backend_sets.is_empty() {
                    let recorded = Self::checked_backend_sets(&worker)?;
                    worker.first_backend_names = Some(recorded);
                }
                record(
                    &mut self.version,
                    worker.runtime_version.as_deref(),
                    "vllm_version",
                )?;
                if !worker.unphased_backend_sets.is_empty()
                    && (worker.phase.is_some()
                        || worker.tp_rank.is_some()
                        || worker.dp_rank.is_some()
                        || worker.unphased_backend_sets.iter().any(|names| {
                            names.is_empty() || names.windows(2).any(|pair| pair[0] >= pair[1])
                        })
                        || worker
                            .unphased_backend_sets
                            .iter()
                            .flatten()
                            .collect::<BTreeSet<_>>()
                            != worker.backends.iter().collect())
                {
                    return Err(roster::invalid());
                }
                worker.metadata.uniform_attention = worker
                    .metadata
                    .uniform_attention
                    .take()
                    .and_then(|attention| attention.for_selected(self.architecture.as_deref()));
                self.workers.push(worker);
            }
        } else if let Some(names) = entry["worker_attention_backends"].as_array() {
            // An optional backend list has no TP coordinates. The verified importer emits the
            // workers and capacities one complete phase at a time, but sorts only the
            // capacities by rank. Its phase boundaries survive, its rank ordering does not.
            let capacities = entry["rank_capacities"].as_array().filter(|rows| {
                entry["source"] == "runtime_observations"
                    && rows.len() == names.len()
                    && rows
                        .iter()
                        .all(|r| matches!(r["phase"].as_str(), Some("prefill" | "decode")))
            });
            if let Some(rows) = capacities {
                complete = true;
                let prefill = rows.iter().filter(|row| row["phase"] == "prefill").count();
                self.workers
                    .extend(names.iter().enumerate().map(|(i, name)| Worker {
                        phase: Some(if i < prefill { "prefill" } else { "decode" }.to_owned()),
                        ..Worker::with_backends(name)
                    }));
            } else if let Some(width) = v1_phase_width.and_then(|n| usize::try_from(n).ok()) {
                if width == 0
                    || (names.len() != width && names.len().checked_sub(width) != Some(width))
                {
                    return Err(roster::invalid());
                }
                complete = true;
                // A v1 import verifies every TP × DP worker before retaining its slot, including
                // nulls. A combined import writes one complete prefill block, then one decode block.
                // The rank order inside each phase is lost.
                self.workers
                    .extend(names.iter().enumerate().map(|(i, name)| {
                        Worker {
                            phase: (names.len() > width)
                                .then(|| if i < width { "prefill" } else { "decode" }.to_owned()),
                            ..Worker::with_backends(name)
                        }
                    }));
            } else {
                // Without phase boundaries a worker may belong to another phase. Only an
                // exclusion shared by all possible workers is definitive.
                let mut sets = BTreeSet::new();
                for name in names {
                    let recorded = Worker::names(name);
                    if recorded.is_empty() {
                        sets.clear();
                        break;
                    }
                    sets.insert(recorded);
                }
                let mut worker = Worker::with_backend_sets(sets, true);
                worker.backend_name_source = (!worker.backends.is_empty()
                    && !physical_observation(entry)
                    && !v1_backend_settings(entry))
                .then_some(BackendNameSource::Declared);
                self.workers.push(worker);
            }
        }
        if let Some(artifacts) = entry["artifacts"].as_array() {
            if !identified {
                // Anonymous captures have no measured rank limits, but can carry complete worker geometry.
                roster::check_measured_workers(artifacts.iter().map(|a| &a["evidence"]))?;
            }
            let mut phase_groups: BTreeMap<Option<&str>, Self> = BTreeMap::new();
            for artifact in artifacts {
                let rank = &artifact["evidence"];
                if rank["kind"].as_str() == Some("worker") {
                    let runtime = rank["runtime"]["version"].as_str().filter(|v| known(v));
                    let collector = collector_version(rank, formal);
                    record(&mut self.version, runtime, "vllm_version")?;
                    record(&mut self.version, collector, "vllm_version")?;
                    self.settings(&rank["resolved_config"], entry)?;
                    if roster::identified_source(entry) {
                        phase_groups
                            .entry(rank["phase"].as_str())
                            .or_default()
                            .worker_groups(&rank["cache"], runtime.or(collector))?;
                    } else {
                        self.measured_groups(&rank["cache"]["groups"])?;
                    }
                }
            }
            // The importer keeps prefill geometry first in a capture of both phases. Mamba
            // block size follows the phase's cache mode. Ranks inside each phase still agree.
            let different_modes = entry
                .pointer("/prefix_caching/prefill/mamba_cache_mode")
                .and_then(Value::as_str)
                .zip(
                    entry
                        .pointer("/prefix_caching/decode/mamba_cache_mode")
                        .and_then(Value::as_str),
                )
                .is_some_and(|(a, b)| a != b);
            let has_prefill = phase_groups.contains_key(&Some("prefill"));
            for (phase, identity) in phase_groups {
                if let Some(mut groups) = identity.recorded_groups {
                    if skip_state_block_size
                        || has_prefill && phase == Some("decode") && different_modes
                    {
                        for group in &mut groups {
                            if group["kind"] == "state" {
                                group.as_object_mut().unwrap().remove("block_size_tokens");
                            }
                        }
                    }
                    self.normalized_groups(&Value::Array(groups))?;
                }
            }
            // The containing runtime memory and this source each describe every executor in it.
            // project_workers also considers versions from workers in the same executor.
            let source_version = entry["runtime"]["version"]
                .as_str()
                .filter(|v| known(v))
                .or_else(|| {
                    entry["backend_version"]
                        .as_str()
                        .filter(|v| formal && known(v))
                })
                .or(memory_version);
            self.workers.extend(Self::project_workers(
                artifacts
                    .iter()
                    .map(|a| &a["evidence"])
                    .filter(|r| matches!(r["kind"].as_str(), Some("worker" | "scheduler"))),
                self.architecture.as_deref(),
                Some(entry),
                source_version,
                false,
            )?);
        }
        let count = self.workers.len() - start;
        if count > 0
            && (complete
                || (entry["source"] == "runtime_observations"
                    && entry["rank_capacities"]
                        .as_array()
                        .is_some_and(|r| r.len() == count)))
        {
            self.rosters.push(self.workers[start..].to_vec());
        }
        if entry["rank_capacities"]
            .as_array()
            .is_some_and(|ranks| ranks.len() > count)
            || (count == 0 && entry["artifacts"].is_array())
        {
            self.workers.push(Worker::default());
        }
        Ok(self.workers.len() != start)
    }

    fn require_bound_phase<'a>(
        phase: Option<&str>,
        mut captured: impl Iterator<Item = Option<&'a str>>,
    ) -> Result<(), AicError> {
        // A complete capture also owns the capacity and scheduler limits for this role.
        if let Some(phase @ ("prefill" | "decode")) = phase
            && !captured.any(|recorded| recorded.is_none_or(|p| p == phase))
        {
            return Err(AicError::InvalidEngineConfig(format!(
                "no bound collection phase for {phase}"
            )));
        }
        Ok(())
    }

    fn collection(
        &mut self,
        entry: &Value,
        capture: Capture,
        selected_phase: Option<&str>,
        memory_version: Option<&str>,
    ) -> Result<bool, AicError> {
        let mut found = self.observation(entry, None, capture, false, memory_version)?;
        if let Some(phases) = roster::bound_phases(entry)? {
            if entry["source"] == "bound_collection_phases" {
                Self::require_bound_phase(selected_phase, phases.keys().map(|p| Some(p.as_str())))?;
            }
            let prefill = entry
                .pointer("/phases/prefill/prefix_caching/prefill/mamba_cache_mode")
                .and_then(Value::as_str);
            let decode = entry
                .pointer("/phases/decode/prefix_caching/decode/mamba_cache_mode")
                .and_then(Value::as_str);
            let different_modes = prefill.zip(decode).is_some_and(|(a, b)| a != b);
            for (phase, snapshot) in phases {
                let before = self.workers.len();
                let rosters_before = self.rosters.len();
                if !self.observation(
                    snapshot,
                    None,
                    capture,
                    phase == "decode" && different_modes,
                    memory_version,
                )? {
                    self.workers.push(Worker::default());
                }
                for rank in self.workers[before..]
                    .iter_mut()
                    .chain(self.rosters[rosters_before..].iter_mut().flatten())
                {
                    rank.phase.get_or_insert_with(|| phase.clone());
                }
                found = true;
            }
        }
        if roster::identified_source(entry) {
            if let Some(ranks) = entry["rank_capacities"].as_array() {
                Self::require_bound_phase(
                    selected_phase,
                    ranks.iter().map(|r| r["phase"].as_str()),
                )?;
            } else if let Some(files) = entry["artifacts"].as_array() {
                let workers = files
                    .iter()
                    .map(|f| &f["evidence"])
                    .filter(|r| r["kind"] == "worker");
                Self::require_bound_phase(selected_phase, workers.map(|r| r["phase"].as_str()))?;
            }
        }
        Ok(found)
    }

    fn worker_groups(&mut self, cache: &Value, version: Option<&str>) -> Result<(), AicError> {
        let Some(groups) = cache["groups"].as_array() else {
            return Ok(());
        };
        if groups.iter().any(|group| {
            group
                .get("extra_retained_tokens")
                .is_some_and(|count| !count.is_null() && count.as_u64() != Some(0))
                || !group["attention_chunk_size"].is_null()
        }) {
            return Err(conflict("unsupported extra/chunk cache retention"));
        }
        let mut names = BTreeSet::new();
        for layer in groups
            .iter()
            .filter_map(|g| g["layer_names"].as_array())
            .flatten()
        {
            if !names.insert(
                layer
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| conflict("cache_groups"))?,
            ) {
                return Err(conflict("cache_groups"));
            }
        }
        // The importer uses the allocation of one shared pool block for every group.
        // spec_page_size_bytes is the page of a single layer or spec, not that allocation.
        let page = cache["allocated_cache_bytes"]
            .as_u64()
            .zip(cache["num_blocks"].as_u64())
            .and_then(|(bytes, count)| {
                (count > 0 && bytes > 0 && bytes % count == 0).then(|| bytes / count)
            });
        let normalized: Vec<_> = groups.iter().map(|g| serde_json::json!({
            "kind":g["kind"], "num_layers":g["layer_names"].as_array().map(Vec::len),
            "block_size_tokens":g["block_size_tokens"], "page_size_bytes":page,
            "sliding_window":g["sliding_window"], "blocks_per_request":g["state"]["blocks_per_request"],
            "prefix_cacheable":version.filter(|v| v.split('+').next() == Some("0.33.0")).and_then(|_| layout::prefix_cacheable(g)),
            "prefill_checkpoint_blocks":g["state"]["num_prefill_checkpoint_blocks"],
            "prefill_checkpoint_alignment":g["state"]["prefill_checkpoint_alignment"],
        })).collect();
        self.normalized_groups(&Value::Array(normalized))
    }

    // A normalized cell or probe records shared-pool geometry. Keep optional fields
    // that its writer actually recorded; older receipts can be augmented with markers.
    fn normalized_groups(&mut self, groups: &Value) -> Result<(), AicError> {
        self.measured_groups(groups)?;
        let Some(groups) = groups.as_array().filter(|g| !g.is_empty()) else {
            return Ok(());
        };
        let saved = self
            .recorded_groups
            .get_or_insert_with(|| vec![Value::Null; groups.len()]);
        if saved.len() != groups.len() {
            return Err(conflict("cache_groups"));
        }
        for (recorded, group) in saved.iter_mut().zip(groups) {
            // A missing sliding window denotes full attention in the normalized profile.
            for field in [
                "kind",
                "num_layers",
                "block_size_tokens",
                "page_size_bytes",
                "sliding_window",
                "blocks_per_request",
                "prefix_cacheable",
                "transfer_bytes_per_block",
                "prefill_checkpoint_blocks",
                "prefill_checkpoint_alignment",
            ] {
                let value = &group[field];
                if value.is_null() && !(field == "sliding_window" && group["kind"] == "attention") {
                    continue;
                }
                if recorded.get(field).is_some_and(|v| v != value) {
                    return Err(conflict(field));
                }
                recorded[field] = value.clone();
            }
        }
        Ok(())
    }

    pub(crate) fn selected_memory(
        &self,
        selected: &Value,
        limits: Option<(Option<u64>, Option<u64>)>,
    ) -> Result<(), AicError> {
        if let Some(fields) = self.recorded_memory.as_object() {
            for (field, value) in fields {
                if field == "kv_cache_bytes_limit" {
                    if selected["kv_cache_bytes"]
                        .as_u64()
                        .zip(value.as_u64())
                        .is_some_and(|(v, l)| v > l)
                    {
                        return Err(conflict("kv_cache_bytes"));
                    }
                    continue;
                }
                let limit = match field.as_str() {
                    "max_num_tokens" => limits.map(|v| v.0),
                    "max_batch_size" => limits.map(|v| v.1),
                    _ => None,
                };
                if matches!(field.as_str(), "max_num_tokens" | "max_batch_size") {
                    if limit.is_some_and(|n| n != value.as_u64()) {
                        return Err(conflict(field));
                    }
                } else if !roster::same_memory_setting(field, &selected[field], value) {
                    return Err(conflict(field));
                }
            }
        }
        Ok(())
    }

    fn check_transfer_widths(&self, groups: &[Value]) -> Result<(), AicError> {
        const FIELD: &str = "transfer_bytes_per_block";
        // Before the transfer writer existed, saved profiles omitted every width even for
        // measurable DS records. Once a profile declares bytes, it must match the whole vector.
        if groups.iter().any(|g| !g[FIELD].is_null())
            && self
                .workers
                .iter()
                .filter_map(|worker| worker.transfer_widths.as_ref())
                .any(|widths| !widths.matches(groups))
        {
            return Err(conflict(FIELD));
        }
        Ok(())
    }

    pub(crate) fn selected_groups(&mut self, groups: &Value) -> Result<(), AicError> {
        if let Some(groups) = groups.as_array() {
            self.check_transfer_widths(groups)?;
        }
        if let Some(page) = self.rank_page_size
            && groups
                .as_array()
                .into_iter()
                .flatten()
                .any(|g| g["page_size_bytes"].as_u64().is_some_and(|n| n != page))
        {
            return Err(conflict("page_size_bytes"));
        }
        if let Some(saved) = &self.recorded_groups {
            let selected = groups
                .as_array()
                .filter(|g| g.len() == saved.len())
                .ok_or_else(|| conflict("cache_groups"))?;
            for (recorded, selected) in saved.iter().zip(selected) {
                if let Some(fields) = recorded.as_object() {
                    for (field, value) in fields {
                        if selected[field] != *value {
                            return Err(conflict(field));
                        }
                    }
                }
            }
        }
        self.measured_groups(groups)
    }

    fn measured_groups(&mut self, groups: &Value) -> Result<(), AicError> {
        self.hybrid_groups |= groups.as_array().is_some_and(|groups| {
            groups
                .iter()
                .any(|g| g["kind"] == "state" || g["sliding_window"].is_u64())
        });
        // The importer records a prefill checkpoint count (including zero) only for Mamba.
        if groups.as_array().is_some_and(|groups| {
            groups
                .iter()
                .any(|g| g["kind"] == "state" && g["prefill_checkpoint_blocks"].is_u64())
        }) {
            self.measured_mamba = true;
            record(
                &mut self.disable_hma,
                Some("false"),
                "disable_hybrid_kv_cache_manager",
            )?;
        }
        Ok(())
    }

    fn probe(
        &mut self,
        entry: &Value,
        selected_phase: Option<&str>,
        memory_version: Option<&str>,
    ) -> Result<(), AicError> {
        self.collection(entry, Capture::Full, selected_phase, memory_version)?;
        let version = entry["schema_version"].as_str();
        let current = version == Some("aisimulate-onboarding-runtime-probe/v2");
        let snapshot = &entry["nixl_observation"];
        if !current
            && (snapshot.get("worker_observations").is_some()
                || snapshot.get("worker_observations_sha256").is_some())
        {
            return Err(roster::invalid());
        }
        if current {
            let recorded = [
                "/runtime_settings/model_config/model",
                "/runtime_settings/model_config/dtype",
                "/runtime_settings/cache_config/cache_dtype",
                "/runtime/version",
            ];
            if recorded.iter().any(|path| {
                !snapshot
                    .pointer(path)
                    .and_then(Value::as_str)
                    .is_some_and(known)
            }) || snapshot["worker_observations"]
                .as_array()
                .is_none_or(Vec::is_empty)
            {
                return Err(AicError::InvalidEngineConfig(
                    "onboarding runtime probe is missing its NIXL observation".into(),
                ));
            }
            roster::validate(
                snapshot,
                snapshot["worker_observations"]
                    .as_array()
                    .ok_or_else(roster::invalid)?,
                self.phase_width,
                self.tp_size,
                None,
                true,
            )?;
            {
                let source = entry["source_artifacts"]
                    .as_array()
                    .and_then(|refs| {
                        refs.iter()
                            .find(|r| r["path"] == entry["observations_index"])
                    })
                    .and_then(|r| r["sha256"].as_str());
                if snapshot["worker_observations_sha256"]
                    != roster::digest(
                        snapshot,
                        source,
                        entry,
                        true,
                        entry.get("observed_resources"),
                    )?
                {
                    return Err(roster::invalid());
                }
            }
        }
        match version {
            Some(
                "aisimulate-onboarding-runtime-probe/v1" | "aisimulate-onboarding-runtime-probe/v2",
            ) => {
                roster::validate_probe(entry)?;
                self.normalized_groups(&entry["observed_resources"]["cache_groups"])?;
                let memory = &entry["observed_resources"]["runtime_memory"];
                let memory_version = self.memory(memory)?.or(memory_version);
                let legacy = entry["schema_version"] == "aisimulate-onboarding-runtime-probe/v1";
                let snapshot = &entry["nixl_observation"];
                if legacy && entry.get("nixl_observation").is_some() && !snapshot.is_object() {
                    return Err(roster::invalid());
                }
                self.observation(
                    snapshot,
                    self.phase_width.filter(|_| legacy),
                    if legacy {
                        Capture::References
                    } else {
                        Capture::BoundReferences
                    },
                    false,
                    memory_version,
                )?;
                if current {
                    let ranks = snapshot["worker_observations"]
                        .as_array()
                        .ok_or_else(roster::invalid)?;
                    Self::require_bound_phase(
                        selected_phase,
                        ranks.iter().map(|r| r["phase"].as_str()),
                    )?;
                }
                if let Some(direct) = parse_provenance(memory["provenance"].as_str())? {
                    self.probe(&direct, selected_phase, memory_version)?;
                }
            }
            Some(other) if other.starts_with(PROBE_FAMILY) => {
                return Err(AicError::InvalidEngineConfig(format!(
                    "unsupported onboarding runtime probe version: {other}"
                )));
            }
            _ => {}
        }
        Ok(())
    }

    pub fn observed(
        recorded_dtype: Option<&str>,
        provenance: &str,
        phase_width: Option<u64>,
        tp_size: Option<u64>,
        architecture: Option<&str>,
    ) -> Result<Self, AicError> {
        Self::observed_for_phase(
            recorded_dtype,
            provenance,
            phase_width,
            tp_size,
            architecture,
            None,
        )
    }

    pub(crate) fn observed_for_phase(
        recorded_dtype: Option<&str>,
        provenance: &str,
        phase_width: Option<u64>,
        tp_size: Option<u64>,
        architecture: Option<&str>,
        selected_phase: Option<&str>,
    ) -> Result<Self, AicError> {
        let mut identity = Self {
            phase_width,
            tp_size,
            architecture: architecture.map(str::to_owned),
            model_dtype: FpmRuntimeMemoryConfig::initialized_model_dtype(recorded_dtype)?,
            ..Self::default()
        };
        let Some(evidence) = parse_provenance(Some(provenance))? else {
            return Ok(identity);
        };
        let launch_tp = positive(&evidence["launch"]["topology"]["tp"]);
        let runtime_tp =
            positive(&evidence["runtime_settings"]["parallel_config"]["tensor_parallel_size"]);
        identity.recorded_tp_size = match (launch_tp, runtime_tp) {
            (Some(a), Some(b)) if a != b => None,
            (a, b) => a.or(b),
        };
        identity.probe(&evidence, selected_phase, None)?;
        identity.recorded_memory = roster::selected_memory(&evidence)?;
        let schema = evidence["schema_version"].as_str().unwrap_or_default();
        let finalized = schema == FINALIZATION;
        if !finalized
            && (schema.starts_with("aisimulate-onboarding-finalization/")
                || (evidence["source_request_id"].is_string()
                    && evidence["source_collection_plan_sha256"].is_string()
                    && evidence["cell_observations"].is_array()))
        {
            return Err(AicError::InvalidEngineConfig(
                "invalid indexed finalization schema".into(),
            ));
        }
        if let Some(probe) = evidence.get("runtime_probe") {
            identity.probe(probe, selected_phase, None)?;
        }
        let format = evidence["observation_provenance"].as_str();
        let capture = match format {
            Some("source_references_v2") => Capture::BoundReferences,
            Some("source_references") => Capture::References,
            Some(other) if other.starts_with("source_references_v") => {
                return Err(AicError::InvalidEngineConfig(
                    "unsupported finalized observation provenance format".into(),
                ));
            }
            _ if finalized && evidence.get("observation_provenance").is_some() => {
                return Err(AicError::InvalidEngineConfig(
                    "unsupported finalized observation provenance format".into(),
                ));
            }
            _ => Capture::Full,
        };
        let bound = capture == Capture::BoundReferences;
        if !bound && evidence.get("worker_observation_digests").is_some() {
            return Err(roster::invalid());
        }
        if capture != Capture::Full
            && evidence["cell_observations"]
                .as_array()
                .is_none_or(Vec::is_empty)
        {
            return Err(roster::invalid());
        }
        let mut digests = Vec::new();
        let mut formal_cells = std::collections::BTreeSet::new();
        let mut indexed_cell = false;
        if let Some(cells) = evidence["cell_observations"].as_array() {
            let measured = finalized
                || bound
                || evidence["capacity_policy"]
                    == "minimum observed request-usable rank-local capacity across compatible cells";
            let mut capacities = Vec::new();
            for cell in cells {
                let memory = &cell["runtime_memory"];
                let memory_version = identity.memory(memory)?;
                let nested = parse_provenance(memory["provenance"].as_str())?.unwrap_or_default();
                if capture != Capture::Full
                    && (!roster::identified_source(&nested)
                        || nested["runtime_settings"]
                            .as_object()
                            .is_none_or(|s| s.is_empty())
                        || nested["artifacts"].as_array().is_none_or(Vec::is_empty))
                {
                    return Err(roster::invalid());
                }
                indexed_cell |= nested["source"] == "runtime_observations";
                if roster::identified_source(&nested) {
                    if measured
                        && let Some(capacity) = roster::record_cell_memory(
                            cell,
                            &nested,
                            if finalized {
                                &evidence["runtime_compatibility"]
                            } else {
                                &Value::Null
                            },
                            &mut identity.recorded_memory,
                        )?
                    {
                        capacities.push(capacity);
                    }
                    if finalized && nested["source"] == "runtime_observations" {
                        roster::validate_formal_index(&nested, &evidence)?;
                    }
                    if capture != Capture::Full
                        && (bound || finalized || evidence["capacity_policy"].is_string())
                    {
                        let groups: Vec<super::FpmCacheGroup> =
                            serde_json::from_value(cell["cache_groups"].clone())
                                .map_err(|_| roster::invalid())?;
                        if groups.is_empty() {
                            return Err(roster::invalid());
                        }
                        for group in groups {
                            group.validate()?;
                        }
                    }
                    identity.normalized_groups(&cell["cache_groups"])?;
                }
                if bound {
                    if nested["source"] == "vllm_initialized_cache" {
                        let id = nested["cell_id"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .ok_or_else(roster::invalid)?;
                        if !formal_cells.insert(id.to_owned()) {
                            return Err(roster::invalid());
                        }
                    }
                    let capacities = nested["rank_capacities"]
                        .as_array()
                        .ok_or_else(roster::invalid)?;
                    roster::validate(
                        &nested,
                        nested["worker_observations"]
                            .as_array()
                            .ok_or_else(roster::invalid)?,
                        phase_width,
                        tp_size,
                        Some(capacities),
                        true,
                    )?;
                    digests.push(roster::digest(
                        &nested,
                        roster::cell_source(&nested),
                        &evidence,
                        false,
                        Some(cell),
                    )?);
                }
                if nested.get("nixl_observation").is_some()
                    || nested["schema_version"]
                        .as_str()
                        .is_some_and(|s| s.starts_with(PROBE_FAMILY))
                {
                    identity.probe(&nested, selected_phase, memory_version)?;
                } else if !identity.collection(&nested, capture, selected_phase, memory_version)? {
                    identity.workers.push(Worker::default());
                }
            }
            if let Some(&minimum) = capacities.iter().min() {
                if capacities.len() == cells.len() {
                    identity.recorded_memory["kv_cache_bytes"] = Value::from(minimum);
                } else {
                    roster::retain_bound(&mut identity.recorded_memory, Some(minimum));
                }
            }
        }
        if finalized
            && (indexed_cell
                || evidence.get("runtime_compatibility").is_some()
                || evidence.get("runtime_probe").is_some())
        {
            let source = evidence["runtime_compatibility"]["source_observations_index"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or_else(roster::invalid)?;
            let probe = &evidence["runtime_probe"];
            if !matches!(
                probe["schema_version"].as_str(),
                Some(
                    "aisimulate-onboarding-runtime-probe/v1"
                        | "aisimulate-onboarding-runtime-probe/v2"
                )
            ) || probe["observations_index"].as_str() != Some(source)
            {
                return Err(roster::invalid());
            }
        }
        if bound {
            if digests.is_empty() {
                return Err(roster::invalid());
            }
            let mut expected = evidence["worker_observation_digests"]
                .as_array()
                .ok_or_else(roster::invalid)?
                .iter()
                .map(|v| v.as_str().ok_or_else(roster::invalid))
                .collect::<Result<Vec<_>, _>>()?;
            expected.sort_unstable();
            if expected != Self::bound_cell_digests(digests)? {
                return Err(roster::invalid());
            }
        }
        // Only repeated observations of the same measured worker constrain one another. A
        // historical record without DP coordinates can identify its worker on a DP=1 row.
        let single_dp = phase_width.is_some() && phase_width == tp_size;
        let mut observations = BTreeMap::<_, Vec<_>>::new();
        for worker in &identity.workers {
            if let Some(key) = worker.coordinate(single_dp) {
                observations.entry(key).or_default().push(worker);
            }
        }
        let mut by_rank = BTreeMap::new();
        for (key, mut records) in observations {
            // Keep the declaration across missing or differently ordered physical cells.
            records.sort_by_key(|w| w.backend_name_source != Some(BackendNameSource::Declared));
            let mut combined = records[0].clone();
            for worker in &records[1..] {
                combined.combine(worker)?;
            }
            combined.bind_declared_classes(&records)?;
            by_rank.insert(key, combined);
        }
        for worker in identity
            .workers
            .iter_mut()
            .chain(identity.rosters.iter_mut().flatten())
        {
            if let Some(matched) = worker.coordinate(single_dp).and_then(|k| by_rank.get(&k)) {
                let packed = (!worker.backends.is_empty() && worker.backends != matched.backends)
                    .then(|| worker.backends.clone());
                let recorded = std::mem::take(&mut worker.recorded_backend_sets);
                let classes = worker.backend_class_count;
                let groups = worker.backend_class_groups;
                let selected = worker.backend_selected_names;
                let name_source = worker.backend_name_source;
                // Direct cells share the bound class count. Retain the original
                // physical evidence as well, including when allocation bounds
                // are too large to enumerate every possible wire.
                let keep_separate = !worker.backends.is_empty()
                    && (name_source != Some(BackendNameSource::Declared)
                        || recorded.len() != 1
                        || matched.backend_name_source != Some(BackendNameSource::Declared));
                worker.clone_from(matched);
                if keep_separate {
                    worker.recorded_backend_sets = recorded;
                    worker.backend_class_count = classes;
                    worker.backend_class_groups = groups;
                    worker.backend_selected_names = selected;
                    worker.backend_name_source = name_source;
                    worker.declared_class_wires = None;
                    worker.packed_backends = packed;
                }
            }
        }
        Ok(identity)
    }

    fn nemotron_attention_regions(&self) -> Option<layout::LayerRegions> {
        let measured = self
            .metadata
            .registered_layers
            .as_ref()
            .and_then(|names| layout::nemotron_owners(names, "mixer.attn"));
        let Some(logical) = self.metadata.nemotron_attention_layers.as_ref() else {
            return measured;
        };
        let states = self.metadata.nemotron_state_regions.as_ref();
        let single_full_group = self.recorded_groups.as_deref().is_some_and(|groups| {
            matches!(groups, [g] if g["kind"] == "attention" && g["sliding_window"].is_null()
                && g["num_layers"].as_u64() == Some(logical.len() as u64))
        });
        let layer_major = self.workers.iter().any(|worker| {
            worker
                .gpu_cache_layout
                .as_ref()
                .is_some_and(|layout| layout.names().iter().all(|name| name.starts_with('L')))
        });
        let positions = logical.iter().copied().collect();
        let mut owners = if single_full_group
            && layer_major
            && states.is_some_and(|s| s.first_possible().is_none())
        {
            // The only full-attention group allocates a distinct layer-major region per layer.
            layout::LayerRegions::exact(positions)
        } else {
            layout::LayerRegions::new(positions, states.and_then(|r| r.first_possible()))
        };
        if let Some(measured) = measured {
            owners.merge(&measured);
        }
        Some(owners)
    }

    fn configured_rank_heads(&self) -> Option<HeadGeometry> {
        let mut heads = self
            .metadata
            .uniform_attention
            .as_ref()?
            .rank_heads(self.tp_size?, self.architecture.as_deref())?;
        if heads.possible_heads.is_some() {
            for layer in self.metadata.layer_heads.values() {
                heads.constrain_choices(layer);
            }
        }
        Some(heads)
    }

    fn nemotron_decoder(&self) -> bool {
        self.metadata
            .uniform_attention
            .as_ref()
            .filter(|heads| heads.ordered_architecture)
            .and_then(|heads| heads.architecture.as_deref())
            .or(self.architecture.as_deref())
            .and_then(Decoder::from_name)
            == Some(Decoder::NemotronH)
    }

    pub fn select(
        &mut self,
        phase: &str,
        backend: Option<&str>,
        precision: Option<&str>,
        modeled_version: Option<&str>,
        recorded_version: Option<&str>,
        prefix_caching: bool,
    ) -> Result<(), AicError> {
        if self.measured_mamba {
            for worker in self
                .workers
                .iter_mut()
                .chain(self.rosters.iter_mut().flatten())
            {
                worker.requires_hma = true;
            }
        }
        if matches!(phase, "prefill" | "decode")
            || self
                .workers
                .iter()
                .any(|w| w.phase.as_deref() == Some(phase))
        {
            // Historical workers without a phase can serve either role.
            let selected = |w: &Worker| w.phase.as_deref().is_none_or(|p| p == phase);
            self.workers.retain(selected);
            for roster in &mut self.rosters {
                roster.retain(selected);
            }
        }
        for worker in &self.workers {
            self.metadata.merge(&worker.metadata)?;
        }
        if self.nemotron_decoder() {
            if self
                .metadata
                .nemotron_state_regions
                .as_ref()
                .is_some_and(|r| r.missing(r).is_some())
            {
                return Err(conflict("Mamba layer positions"));
            }
            let positions = std::mem::take(&mut self.metadata.hybrid_attention_positions);
            for layers in positions {
                if self
                    .metadata
                    .nemotron_attention_layers
                    .get_or_insert_with(|| layers.clone())
                    != &layers
                {
                    return Err(conflict("attention layer positions"));
                }
            }
            if (self.metadata.uniform_attention.is_some()
                || self.metadata.nemotron_attention_layers.is_some())
                && self
                    .recorded_groups
                    .iter()
                    .flatten()
                    .any(|group| group["kind"] == "convolution")
            {
                return Err(conflict("NemotronH cache_groups"));
            }
            if let Some(logical) = &self.metadata.nemotron_attention_layers {
                let invalid_layer = self
                    .metadata
                    .layer_heads
                    .keys()
                    .filter_map(|name| {
                        name.strip_prefix("model.layers.")?
                            .strip_suffix(".mixer.attn")?
                            .parse::<usize>()
                            .ok()
                    })
                    .any(|index| logical.binary_search(&index).is_err());
                // A native PP1 worker owns every attention layer. Several layers may share one
                // registered allocation, but the worker lists each logical layer in one group.
                let mut counts = [0_u64; 2];
                let mut complete = self.complete_pp1_groups && self.recorded_groups.is_some();
                for group in self.recorded_groups.iter().flatten() {
                    let index = match group["kind"].as_str() {
                        Some("attention") => 0,
                        Some("state") => 1,
                        _ => {
                            complete = false;
                            continue;
                        }
                    };
                    if let Some(n) = group["num_layers"].as_u64() {
                        counts[index] = counts[index]
                            .checked_add(n)
                            .ok_or_else(|| conflict("cache_groups"))?;
                    } else {
                        complete = false;
                    }
                }
                let mismatched = |count, expected: usize| {
                    count > expected as u64 || complete && count != expected as u64
                };
                if self.metadata.configured_state_layers.len() > 1
                    || self
                        .metadata
                        .configured_state_layers
                        .first()
                        .is_some_and(|layers| {
                            mismatched(counts[1], layers.len())
                                || self
                                    .metadata
                                    .measured_state_layers
                                    .iter()
                                    .any(|i| layers.binary_search(i).is_err())
                        })
                {
                    return Err(conflict("Mamba layer positions"));
                }
                if invalid_layer || mismatched(counts[0], logical.len()) {
                    return Err(conflict("attention layer positions"));
                }
            }
            if self
                .nemotron_attention_regions()
                .is_some_and(|owners| owners.missing(&owners).is_some())
            {
                return Err(conflict("attention layer positions"));
            }
        }
        if let Some(configured) = self.configured_rank_heads() {
            if configured
                .possible_heads
                .as_ref()
                .is_some_and(BTreeSet::is_empty)
            {
                return Err(conflict("num_kv_heads and head_size"));
            }
            for layer in self.metadata.layer_heads.values() {
                if let Some((field, _, _)) = configured.mismatch(layer) {
                    return Err(conflict(field));
                }
            }
        }
        if matches!(phase, "prefill" | "decode") && self.metadata.speculative == Some(true) {
            return Err(AicError::InvalidEngineConfig(
                "grouped FPM cache requires vLLM without speculative decoding".into(),
            ));
        }
        self.rosters
            .retain(|r| !r.is_empty() && self.phase_width.is_some_and(|n| r.len() as u64 == n));
        if self.rosters.len() > 1
            && self
                .rosters
                .iter()
                .flatten()
                .any(|w| w.tp_rank.is_none() || w.dp_rank.is_none())
        {
            let slots = self.rosters[0].len();
            let tp = self.tp_size.unwrap_or(slots as u64).max(1);
            let rosters: Vec<_> = self.rosters.iter().map(Vec::as_slice).collect();
            if !roster::backends_fit(&rosters, slots, |w, i| {
                w.tp_rank.is_none_or(|t| t == i as u64 % tp)
                    && w.dp_rank.is_none_or(|d| d == i as u64 / tp)
            }) {
                return Err(conflict("attention_backend"));
            }
            if rosters.iter().flat_map(|r| r.iter()).any(|w| {
                w.kv_cache_layout.is_some()
                    || w.gpu_cache_layout.is_some()
                    || w.use_mla.is_some()
                    || w.permit_permute.is_some()
                    || w.host_buffer.is_some()
            }) && !roster::workers_fit(&rosters)
            {
                return Err(conflict("kv_cache_layout or worker settings"));
            }
        }
        if self.workers.iter().any(|w| w.requires_hma) {
            record(
                &mut self.disable_hma,
                Some("false"),
                "disable_hybrid_kv_cache_manager",
            )?;
        }
        self.workers
            .iter()
            .try_for_each(Worker::check_registration_buffer)?;
        self.engines =
            layout::Deployment::from_workers(&self.workers, self.phase_width, self.tp_size)?;
        self.workers.sort_unstable();
        self.workers.dedup();
        if let Some(name) = backend.filter(|s| known(s) && !s.eq_ignore_ascii_case("auto")) {
            let name = name.to_ascii_lowercase();
            if self
                .workers
                .iter()
                .any(|w| !w.backends.is_empty() && !w.backends.contains(&name))
            {
                return Err(conflict("attention_backend"));
            }
            self.attention_backend = Some(name);
        }
        self.modeled_version = modeled_version.filter(|s| known(s)).map(str::to_owned);
        record(&mut self.version, recorded_version, "vllm_version")?;
        self.check_version(recorded_version, prefix_caching)?;
        let physical = |value: &str| {
            if value.trim().eq_ignore_ascii_case("auto") {
                self.model_dtype.as_deref().and_then(canonical_cache_dtype)
            } else {
                canonical_cache_dtype(value)
            }
        };
        let observed = self.kv_cache_dtype.as_deref().and_then(physical);
        let declared = precision.filter(|s| known(s)).and_then(physical);
        if observed
            .as_ref()
            .zip(declared.as_ref())
            .is_some_and(|(a, b)| a != b)
        {
            return Err(conflict("kv_cache_dtype"));
        }
        self.physical_kv_dtype = observed.or(declared);
        Ok(())
    }

    pub(crate) fn check_version(
        &self,
        recorded_version: Option<&str>,
        prefix_caching: bool,
    ) -> Result<(), AicError> {
        if let (Some(actual), Some(modeled)) =
            (self.version.as_deref(), self.modeled_version.as_deref())
            && !FpmRuntimeMemoryConfig::matches_grouped_version(actual, modeled, prefix_caching)
        {
            let field = if recorded_version.is_some() {
                "runtime_memory.runtime_framework_version"
            } else {
                "observed vllm_version"
            };
            return Err(AicError::InvalidEngineConfig(format!(
                "grouped FPM cache P/D requires {field} ({actual}) to equal the deployment's backend_version ({modeled})"
            )));
        }
        Ok(())
    }

    fn checks_handshake(&self, decode: &Self, mode: TransferMode) -> bool {
        match mode {
            TransferMode::Push => {
                self.metadata.enforce_handshake_compat != Some(false)
                    || decode.metadata.enforce_handshake_compat != Some(false)
            }
            TransferMode::Pull => decode.metadata.enforce_handshake_compat != Some(false),
        }
    }

    pub fn mismatch(&self, decode: &Self) -> Option<(&'static str, String, String)> {
        let mode = self
            .metadata
            .transfer_mode
            .or(decode.metadata.transfer_mode);
        // The converter's global head size is a hash field. The actual registered rank
        // dimensions can differ from it and are checked below even with the hash disabled.
        let check_head_size = mode.is_none_or(|m| self.checks_handshake(decode, m));
        if let Some(field) = self
            .metadata
            .possible_mismatch(&decode.metadata, check_head_size)
        {
            return Some(field);
        }
        if let (Some(a), Some(b)) = (self.metadata.transfer_mode, decode.metadata.transfer_mode)
            && a != b
        {
            return Some(("transfer_mode", format!("{a:?}"), format!("{b:?}")));
        }
        if let (Some(a), Some(b)) = (
            self.metadata.num_hidden_layers,
            decode.metadata.num_hidden_layers,
        ) && a != b
        {
            return Some(("num_hidden_layers", a.to_string(), b.to_string()));
        }
        if let Some(difference) = self
            .metadata
            .model_heads
            .mismatch(&decode.metadata.model_heads)
            .filter(|(field, _, _)| *field != "head_size" || check_head_size)
        {
            return Some(difference);
        }
        if let (Some(a), Some(b)) = (
            &self.metadata.registered_layers,
            &decode.metadata.registered_layers,
        ) && a != b
        {
            return Some(("cache region names", format!("{a:?}"), format!("{b:?}")));
        }
        if self.nemotron_decoder() && decode.nemotron_decoder() {
            let attention = (
                self.nemotron_attention_regions(),
                decode.nemotron_attention_regions(),
            );
            for (field, suffix, local, remote) in [
                (
                    "attention layer positions",
                    "mixer.attn",
                    attention.0.as_ref(),
                    attention.1.as_ref(),
                ),
                (
                    "Mamba layer positions",
                    "mixer",
                    self.metadata.nemotron_state_regions.as_ref(),
                    decode.metadata.nemotron_state_regions.as_ref(),
                ),
            ] {
                if let (Some(a), Some(b)) = (local, remote) {
                    for (required, possible, transpose) in [(a, b, false), (b, a, true)] {
                        if let Some(i) = required.missing(possible) {
                            let name = format!("model.layers.{i}.{suffix}");
                            let absent = "absent".to_owned();
                            return Some(if transpose {
                                (field, absent, name)
                            } else {
                                (field, name, absent)
                            });
                        }
                    }
                }
            }
        }
        if self.tp_size.is_some() && self.tp_size == decode.tp_size {
            let prefill_heads = self.configured_rank_heads();
            let decode_heads = decode.configured_rank_heads();
            if let Some(difference) = prefill_heads
                .as_ref()
                .zip(decode_heads.as_ref())
                .and_then(|(a, b)| a.mismatch(b))
            {
                return Some(difference);
            }
            for (expected, peer, transpose) in
                [(prefill_heads, decode, false), (decode_heads, self, true)]
            {
                if let Some(mut expected) = expected {
                    for observed in peer.metadata.layer_heads.values() {
                        if let Some((field, a, b)) = expected.mismatch(observed) {
                            return Some(if transpose {
                                (field, b, a)
                            } else {
                                (field, a, b)
                            });
                        }
                        if expected.possible_heads.is_some() {
                            expected.constrain_choices(observed);
                        }
                    }
                }
            }
            for (layer, a) in &self.metadata.layer_heads {
                if let Some(b) = decode.metadata.layer_heads.get(layer)
                    && let Some(difference) = a.mismatch(b)
                {
                    return Some(difference);
                }
            }
        }
        if let (Some(a), Some(b)) = (&self.model, &decode.model)
            && a != b
            && !(self.model_aliases.is_empty() && decode.model_aliases.contains(a)
                || decode.model_aliases.is_empty() && self.model_aliases.contains(b))
        {
            return Some(("model", a.clone(), b.clone()));
        }
        for (field, a, b) in [
            (
                "kv_cache_dtype",
                &self.physical_kv_dtype,
                &decode.physical_kv_dtype,
            ),
            (
                "attention_backend",
                &self.attention_backend,
                &decode.attention_backend,
            ),
            ("model_dtype", &self.model_dtype, &decode.model_dtype),
            ("vllm_version", &self.version, &decode.version),
            (
                "disable_hybrid_kv_cache_manager",
                &self.disable_hma,
                &decode.disable_hma,
            ),
        ] {
            if let (Some(a), Some(b)) = (a, b)
                && a != b
            {
                return Some((field, a.clone(), b.clone()));
            }
        }
        if mode != Some(TransferMode::Push) {
            return self.worker_mismatch(decode, mode, layout::ALL);
        }
        let workers = self.workers.iter().chain(&decode.workers);
        let only_mla = workers
            .clone()
            .filter(|w| w.has_layout())
            .all(|w| w.single_head_mla);
        let common = workers.fold(layout::ALL, |domain, w| {
            domain & layout::push_gpu(w, only_mla)
        });
        // Every route must work under the same physical order and its corresponding hash.
        let mut mismatch = None;
        for class in [layout::LAYER_FIRST, layout::BLOCK_FIRST] {
            let layouts = common & class;
            if layouts != 0 {
                let conflict = self.worker_mismatch(decode, mode, layouts)?;
                if mismatch.is_none() || conflict.0 == "attention_backend" {
                    mismatch = Some(conflict);
                }
            }
        }
        Some(mismatch.unwrap_or_else(|| {
            (
                "kv_cache_layout",
                "prefill workers".into(),
                "decode workers".into(),
            )
        }))
    }

    fn identified_tp_size(&self) -> Option<u64> {
        if let Some(tp) = self.tp_size.or(self.recorded_tp_size) {
            return Some(tp);
        }
        // The selected row can state only TP × DP. Coordinates prove the
        // factors when their lower bounds already account for the entire row.
        let width = self.phase_width?;
        let (mut tp, mut dp) = (0, 0);
        for worker in &self.workers {
            if let (Some(_), Some(t), Some(d)) = (&worker.phase, worker.tp_rank, worker.dp_rank) {
                tp = tp.max(t.checked_add(1)?);
                dp = dp.max(d.checked_add(1)?);
            }
        }
        (tp > 0 && tp.checked_mul(dp)? == width).then_some(tp)
    }

    fn worker_mismatch(
        &self,
        decode: &Self,
        mode: Option<TransferMode>,
        layouts: u8,
    ) -> Option<(&'static str, String, String)> {
        // Equal-TP transfer maps rank i to rank i. For old summaries with no coordinates,
        // a conflict still follows when an observed worker cannot match any peer, in either direction.
        fn has_no_peer(
            local: &[Worker],
            remote: &[Worker],
            excludes: impl Fn(&Worker, &Worker) -> bool,
            same_route: impl Fn(u64, u64) -> bool,
        ) -> bool {
            local.iter().any(|worker| {
                let mut compared = false;
                for peer in remote {
                    if worker
                        .tp_rank
                        .zip(peer.tp_rank)
                        .is_some_and(|(p, d)| !same_route(p, d))
                    {
                        continue;
                    }
                    compared = true;
                    if !excludes(worker, peer) {
                        return false;
                    }
                }
                compared
            })
        }
        // An anonymous local rank conflicts when every possible route has a
        // mandatory conflicting peer, even if some ranks were not observed.
        fn all_routes_exclude(
            local: &[Worker],
            peers: &[Worker],
            (peer_tp, ranks_per_route): (u64, u64),
            excludes: impl Fn(&Worker, &Worker) -> bool,
        ) -> bool {
            let routes = peer_tp / ranks_per_route;
            peers.len() as u64 >= routes
                && local.iter().filter(|w| w.tp_rank.is_none()).any(|w| {
                    peers
                        .iter()
                        .filter_map(|p| {
                            p.tp_rank
                                .or((peer_tp == 1).then_some(0))
                                .filter(|&r| r < peer_tp && excludes(w, p))
                                .map(|rank| rank / ranks_per_route)
                        })
                        .collect::<BTreeSet<_>>()
                        .len() as u64
                        == routes
                })
        }
        let push = mode == Some(TransferMode::Push);
        let prefill_tp = self.identified_tp_size();
        let decode_tp = decode.identified_tp_size();
        let factors = prefill_tp
            .zip(decode_tp)
            .and_then(|(p, d)| {
                let narrow = p.min(d);
                (narrow > 0 && p.max(d).is_multiple_of(narrow)).then(|| (p / narrow, d / narrow))
            })
            .unwrap_or((1, 1));
        let same_route = |p, d| p / factors.0 == d / factors.1;
        let bound_tp = match (prefill_tp, decode_tp) {
            (Some(a), Some(b)) if a != b => None,
            _ => prefill_tp.or(decode_tp).filter(|&tp| tp > 0),
        };
        let tp = bound_tp.filter(|_| prefill_tp.is_some() && decode_tp.is_some());
        let p_size = prefill_tp.or(bound_tp);
        let d_size = decode_tp.or(bound_tp);
        let incompatible = |test: &dyn Fn(&Worker, &Worker) -> bool| {
            let rank = |w: &Worker, tp| w.tp_rank.or((tp == Some(1)).then_some(0));
            if self.workers.iter().any(|p| {
                decode.workers.iter().any(|d| {
                    rank(p, p_size)
                        .zip(rank(d, d_size))
                        .is_some_and(|(p_rank, d_rank)| same_route(p_rank, d_rank) && test(p, d))
                })
            }) {
                return true;
            }
            // At TP > 1 a partial capture may omit the true peer of an anonymous worker.
            // A full peer roster can still prove that every possible placement conflicts.
            if let Some((p, d)) = p_size
                .zip(d_size)
                .filter(|&(p, d)| p.min(d) > 0 && p.max(d) > 1)
            {
                all_routes_exclude(&self.workers, &decode.workers, (d, factors.1), test)
                    || all_routes_exclude(&decode.workers, &self.workers, (p, factors.0), |d, p| {
                        test(p, d)
                    })
                    || decode
                        .rosters
                        .iter()
                        .any(|r| has_no_peer(&self.workers, r, test, same_route))
                    || self.rosters.iter().any(|r| {
                        has_no_peer(
                            &decode.workers,
                            r,
                            |d, p| test(p, d),
                            |d, p| same_route(p, d),
                        )
                    })
            } else {
                has_no_peer(&self.workers, &decode.workers, test, same_route)
                    || has_no_peer(
                        &decode.workers,
                        &self.workers,
                        |d, p| test(p, d),
                        |d, p| same_route(p, d),
                    )
            }
        };
        if self
            .workers
            .iter()
            .chain(&decode.workers)
            .any(|w| w.packed_mla_members.is_some() || w.gpu_mla_pages.is_some())
        {
            let pages = |p: &Worker, d: &Worker| {
                layout::packed_members_conflict(p, d, (layouts, layouts), push)
            };
            if incompatible(&pages) {
                return Some(("packed MLA member pages", "prefill".into(), "decode".into()));
            }
        }
        // Push receives on prefill and also handshakes on decode before sending
        // its registration. Pull receives on decode and always hashes the first backend.
        let checked = mode.filter(|&m| self.checks_handshake(decode, m));
        if checked.is_some() {
            for (field, left, right) in [
                (
                    "initialized model",
                    &self.initialized_model,
                    &decode.initialized_model,
                ),
                (
                    "kv_cache_dtype",
                    &self.kv_cache_dtype,
                    &decode.kv_cache_dtype,
                ),
            ] {
                if let (Some(left), Some(right)) = (left, right)
                    && left != right
                {
                    return Some((field, left.clone(), right.clone()));
                }
            }
        }
        let rule = match self
            .version
            .as_deref()
            .or(decode.version.as_deref())
            .or(self.modeled_version.as_deref())
            .or(decode.modeled_version.as_deref())
            .map(FpmRuntimeMemoryConfig::modeled_release)
        {
            Some("0.31.0") => BackendNameRule::DistinctClasses,
            Some("0.32.0" | "0.33.0") => BackendNameRule::DistinctNames,
            _ => BackendNameRule::Unspecified,
        };
        for (role, peer) in [(self, decode), (decode, self)] {
            if let Some(name) = &role.attention_backend
                && let Some(rank) = peer.workers.iter().find(|worker| {
                    !worker.backends.is_empty()
                        && (mode.is_none() || worker.selected_names_known(rule))
                        && !worker.backends.contains(name)
                })
            {
                return Some((
                    "attention_backend",
                    name.clone(),
                    rank.backends.join(" or "),
                ));
            }
        }
        let excludes_backend = |p: &Worker, d: &Worker| {
            if checked != Some(TransferMode::Push) {
                return p.excludes_first(
                    d,
                    checked == Some(TransferMode::Pull),
                    if mode.is_some() {
                        rule
                    } else {
                        BackendNameRule::Unspecified
                    },
                );
            }
            // Without a bound topology or layout on either observation, a measurement
            // from an unrelated worker cannot determine this pair's handshake.
            let orders = if tp.is_none() && !p.has_layout() && !d.has_layout() {
                layout::ALL
            } else {
                layouts
            };
            (orders & layout::LAYER_FIRST == 0 || p.excludes_first(d, true, rule))
                && (orders & layout::BLOCK_FIRST == 0 || p.excludes_packed(d, rule))
        };
        if incompatible(&excludes_backend) {
            return Some((
                "attention_backend",
                "prefill workers".into(),
                "decode workers".into(),
            ));
        }
        let version = decode
            .version
            .as_deref()
            .or(decode.modeled_version.as_deref())
            .map(FpmRuntimeMemoryConfig::modeled_release);
        // Pull performs the full handshake on decode. Push performs it on prefill and does
        // not run Pull's receive-side cache permutation. Model Push with one common GPU layout.
        let (remote, local) = if push { (decode, self) } else { (self, decode) };
        let (remote_tp, local_tp) = if push {
            (d_size, p_size)
        } else {
            (p_size, d_size)
        };
        let no_repack = push
            || local.hybrid_groups
                && [self.disable_hma.as_deref(), decode.disable_hma.as_deref()]
                    .contains(&Some("false"));
        let excludes = |p: &Worker, d: &Worker| {
            if push {
                !layout::routable(&[d], &[p], version, no_repack, layouts)
            } else {
                p.excludes_layout(d, version, no_repack)
            }
        };
        if incompatible(&excludes)
            || (bound_tp.is_some_and(|tp| tp > 1) || factors != (1, 1))
                && !layout::partial_receivers_fit(
                    [
                        (
                            &remote.workers,
                            remote_tp.is_some() && remote.phase_width == remote_tp,
                        ),
                        (
                            &local.workers,
                            local_tp.is_some() && local.phase_width == local_tp,
                        ),
                    ],
                    version,
                    no_repack,
                    layouts,
                )
        {
            return Some((
                "kv_cache_layout",
                "prefill workers".into(),
                "decode workers".into(),
            ));
        }
        let route_factors = if push {
            (factors.1, factors.0)
        } else {
            factors
        };
        if (tp.is_some() || factors != (1, 1))
            && !layout::engines_routable(
                &remote.engines,
                &local.engines,
                route_factors,
                version,
                no_repack,
                layouts,
                push,
            )
        {
            return Some((
                "kv_cache_layout",
                "prefill engines".into(),
                "decode engines".into(),
            ));
        }
        let hash_layouts = checked.map(|m| {
            if m == TransferMode::Pull {
                layout::LAYER_FIRST
            } else {
                layouts
            }
        });
        let cross_tp_check = hash_layouts
            .filter(|_| factors != (1, 1))
            .map(|layouts| (layouts, rule));
        if cross_tp_check.is_some_and(|check| {
            // Pull and layer-outer Push use only the first-backend hash.
            // Complete captures use the roster solver below.
            let partial_first_backend_routes = p_size
                .zip(d_size)
                .filter(|_| {
                    check.0 != 0
                        && check.0 & !layout::LAYER_FIRST == 0
                        && self.rosters.is_empty()
                        && decode.rosters.is_empty()
                })
                .map(|(p, d)| p.min(d));
            let workers = [
                (&self.workers, p_size, factors.0),
                (&decode.workers, d_size, factors.1),
            ]
            .into_iter()
            .flat_map(|(workers, tp, factor)| {
                workers.iter().map(move |worker| {
                    (
                        tp.and_then(|tp| worker.observed_tp_route(tp, factor)),
                        worker,
                    )
                })
            });
            !roster::partial_routed_backends_fit(workers, check, partial_first_backend_routes)
        }) {
            return Some((
                "attention_backend",
                "prefill workers".into(),
                "decode workers".into(),
            ));
        }
        if let Some(tp) = bound_tp
            && checked.is_some()
        {
            // Equal-TP handoff lets either executor establish the width of an identified slot.
            // Only complete rosters below may constrain placement of anonymous workers.
            let mut known = BTreeMap::<_, Vec<_>>::new();
            for (role, workers) in [("prefill", &self.workers), ("decode", &decode.workers)] {
                for worker in workers {
                    if worker.phase.as_deref() == Some(role)
                        && worker.dp_rank.is_some()
                        && !worker.backends.is_empty()
                        && let Some(rank) = worker
                            .tp_rank
                            .or_else(|| (tp == 1).then_some(0))
                            .filter(|r| *r < tp)
                    {
                        known
                            .entry(rank)
                            .or_default()
                            .push(std::slice::from_ref(worker));
                    }
                }
            }
            if known.values().any(|workers| {
                workers.len() > 1 && !roster::handoff_backends_fit(workers, 1, hash_layouts, rule)
            }) {
                return Some((
                    "attention_backend",
                    "prefill workers".into(),
                    "decode workers".into(),
                ));
            }
        }
        if let Some(tp) = tp.filter(|_| !(self.rosters.is_empty() && decode.rosters.is_empty())) {
            for slot in 0..tp {
                let at_slot =
                    |w: &&Worker| w.tp_rank == Some(slot) || (tp == 1 && w.tp_rank.is_none());
                let p: Vec<_> = remote.workers.iter().filter(at_slot).collect();
                let d: Vec<_> = local.workers.iter().filter(at_slot).collect();
                // A missing prefill observation leaves one freely chosen, immutable layout.
                // A missing decode observation also leaves the MLA exemption possible.
                if (p.len() > 1 || d.len() > 1)
                    && !layout::routable(&p, &d, version, no_repack, layouts)
                {
                    return Some((
                        "kv_cache_layout",
                        "prefill workers".into(),
                        "decode workers".into(),
                    ));
                }
            }
            let rosters: Vec<_> = self
                .rosters
                .iter()
                .chain(&decode.rosters)
                .map(Vec::as_slice)
                .collect();
            if !roster::handoff_backends_fit(
                &rosters,
                tp as usize,
                hash_layouts,
                if mode.is_some() {
                    rule
                } else {
                    BackendNameRule::Unspecified
                },
            ) {
                return Some((
                    "attention_backend",
                    "prefill workers".into(),
                    "decode workers".into(),
                ));
            }
        }
        if let Some((p, d)) = prefill_tp
            .zip(decode_tp)
            .filter(|_| tp.is_some() || factors != (1, 1))
            && let Some(field) = layout::anonymous_layout_mismatch(
                [self, decode],
                [p as usize, d as usize],
                layouts,
                push,
                version,
                no_repack,
                layout::RouteBackendChecks {
                    pair_fits: |a: &Worker, b: &Worker| !excludes_backend(a, b),
                    handshake: cross_tp_check,
                },
            )
        {
            return Some((field, "prefill workers".into(), "decode workers".into()));
        }
        if factors != (1, 1) {
            // The roster solver above uses rank groups for unequal TP. A
            // one-to-one worker pairing below would impose the wrong routes.
            return None;
        }
        for p in &self.rosters {
            for d in &decode.rosters {
                // With unequal DP populations there is no one-to-one mapping of the full worker
                // sets. Exact TP coordinates have already been checked above.
                if p.len() != d.len() || p.iter().chain(d).all(|w| w.tp_rank.is_some()) {
                    continue;
                }
                let compatible = |a: &Worker, b: &Worker| {
                    (a.tp_rank.is_none() || b.tp_rank.is_none() || a.tp_rank == b.tp_rank)
                        && !excludes_backend(a, b)
                };
                if !roster::can_pair(p, d, |a, b| {
                    compatible(a, b)
                        && !excludes(a, b)
                        && !layout::packed_members_conflict(a, b, (layouts, layouts), push)
                }) {
                    let field =
                        if roster::can_pair(p, d, |a, b| compatible(a, b) && !excludes(a, b)) {
                            "packed MLA member pages"
                        } else if roster::can_pair(p, d, compatible) {
                            "kv_cache_layout"
                        } else {
                            "attention_backend"
                        };
                    return Some((field, "prefill workers".into(), "decode workers".into()));
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn observe(evidence: Value, phase: &str) -> NixlIdentity {
        let mut identity =
            NixlIdentity::observed(None, &evidence.to_string(), None, None, None).unwrap();
        identity
            .select(phase, None, None, None, None, false)
            .unwrap();
        identity
    }

    fn legacy_probe(names: Value) -> Value {
        let sources = ["observations.json", "launch.json", "model-config.json"]
            .map(|file| json!({"path":format!("x/{file}"),"sha256":"0".repeat(64)}));
        json!({"schema_version":"aisimulate-onboarding-runtime-probe/v1",
            "checkpoint":"checkpoint","configuration":"tp1","observations_index":"x/observations.json",
            "source_artifacts":sources,
            "model_metadata":{},"user_overrides":{},
            "observed_resources":{"cache_layout":"grouped","runtime_memory":{"kv_cache_bytes":64},
                "cache_groups":[{"name":"full","kind":"attention","num_layers":1,"block_size_tokens":16,"page_size_bytes":64}]},
            "nixl_observation":{"worker_attention_backends":names}})
    }

    fn artifacts(names: &[Value], phase: &str) -> Value {
        json!({"artifacts": names.iter().enumerate().map(|(i,n)|
            json!({"evidence":{"kind":"worker","phase":phase,"tp_rank":i,"attention_backend":n}})).collect::<Vec<_>>()})
    }

    #[test]
    fn runtime_provenance_distinguishes_operator_labels_from_json_structure() {
        for note in [
            "[on-call: GPU 0] manual capture",
            "[on-call, GPU 0] manual capture",
            "[operator (rack #2), retired] checked",
            "[v0.33.0+cuda] manual capture",
            "[#421] operator note",
            "[2026-12-01] manual capture",
        ] {
            assert!(parse_provenance(Some(note)).unwrap().is_none(), "{note}");
        }
        for corrupt in [
            "[1]",
            "[true] trailing",
            "[true, interrupted] notes",
            "[1,] operator",
            r#"[{"runtime":"#,
            r#"["name"] trailing"#,
        ] {
            assert!(parse_provenance(Some(corrupt)).is_err(), "{corrupt}");
        }
    }

    #[test]
    fn packed_push_compares_concrete_backend_sets_in_the_handshake_hash() {
        let identity = |layout: &str, backends: &[&str], mode| {
            let worker = Worker {
                kv_cache_layout: Layouts::named(layout),
                backends: backends.iter().map(|s| (*s).to_owned()).collect(),
                ..Default::default()
            };
            NixlIdentity {
                metadata: TransferMetadata {
                    transfer_mode: Some(mode),
                    ..Default::default()
                },
                workers: vec![worker],
                ..Default::default()
            }
        };
        for (layout, mode, reject) in [
            ("BLHNC", TransferMode::Push, true),
            ("LBNHC", TransferMode::Push, false),
            ("BLHNC", TransferMode::Pull, false),
        ] {
            let mut prefill = identity(layout, &["flash_attn", "flashinfer"], mode);
            let same = identity(layout, &["flash_attn", "flashinfer"], mode);
            let mut overlapping = identity(layout, &["flash_attn", "other"], mode);
            assert!(prefill.mismatch(&same).is_none());
            assert_eq!(
                prefill.mismatch(&overlapping).map(|r| r.0),
                reject.then_some("attention_backend")
            );
            prefill.metadata.enforce_handshake_compat = Some(false);
            assert_eq!(prefill.mismatch(&overlapping).is_some(), reject);
            overlapping.metadata.enforce_handshake_compat = Some(false);
            assert!(prefill.mismatch(&overlapping).is_none());
        }
    }

    #[test]
    fn malformed_structured_provenance_is_not_historical_absence() {
        assert!(
            NixlIdentity::observed(None, "historical manual capture", None, None, None).is_ok()
        );
        for text in [
            r#"{"schema_version":"aisimulate-onboarding-runtime-probe/v2","#,
            " [ ",
            r#"[{"schema_version":"aisimulate-onboarding-runtime-probe/v2"}]"#,
            "[NaN, null]",
            "[Infinity, null]",
            "[-Infinity, null]",
        ] {
            assert!(
                NixlIdentity::observed(None, text, None, None, None)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("structured")
            );
        }
    }

    #[test]
    fn distinct_model_repository_revisions_do_not_establish_a_weight_conflict() {
        let role = |phase, name, revision: char| {
            let commit = revision.to_string().repeat(40);
            observe(
                json!({
                    "launch":{"identity":{"model":name,"model_revision":commit}},
                    "runtime_settings":{"model_config":{"model":name,"revision":commit,"loaded_config_commit_hash":commit}},
                }),
                phase,
            )
        };
        let prefill = role("prefill", "org/Model", 'a');
        assert!(
            prefill
                .mismatch(&role("decode", "org/Model", 'b'))
                .is_none()
        );
        assert_eq!(
            prefill
                .mismatch(&role("decode", "org/Other", 'b'))
                .unwrap()
                .0,
            "model"
        );
    }

    #[test]
    fn raw_cache_dtype_is_a_checked_handshake_factor() {
        let role = |phase, connector, check, dtype| {
            observe(
                json!({"runtime_settings":{
                    "model_config":{"model":"org/M","dtype":"bfloat16"}, "cache_config":{"cache_dtype":dtype},
                    "kv_transfer_config":{"kv_connector":connector,"kv_connector_extra_config":{"enforce_handshake_compat":check}},
                }}),
                phase,
            )
        };
        for (connector, push) in [("NixlConnector", false), ("NixlPushConnector", true)] {
            for pc in [false, true] {
                for dc in [false, true] {
                    let p = role("prefill", connector, pc, "auto");
                    let d = role("decode", connector, dc, "bfloat16");
                    assert_eq!(
                        p.mismatch(&d).map(|v| v.0),
                        (dc || push && pc).then_some("kv_cache_dtype")
                    );
                    assert_eq!(
                        p.mismatch(&role("decode", connector, dc, "fp8")).unwrap().0,
                        "kv_cache_dtype"
                    );
                }
            }
        }
    }

    #[test]
    fn llama_and_qwen_query_heads_must_shard_independently_of_the_kv_heads() {
        for (name, model_type) in [("LlamaForCausalLM", "llama"), ("Qwen2ForCausalLM", "qwen2")] {
            for (query, tp, fits) in [(8, 16, false), (8, 8, true), (16, 16, true)] {
                let cfg = json!({"model_config":{"hf_config":{"architectures":[name],"model_type":model_type,
                    "num_attention_heads":query,"num_key_value_heads":1,"hidden_size":512}}});
                let facts =
                    TransferMetadata::configured(&cfg, Some(false), Some(name), &Value::Null)
                        .unwrap();
                let rank = facts
                    .uniform_attention
                    .unwrap()
                    .rank_heads(tp, Some(name))
                    .unwrap();
                assert_eq!(rank.num_kv_heads == Some(1), fits);
                if !fits {
                    assert!(rank.possible_heads.unwrap().is_empty());
                }
            }
        }
    }

    #[test]
    fn recorded_query_count_constrains_tp_even_without_kv_dimensions() {
        let config = json!({"model_config":{"hf_config":{"architectures":["FalconForCausalLM"],
            "model_type":"falcon","num_attention_heads":8,"new_decoder_architecture":true}}});
        let metadata = TransferMetadata::configured(
            &config,
            Some(false),
            Some("FalconForCausalLM"),
            &Value::Null,
        )
        .unwrap();
        let attention = metadata.uniform_attention.unwrap();
        assert!(
            attention
                .rank_heads(16, Some("FalconForCausalLM"))
                .unwrap()
                .possible_heads
                .unwrap()
                .is_empty()
        );
        assert!(
            attention
                .rank_heads(8, Some("FalconForCausalLM"))
                .unwrap()
                .possible_heads
                .is_none()
        );
    }

    #[test]
    fn old_query_heads_must_shard_while_independent_kv_heads_may_replicate() {
        let geometry = |new, multi_query, queries, tp| {
            let config = json!({"model_config":{"hf_config":{"architectures":["FalconForCausalLM"],
                "model_type":"falcon","num_attention_heads":queries,"hidden_size":512,
                "new_decoder_architecture":new, "multi_query":multi_query,"num_kv_heads":1}}});
            let metadata = TransferMetadata::configured(
                &config,
                Some(false),
                Some("FalconForCausalLM"),
                &Value::Null,
            )
            .unwrap();
            metadata
                .uniform_attention
                .unwrap()
                .rank_heads(tp, Some("FalconForCausalLM"))
                .unwrap()
        };
        for (new, multi_query) in [(false, false), (false, true), (true, false)] {
            assert!(
                geometry(new, multi_query, 8, 16)
                    .possible_heads
                    .unwrap()
                    .is_empty()
            );
            assert_eq!(geometry(new, multi_query, 8, 8).num_kv_heads, Some(1));
            assert_eq!(geometry(new, multi_query, 16, 16).num_kv_heads, Some(1));
        }
    }

    #[test]
    fn pull_uses_scheduler_layout_and_checked_initialized_model() {
        let role = |phase, mount: &str, layout, check| {
            let config = json!({
                "model_config":{"model":format!("{mount}/checkpoint"),"use_mla":false},
                "kv_transfer_config":{"kv_connector":"NixlConnector","kv_buffer_device":"cuda",
                    "enable_permute_local_kv":false,"kv_connector_extra_config":{"enforce_handshake_compat":check}}
            });
            observe(
                json!({"runtime_settings":config,"backend_version":"0.33.0",
                "launch":{"identity":{"model":"org/M"},"deployment":{"executor":"kubernetes","model_cache":format!("cache:{mount}:checkpoint")}},
                "artifacts":[{"evidence":{"kind":"scheduler","phase":phase,"cache":{"kv_cache_layout":layout}}},
                    {"evidence":{"kind":"worker","phase":phase,"runtime":{"version":"0.33.0"},"resolved_config":config}}]}),
                phase,
            )
        };
        let p = role("prefill", "/p", "HND", true);
        assert!(p.mismatch(&role("decode", "/p", "HND", true)).is_none());
        assert_eq!(
            p.mismatch(&role("decode", "/d", "HND", true)).unwrap().0,
            "initialized model"
        );
        assert!(p.mismatch(&role("decode", "/d", "HND", false)).is_none());
        assert_eq!(
            p.mismatch(&role("decode", "/p", "NHD", true)).unwrap().0,
            "kv_cache_layout"
        );
    }

    #[test]
    fn packed_push_compares_the_entire_backend_set() {
        let identity = |names: Vec<String>| NixlIdentity {
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Push),
                ..Default::default()
            },
            workers: vec![Worker {
                backends: names,
                gpu_cache_layout: Layouts::named("BLHNC"),
                ..Default::default()
            }],
            ..Default::default()
        };
        let prefill = identity(vec!["a".into(), "b".into()]);
        assert!(
            prefill
                .mismatch(&identity(vec!["a".into(), "b".into()]))
                .is_none()
        );
        assert_eq!(
            prefill
                .mismatch(&identity(vec!["a".into(), "c".into()]))
                .unwrap()
                .0,
            "attention_backend"
        );
    }

    #[test]
    fn declared_backends_on_an_anonymous_packed_push_worker_preserve_the_full_set() {
        let identity = |phase, names: Value, layout: Option<&str>, compact| {
            let mut row = json!({"kind":"worker", "attention_backend":names});
            if phase == "prefill" {
                row["phase"] = json!(phase);
                row["runtime"] = json!({"version":"0.33.0"});
                row["resolved_config"] = json!({"kv_transfer_config":{"kv_connector":"NixlPushConnector","kv_buffer_device":"cuda"}});
            }
            if let Some(name) = layout {
                row["cache"]["kv_cache_layout"] = json!(name);
            }
            let doc = if compact {
                json!({"worker_observations":NixlIdentity::compact_workers(&[row],None).unwrap()})
            } else {
                json!({"artifacts":[{"evidence":row}]})
            };
            let mut identity =
                NixlIdentity::observed(None, &doc.to_string(), None, Some(1), None).unwrap();
            identity
                .select(phase, None, None, Some("0.33.0"), None, false)
                .unwrap();
            identity
        };
        for compact in [false, true] {
            let peer = identity("decode", json!(["A", "B"]), None, compact);
            for (layout, conflict) in [(Some("BLHNC"), true), (Some("LBNHC"), false), (None, false)]
            {
                let sender = identity("prefill", json!(["A"]), layout, compact);
                assert_eq!(
                    sender.mismatch(&peer).is_some(),
                    conflict,
                    "{layout:?} {compact}"
                );
            }
        }
    }

    #[test]
    fn disabled_pull_hash_uses_the_registered_qwen2_width() {
        let identity = |phase, head_size, enforce| {
            let config = json!({"model_config":{"model":"org/Q","model_impl":"vllm","use_mla":false,
                "hf_config":{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","hidden_size":512,"num_attention_heads":8,"num_key_value_heads":8},
                "model_arch_config":{"head_size":head_size,"total_num_kv_heads":8}},
                "kv_transfer_config":{"kv_connector":"NixlConnector","kv_connector_extra_config":{"enforce_handshake_compat":enforce}}});
            let row = json!({"kind":"worker","phase":phase,"runtime":{"version":"0.33.0"},"resolved_config":config});
            let mut identity = NixlIdentity::observed(
                None,
                &json!({"artifacts":[{"evidence":row}]}).to_string(),
                None,
                Some(1),
                Some("Qwen2ForCausalLM"),
            )
            .unwrap();
            identity
                .select(phase, None, None, Some("0.33.0"), None, false)
                .unwrap();
            identity
        };
        let sender = identity("prefill", 64, true);
        for (width, enforce, conflict) in
            [(64, true, false), (128, true, true), (128, false, false)]
        {
            assert_eq!(
                sender
                    .mismatch(&identity("decode", width, enforce))
                    .is_some(),
                conflict
            );
        }
    }

    #[test]
    fn packed_push_checks_backends_after_resolving_the_common_gpu_layout() {
        let identity = |names: Vec<&str>, layouts: Vec<&str>| NixlIdentity {
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Push),
                ..Default::default()
            },
            workers: vec![Worker {
                backends: names.into_iter().map(str::to_owned).collect(),
                gpu_cache_layout: Layouts::from_names(
                    layouts.into_iter().map(str::to_owned).collect(),
                ),
                ..Default::default()
            }],
            ..Default::default()
        };
        let prefill = identity(vec!["a", "b"], vec!["BLHNC", "LBHNC"]);
        // The decode measurement resolves the shared physical order to
        // packed BLHNC, whose connector compares the complete backend set.
        let decode = identity(vec!["a", "c"], vec!["BLHNC"]);
        assert_eq!(prefill.mismatch(&decode).unwrap().0, "attention_backend");
        assert_eq!(decode.mismatch(&prefill).unwrap().0, "attention_backend");
        assert!(
            prefill
                .mismatch(&identity(vec!["a", "b"], vec!["BLHNC"]))
                .is_none()
        );
        // Both peers can choose the same measured order and its handshake.
        assert!(prefill.mismatch(&prefill).is_none());
        assert_eq!(
            prefill
                .mismatch(&identity(vec!["c"], vec!["BLHNC", "LBHNC"]))
                .unwrap()
                .0,
            "attention_backend"
        );
        // A resolved unpacked layout retains its shared-backend behavior.
        assert!(
            prefill
                .mismatch(&identity(vec!["a", "c"], vec!["LBHNC"]))
                .is_none()
        );
    }

    #[test]
    fn push_ranks_need_one_order_that_matches_every_handshake() {
        let identity = |phase: &str,
                        ranks: &[&[&str]],
                        version,
                        (width, tp_argument, source_tp): (bool, bool, bool),
                        sibling_order| {
            let mut workers: Vec<_> = ranks.iter().enumerate().map(|(tp, names)| json!({
                "phase":phase, "dp_rank":0, "tp_rank":tp, "backends":Worker::with_backends(&json!(names)).backends,
                "backend_name_source":"declared", "recorded_backend_sets":[names],
                "gpu_cache_layout":["BLHNC","LBHNC"], "kv_cache_layout":null,
                "use_mla":false, "permit_permute":false, "requires_hma":false
            })).collect();
            if let Some(order) = sibling_order {
                workers[0]["gpu_cache_layout"] = Value::Null;
                workers[1]["gpu_cache_layout"] = Value::String(order);
            }
            let mut evidence = json!({"worker_observations":workers, "runtime_settings":{
                "kv_transfer_config":{"kv_connector":"NixlPushConnector"}
            }});
            let tp = ranks.len() as u64;
            if source_tp {
                evidence["launch"]["topology"]["tp"] = json!(tp);
            }
            let mut id = NixlIdentity::observed(
                None,
                &evidence.to_string(),
                width.then_some(tp),
                tp_argument.then_some(tp),
                None,
            )
            .unwrap();
            id.select(phase, None, None, Some(version), None, false)
                .unwrap();
            id
        };
        for version in ["0.31.0", "0.32.0", "0.33.0"] {
            // The first rank shares a first name only. The second shares a packed
            // comma-joined key only. Both ranks belong to the same TP executor.
            let p: &[&[&str]] = &[&["A", "B"], &["A,B", "C"]];
            let d: &[&[&str]] = &[&["A", "C"], &["A", "B,C"]];
            for (left, right) in [(&p[..1], &d[..1]), (&p[1..], &d[1..]), (p, p)] {
                assert!(
                    identity("prefill", left, version, (true, true, false), None)
                        .mismatch(&identity(
                            "decode",
                            right,
                            version,
                            (true, true, false),
                            None
                        ))
                        .is_none()
                );
            }
            for topology in [
                (true, true, false),
                (true, false, false),
                (false, false, true),
            ] {
                for order in [None, Some("BLHNC".to_owned()), Some("LBHNC".to_owned())] {
                    let prefill = identity("prefill", p, version, topology, order.clone());
                    let decode = identity("decode", d, version, topology, order.clone());
                    assert_eq!(prefill.mismatch(&decode).unwrap().0, "attention_backend");
                    let equal = identity("decode", p, version, topology, order);
                    assert!(prefill.mismatch(&equal).is_none());
                }
            }
            // One executor records TP2 and the physical order on rank 1. Its
            // peer retained rank 0 only, with neither a width nor a layout.
            for (full_role, sparse_role) in [("prefill", "decode"), ("decode", "prefill")] {
                let mut sparse =
                    identity(sparse_role, &d[..1], version, (false, false, false), None);
                sparse.workers[0].gpu_cache_layout = None;
                for (order, compatible) in [("BLHNC", false), ("LBHNC", true)] {
                    let full = identity(
                        full_role,
                        p,
                        version,
                        (false, false, true),
                        Some(order.into()),
                    );
                    let result = if full_role == "prefill" {
                        full.mismatch(&sparse)
                    } else {
                        sparse.mismatch(&full)
                    };
                    assert_eq!(result.is_none(), compatible);
                }
            }
        }
    }

    #[test]
    fn push_uses_the_same_order_for_registration_and_backend_hashing() {
        let worker = |names: &[&str], host, registered| Worker {
            gpu_cache_layout: Layouts::from_names(["BLHNC", "LBNHC"].map(str::to_owned).to_vec()),
            kv_cache_layout: Layouts::from_names(["BLHNC", registered].map(str::to_owned).to_vec()),
            use_mla: Some(false),
            host_buffer: Some(host),
            permit_permute: Some(host),
            ..Worker::with_backends(&json!(names))
        };
        let identity = |worker| NixlIdentity {
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Push),
                ..Default::default()
            },
            workers: vec![worker],
            ..Default::default()
        };
        // Only BLHNC can register matching buffers. The other GPU order registers
        // LBHNC on the prefill host and LBNHC on the decode device.
        let p = identity(worker(&["A", "B"], true, "LBHNC"));
        assert!(
            p.mismatch(&identity(worker(&["A", "B"], false, "LBNHC")))
                .is_none()
        );
        assert!(
            p.mismatch(&identity(worker(&["A", "C"], false, "LBNHC")))
                .is_some()
        );
        assert!(
            p.mismatch(&identity(worker(&["A", "C"], true, "LBHNC")))
                .is_none()
        );
    }

    #[test]
    fn observed_ranks_exclude_only_proven_backend_conflicts() {
        let a = json!("FLASH_ATTN");
        let b = json!("FLASHINFER");
        let n = Value::Null;
        let mixed = json!(["GDN_ATTN", "FLASHINFER"]);
        for (p, d, compatible) in [
            (
                vec![a.clone(), a.clone()],
                vec![b.clone(), n.clone()],
                false,
            ),
            (
                vec![a.clone(), b.clone()],
                vec![b.clone(), a.clone()],
                false,
            ),
            (vec![a.clone(), n.clone()], vec![n.clone(), b.clone()], true),
            (vec![a.clone(), n.clone()], vec![a.clone(), b.clone()], true),
            (vec![mixed.clone()], vec![a.clone()], false),
            (vec![mixed.clone()], vec![b.clone()], true),
            (
                vec![mixed.clone()],
                vec![json!(["FLASH_ATTN", "GDN_ATTN"])],
                true,
            ),
        ] {
            let p = observe(artifacts(&p, "prefill"), "prefill");
            let d = observe(artifacts(&d, "decode"), "decode");
            assert_eq!(p.mismatch(&d).is_none(), compatible);
            assert_eq!(d.mismatch(&p).is_none(), compatible);
        }
        let legacy = |v: Value| observe(json!({"worker_attention_backends":v}), "prefill");
        assert!(
            legacy(json!([a, b]))
                .mismatch(&legacy(json!([b, a])))
                .is_none()
        );
        assert!(
            legacy(json!([a, a]))
                .mismatch(&legacy(json!([b, null])))
                .is_none()
        );
        assert!(
            legacy(json!([a, null]))
                .mismatch(&legacy(json!([b, null])))
                .is_none()
        );
        let both_phases = json!({"source":"runtime_observations","worker_attention_backends":[a,b],
            "rank_capacities":[{"phase":"prefill","tp_rank":0},{"phase":"decode","tp_rank":0}]});
        assert!(
            observe(both_phases.clone(), "prefill")
                .mismatch(&legacy(json!([a])))
                .is_none()
        );
        assert!(
            observe(both_phases, "decode")
                .mismatch(&legacy(json!([a])))
                .is_some()
        );
        // Missing disjoint TP coordinates say nothing about their unobserved peers.
        let a0 = observe(
            json!({"artifacts":[{"evidence":{"kind":"worker","tp_rank":0,"attention_backend":a}}]}),
            "prefill",
        );
        let b1 = observe(
            json!({"artifacts":[{"evidence":{"kind":"worker","tp_rank":1,"attention_backend":b}}]}),
            "decode",
        );
        assert!(a0.mismatch(&b1).is_none());
        let phases = json!({"phases":{"prefill":artifacts(&[a],"prefill"),"decode":artifacts(&[b],"decode")}});
        assert!(
            observe(phases.clone(), "prefill")
                .mismatch(&observe(phases, "decode"))
                .is_some()
        );
        let mut identity = observe(artifacts(&[mixed, n], "prefill"), "prefill");
        assert!(
            identity
                .select("prefill", Some("FLASH_ATTN"), None, None, None, false)
                .is_err()
        );
        identity
            .select("prefill", Some("flashinfer"), None, None, None, false)
            .unwrap();
    }

    #[test]
    fn only_formal_collector_versions_are_installed_versions() {
        let mut evidence = json!({"backend_version":"0.32.0+cu130", "audited_backend_version":"0.32.0",
            "artifacts":[{"evidence":{"kind":"worker","backend_version":"0.32.0+cu130"}}]});
        assert!(observe(evidence.clone(), "prefill").version.is_none());
        evidence["source"] = json!("vllm_initialized_cache");
        let mut measured = observe(evidence.clone(), "prefill");
        assert_eq!(measured.version.as_deref(), Some("0.32.0+cu130"));
        measured
            .select("prefill", None, None, Some("0.32.0"), None, false)
            .unwrap();
        assert!(
            measured
                .select("prefill", None, None, Some("0.33.0"), None, false)
                .is_err()
        );
        evidence["artifacts"][0]["evidence"]["backend_version"] = json!("0.33.0");
        assert!(NixlIdentity::observed(None, &evidence.to_string(), None, None, None).is_err());
    }

    #[test]
    fn repeated_rank_observations_require_the_same_backend_set() {
        let cell = |phase, dp, names: Value| {
            let rank = json!({"kind":"worker","phase":phase,"dp_rank":dp,"tp_rank":0,"attention_backend":names});
            json!({"runtime_memory":{"provenance":json!({"artifacts":[{"evidence":rank}]}).to_string()}})
        };
        let read = |cells: Vec<Value>| {
            NixlIdentity::observed(
                None,
                &json!({"cell_observations":cells}).to_string(),
                Some(4),
                Some(2),
                None,
            )
        };
        let first = cell("prefill", 0, json!(["a", "b"]));
        let second = cell("prefill", 0, json!(["b", "c"]));
        assert!(read(vec![first.clone(), second.clone()]).is_err());
        let missing = cell("prefill", 0, Value::Null);
        assert!(read(vec![missing, first.clone(), second.clone()]).is_err());
        assert!(read(vec![first.clone(), cell("prefill", 0, json!(["A", "b"]))]).is_err());
        assert!(read(vec![first.clone(), cell("prefill", 0, json!(["b", "a"]))]).is_ok());
        assert!(read(vec![first.clone(), cell("prefill", 0, Value::Null)]).is_ok());
        assert!(
            read(vec![
                first.clone(),
                second,
                cell("prefill", 0, json!(["a", "c"]))
            ])
            .is_err()
        );
        assert!(read(vec![first.clone(), cell("prefill", 1, json!("c"))]).is_ok());
        assert!(read(vec![first, cell("decode", 0, json!("c"))]).is_ok());
    }

    #[test]
    fn packed_push_compares_original_observations_in_the_shared_gpu_layout() {
        let identities = |phase: &str, layouts: Value, names: &[Value], enforce: bool| {
            let workers: Vec<_> = names.iter().map(|names| json!({
                "phase":phase,"tp_rank":0,"dp_rank":0,"backends":names,"gpu_cache_layout":layouts,
                "kv_cache_layout":null,"use_mla":null,"permit_permute":null,"requires_hma":false
            })).collect();
            let evidence = json!({"runtime_settings":{"kv_transfer_config":{"kv_connector":"NixlPushConnector",
                "kv_connector_extra_config":{"enforce_handshake_compat":enforce}}}, "worker_observations":workers});
            observe(evidence, phase)
        };
        let mixed = json!(["BLHNC", "LBHNC"]);
        let packed = json!("BLHNC");
        let layer = json!("LBHNC");
        let a = json!(["a", "b"]);
        let b = json!(["b", "c"]);
        let only = json!(["b"]);
        for (source, target, enforce, matches) in [
            (mixed.clone(), packed.clone(), true, false),
            (mixed.clone(), mixed.clone(), true, true),
            (layer.clone(), layer.clone(), true, true),
            (packed.clone(), packed.clone(), true, false),
            (packed.clone(), packed.clone(), false, true),
        ] {
            let p = identities("prefill", source.clone(), &[a.clone(), b.clone()], enforce);
            let d = identities(
                "decode",
                target.clone(),
                std::slice::from_ref(&only),
                enforce,
            );
            assert_eq!(
                p.mismatch(&d).map(|m| m.0),
                (!matches).then_some("attention_backend")
            );
            let p = identities("prefill", source, std::slice::from_ref(&a), enforce);
            let d = identities("decode", target, &[json!(["a", "c"])], enforce);
            assert_eq!(
                p.mismatch(&d).map(|m| m.0),
                (!matches).then_some("attention_backend")
            );
        }
    }

    #[test]
    fn legacy_draft_retains_complete_phase_blocks_without_assigning_tp_ranks() {
        let draft = |names: Value, phase, width| {
            let saved = legacy_probe(names);
            let mut identity =
                NixlIdentity::observed(None, &saved.to_string(), width, None, None).unwrap();
            identity
                .select(phase, None, None, None, None, false)
                .unwrap();
            identity
        };
        let a = json!("FLASH_ATTN");
        let b = json!("FLASHINFER");
        let three_a = draft(json!([a, a, a, b]), "prefill", Some(4));
        let three_b = draft(json!([b, a, b, b]), "decode", Some(4));
        assert!(three_a.mismatch(&three_b).is_some());
        assert!(three_b.mismatch(&three_a).is_some());
        // A manually recorded list of unrelated observations has no complete worker roster.
        let unscoped = |names: &[Value], phase| {
            let raw = names
                .iter()
                .map(|n| json!({"attention_backend":n}))
                .collect::<Vec<_>>();
            let saved =
                json!({"worker_observations": NixlIdentity::compact_workers(&raw, None).unwrap()});
            let mut id =
                NixlIdentity::observed(None, &saved.to_string(), Some(4), Some(4), None).unwrap();
            id.select(phase, None, None, None, None, false).unwrap();
            id
        };
        assert!(
            unscoped(&[a.clone(), a.clone(), a.clone(), b.clone()], "prefill")
                .mismatch(&unscoped(
                    &[a.clone(), b.clone(), b.clone(), b.clone()],
                    "decode"
                ))
                .is_none()
        );
        for possible in [json!([b, a, a, a]), json!([b, null, a, null])] {
            assert!(
                three_a
                    .mismatch(&draft(possible, "decode", Some(4)))
                    .is_none()
            );
        }
        let uniform = draft(json!([a, a]), "prefill", Some(2));
        let two_phases = json!([a, a, b, null]);
        assert!(
            uniform
                .mismatch(&draft(two_phases.clone(), "prefill", Some(2)))
                .is_none()
        );
        assert!(
            uniform
                .mismatch(&draft(two_phases.clone(), "decode", Some(2)))
                .is_some()
        );
        let impossible = legacy_probe(two_phases);
        assert!(
            NixlIdentity::observed(None, &impossible.to_string(), Some(3), None, None).is_err()
        );
        assert!(NixlIdentity::observed(None, &impossible.to_string(), None, None, None).is_ok());
        for names in [json!([b, null]), json!([null, b])] {
            let partial = draft(names.clone(), "decode", Some(2));
            assert!(uniform.mismatch(&partial).is_some());
            assert!(partial.mismatch(&uniform).is_some());
            assert!(uniform.mismatch(&draft(names, "decode", None)).is_none());
        }
        assert!(
            uniform
                .mismatch(&draft(json!([null, a]), "decode", Some(2)))
                .is_none()
        );
        assert!(
            draft(json!([a, b]), "prefill", Some(2))
                .mismatch(&draft(json!([b, a]), "decode", Some(2)))
                .is_none()
        );
    }

    #[test]
    fn nemotron_registered_names_identify_attention_positions_across_formats() {
        let role = |names: &[&str], pattern: Option<Vec<usize>>, phase| {
            let mut id = NixlIdentity {
                architecture: Some("NemotronHForCausalLM".into()),
                metadata: TransferMetadata {
                    registered_layers: (!names.is_empty())
                        .then(|| names.iter().map(|name| (*name).to_owned()).collect()),
                    nemotron_attention_layers: pattern,
                    ..Default::default()
                },
                ..Default::default()
            };
            id.select(phase, None, None, None, None, false).unwrap();
            id
        };
        let raw = role(
            &["model.layers.0.mixer.attn", "model.layers.1.mixer.attn"],
            None,
            "prefill",
        );
        let same = role(&[], Some(vec![0, 1]), "decode");
        let different = role(&[], Some(vec![2, 3]), "decode");
        assert!(raw.mismatch(&same).is_none());
        assert_eq!(
            raw.mismatch(&different).unwrap().0,
            "attention layer positions"
        );
        assert_eq!(
            different.mismatch(&raw).unwrap().0,
            "attention layer positions"
        );
        assert!(
            role(&["other.layers.0"], None, "prefill")
                .mismatch(&different)
                .is_none()
        );
    }

    #[test]
    fn nemotron_measured_attention_must_fit_the_same_models_logical_layers() {
        let select = |names: &[&str], count| {
            let mut role = NixlIdentity {
                architecture: Some("NemotronHForCausalLM".into()),
                recorded_groups: Some(vec![json!({"kind":"attention","num_layers":count})]),
                metadata: TransferMetadata {
                    nemotron_attention_layers: Some(vec![0, 2]),
                    registered_layers: Some(BTreeSet::from(["model.layers.0.mixer.attn".into()])),
                    layer_heads: names
                        .iter()
                        .map(|n| ((*n).into(), HeadGeometry::default()))
                        .collect(),
                    ..Default::default()
                },
                ..Default::default()
            };
            role.select("prefill", None, None, None, None, false)
        };
        assert!(
            select(
                &["model.layers.0.mixer.attn", "model.layers.2.mixer.attn"],
                2
            )
            .is_ok()
        );
        assert!(
            select(
                &["model.layers.0.mixer.attn", "model.layers.1.mixer.attn"],
                2
            )
            .is_err()
        );
        assert!(select(&["model.layers.2.mixer.attn"], 1).is_ok());
        assert!(select(&[], 2).is_ok());
        assert!(select(&[], 3).is_err());

        // An archive may identify the decoder only when the deployment is selected.
        let name = "model.layers.1.mixer.attn";
        let rank = json!({"resolved_config":{"model_config":{"hf_overrides":{"hybrid_override_pattern":"*-*-"}}},
            "cache":{"groups":[{"kind":"attention","layer_names":[name],
            "spec_type":"vllm.v1.kv_cache_interface.FullAttentionSpec"}]}});
        let worker = Worker::observed(&rank, None).unwrap();
        assert!(worker.metadata.layer_heads.contains_key(name));
        let mut role = NixlIdentity {
            architecture: Some("NemotronHForCausalLM".into()),
            workers: vec![worker],
            ..Default::default()
        };
        assert!(
            role.select("prefill", None, None, None, None, false)
                .is_err()
        );
    }

    #[test]
    fn complete_nemotron_groups_cover_logical_layers_across_allocations() {
        let select = |groups: &[u64], logical: Vec<usize>, complete| {
            let mut role = NixlIdentity {
                architecture: Some("NemotronHForCausalLM".into()),
                recorded_groups: Some(
                    groups
                        .iter()
                        .map(|count| json!({"kind":"attention","num_layers":count}))
                        .collect(),
                ),
                complete_pp1_groups: complete,
                metadata: TransferMetadata {
                    nemotron_attention_layers: Some(logical),
                    ..Default::default()
                },
                ..Default::default()
            };
            role.select("prefill", None, None, None, None, false)
        };
        assert!(select(&[2], vec![0, 1], true).is_ok());
        assert!(select(&[1, 1], vec![0, 1], true).is_ok());
        assert!(select(&[2], vec![0, 1, 2], true).is_err());
        assert!(select(&[1, 1], vec![0], true).is_err());
        assert!(select(&[2], vec![0, 1, 2], false).is_ok());
    }

    #[test]
    fn native_nemotron_groups_match_merged_logical_state_positions() {
        let select = |pattern, common, kind| {
            let arch = "NemotronHForCausalLM";
            let config =
                json!({"model_config":{"hf_overrides":{"hybrid_override_pattern":pattern}}});
            let group = json!({"kind":"state","layer_names":["model.layers.0.mixer","model.layers.1.mixer",
                "model.layers.2.mixer","model.layers.3.mixer"],"spec_type":"vllm.v1.kv_cache_interface.MambaSpec"});
            // An unresolved attention name prevents computing all registration owners,
            // but cannot hide a known Mamba position.
            let groups = if kind == "state" {
                vec![
                    group,
                    json!({"kind":"attention","layer_names":["unresolved_attention_name"]}),
                ]
            } else {
                vec![]
            };
            let mut raw = json!({"cache":{"groups":groups}});
            let mut role = NixlIdentity {
                architecture: Some(arch.into()),
                complete_pp1_groups: true,
                recorded_groups: Some(vec![
                    json!({"kind":"attention","num_layers":2}),
                    json!({"kind":kind,"num_layers":4}),
                ]),
                ..Default::default()
            };
            if common {
                role.common_settings(&config, &Value::Null).unwrap();
            } else {
                raw["resolved_config"] = config;
            }
            let worker = Worker::observed(&raw, Some(arch)).unwrap();
            if kind == "state" {
                assert_eq!(
                    worker.metadata.measured_state_layers,
                    BTreeSet::from([0, 1, 2, 3])
                );
            }
            role.workers.push(worker);
            role.select("decode", None, None, None, None, false)
        };
        for at_role in [false, true] {
            select("MMMM-**", at_role, "state").unwrap();
            assert!(select("MMM-M**", at_role, "state").is_err());
            assert!(select("MMMMM**", at_role, "state").is_err());
            assert!(select("**--", at_role, "convolution").is_err());
        }
    }

    #[test]
    fn selected_nemotron_interprets_the_saved_top_level_layer_pattern() {
        let selected = |model: Value, arch: &str| {
            let mut id = observe(json!({"runtime_settings":{"model_config":model}}), "decode");
            id.architecture = Some(arch.into());
            id.select("decode", None, None, None, None, false).unwrap();
            id.metadata.nemotron_attention_layers
        };
        let arch = "NemotronHForCausalLM";
        let compact = json!({"hf_overrides":{"hybrid_override_pattern":"--**"}});
        let role = |p, arch: &str| {
            let evidence = json!({"runtime_settings":{"model_config":{"hf_overrides":{"hybrid_override_pattern":p}}}});
            let mut id =
                NixlIdentity::observed(None, &evidence.to_string(), None, None, Some(arch))
                    .unwrap();
            id.select("prefill", None, None, None, None, false).unwrap();
            id
        };
        let puzzle = "NemotronHPuzzleForCausalLM";
        assert!(role("**--", puzzle).mismatch(&role("**--", arch)).is_none());
        assert_eq!(
            role("**--", puzzle)
                .mismatch(&role("--**", puzzle))
                .unwrap()
                .0,
            "attention layer positions"
        );
        assert_eq!(selected(compact.clone(), arch), Some(vec![2, 3]));
        assert!(selected(compact, "LlamaForCausalLM").is_none());
        assert!(selected(json!({"hf_overrides":{}}), arch).is_none());
        assert!(
            selected(
                json!({"hf_overrides":{"text_config":{"hybrid_override_pattern":"**--"}}}),
                arch
            )
            .is_none()
        );
        assert_eq!(
            selected(
                json!({"hf_config":{"hybrid_override_pattern":"**--"},
            "hf_overrides":{"hybrid_override_pattern":"--**"}}),
                arch
            ),
            Some(vec![0, 1])
        );
    }

    #[test]
    fn initialized_settings_agree_with_workers_and_selected_row() {
        let settings = json!({"model_config":{"model":"/p/M","dtype":"torch.bfloat16"},"cache_config":{"cache_dtype":"auto"}});
        let raw = json!({"runtime":{"version":"0.32.0+build"},"runtime_settings":settings,
            "artifacts":[{"evidence":{"kind":"worker","resolved_config":settings}}]});
        let mut p = observe(raw.clone(), "prefill");
        p.select(
            "prefill",
            None,
            Some("bfloat16"),
            Some("0.32.0"),
            None,
            false,
        )
        .unwrap();
        assert!(
            p.select("prefill", None, Some("fp8"), None, None, false)
                .is_err()
        );
        assert!(
            p.select("prefill", None, None, Some("0.33.0"), None, false)
                .is_err()
        );
        let mut diff = raw.clone();
        diff["runtime"]["version"] = json!("0.32.0+other");
        assert_eq!(
            p.mismatch(&observe(diff, "decode")).unwrap().0,
            "vllm_version"
        );
        for (section, key, value) in [
            ("cache_config", "cache_dtype", "bfloat16"),
            ("model_config", "model", "/d/M"),
            ("model_config", "dtype", "half"),
        ] {
            let mut corrupt = raw.clone();
            corrupt["artifacts"][0]["evidence"]["resolved_config"][section][key] = json!(value);
            assert!(NixlIdentity::observed(None, &corrupt.to_string(), None, None, None).is_err());
        }
    }

    #[test]
    fn model_bindings_accept_only_the_verified_aliases_in_both_receipt_orders() {
        let path = "/mnt/checkpoint";
        let launch = |model| {
            json!({"identity":{"model":model},
            "deployment":{"executor":"kubernetes","model_cache":"cache:/mnt:checkpoint"}})
        };
        let sparse = |actual| {
            let mut id = NixlIdentity::default();
            id.record_model(Some(actual), &Value::Null).unwrap();
            id
        };
        for bound_first in [false, true] {
            let mut bound = NixlIdentity::default();
            if !bound_first {
                bound.record_model(Some(path), &Value::Null).unwrap();
            }
            bound.record_model(Some(path), &launch("org/A")).unwrap();
            bound.record_model(Some(path), &Value::Null).unwrap();
            assert!(bound.accepts_declared_model("org/A") && bound.accepts_declared_model(path));
            assert!(!bound.accepts_declared_model("/mnt/other"));
            for name in [path, "org/A"] {
                let peer = sparse(name);
                assert!(bound.mismatch(&peer).is_none() && peer.mismatch(&bound).is_none());
            }
            assert_eq!(bound.mismatch(&sparse("/mnt/other")).unwrap().0, "model");
            let mut different = NixlIdentity::default();
            different
                .record_model(Some(path), &launch("org/B"))
                .unwrap();
            assert_eq!(bound.mismatch(&different).unwrap().0, "model");
            assert!(bound.record_model(Some(path), &launch("org/B")).is_err());
        }
    }

    #[test]
    fn grouped_observation_rejects_truncated_json_and_accepts_archived_text() {
        let read = |provenance| NixlIdentity::observed(None, provenance, None, None, None);
        assert!(read("Archived worker memory log").is_ok());
        assert!(read("").is_ok());
        for broken in [
            "  {\"schema_version\":\"aisimulate-onboarding-runtime-probe/v2\",",
            "[{",
            "\u{00a0}{}",
            "\u{feff}\u{feff}{}",
        ] {
            assert!(
                read(broken)
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("structured runtime memory provenance")
            );
        }
    }

    #[test]
    fn one_sided_kv_precision_checks_the_peer_runtime() {
        let raw = json!({"runtime_settings":{"model_config":{"dtype":"torch.bfloat16"},"cache_config":{"cache_dtype":"auto"}}});
        for (phase, peer) in [("prefill", "decode"), ("decode", "prefill")] {
            let mut observed = observe(raw.clone(), peer);
            observed
                .select(peer, None, None, None, None, false)
                .unwrap();
            for (dtype, matching) in [("fp8", false), ("bf16", true)] {
                let mut declared = NixlIdentity::default();
                declared
                    .select(phase, None, Some(dtype), None, None, false)
                    .unwrap();
                assert_eq!(declared.mismatch(&observed).is_none(), matching);
                assert_eq!(observed.mismatch(&declared).is_none(), matching);
            }
        }
    }

    #[test]
    fn bare_array_keeps_each_attempts_scheduler_layout() {
        let mut records = Vec::new();
        for (attempt, layout) in [("one", Some("NHD")), ("two", Some("HND")), ("three", None)] {
            let row = json!({"configuration":"tp1", "attempt_id":attempt, "bundle_sha256":"bundle", "phase":"prefill", "dp_rank":0});
            if let Some(layout) = layout {
                let mut scheduler = row.clone();
                scheduler["kind"] = json!("scheduler");
                scheduler["cache"] = json!({"kv_cache_layout":layout});
                records.push(scheduler);
            }
            let mut worker = row;
            worker["kind"] = json!("worker");
            records.push(worker);
        }
        let workers = NixlIdentity::compact_workers(&records, None).unwrap();
        assert_eq!(workers[0]["gpu_cache_layout"], json!("LBNHC"));
        assert_eq!(workers[1]["gpu_cache_layout"], json!("LBHNC"));
        assert!(workers[2]["gpu_cache_layout"].is_null());
        records[2]["attempt_id"] = json!("one");
        assert!(NixlIdentity::compact_workers(&records, None).is_err());
    }

    #[test]
    fn bare_array_preserves_known_capture_identity_fields() {
        let scheduler = json!({"kind":"scheduler","phase":"prefill","dp_rank":0,"cache":{"kv_cache_layout":"HND"}});
        let worker = json!({"kind":"worker","phase":"prefill","dp_rank":0});
        let fields = ["configuration", "attempt_id", "bundle_sha256"];
        for conflicting in fields {
            for missing in fields.into_iter().filter(|field| field != &conflicting) {
                let mut rows = [scheduler.clone(), worker.clone(), worker.clone()];
                for row in &mut rows {
                    for field in fields.into_iter().filter(|field| field != &missing) {
                        row[field] = json!("one");
                    }
                }
                rows[2][conflicting] = json!("two");
                let layouts = NixlIdentity::compact_workers(&rows, None).unwrap();
                assert_eq!(layouts[0]["gpu_cache_layout"], "LBHNC");
                assert!(
                    layouts[1]["gpu_cache_layout"].is_null(),
                    "{conflicting}, missing {missing}"
                );
                // A missing label on just one side supplies no contradictory identity.
                rows[2].as_object_mut().unwrap().remove(conflicting);
                assert_eq!(
                    NixlIdentity::compact_workers(&rows, None).unwrap()[1]["gpu_cache_layout"],
                    "LBHNC"
                );
            }
        }
        assert_eq!(
            NixlIdentity::compact_workers(&[scheduler, worker], None).unwrap()[0]["gpu_cache_layout"],
            "LBHNC"
        );
    }

    #[test]
    fn complementary_partial_labels_cannot_bind_a_scheduler_to_either_worker() {
        let scheduler = json!({"kind":"scheduler", "phase":"prefill", "dp_rank":0, "cache":{"kv_cache_layout":"HND"}});
        let first = json!({"kind":"worker", "phase":"prefill", "dp_rank":0, "tp_rank":0, "attempt_id":"one"});
        let mut second = json!({"kind":"worker", "phase":"prefill", "dp_rank":0, "tp_rank":1, "bundle_sha256":"two"});
        let compact = |second: Value| {
            NixlIdentity::compact_workers(&[scheduler.clone(), first.clone(), second], None)
                .unwrap()
        };
        let projected = compact(second.clone());
        assert!(
            projected[0]["gpu_cache_layout"].is_null()
                && projected[1]["gpu_cache_layout"].is_null()
        );
        second["cache"] = json!({"kv_cache_layout":"NHD"});
        assert_eq!(compact(second)[1]["gpu_cache_layout"], "LBNHC");
    }

    #[test]
    fn same_executor_supplies_the_probe_version_for_rank_local_tensor_views() {
        let mut first = json!({"schema_version":"aisimulate-runtime-observation/v1","phase":"decode","dp_rank":0,
            "kind":"worker","configuration":"test","attempt_id":"one","bundle_sha256":"bundle","tp_rank":0});
        let mut second = first.clone();
        first["runtime"] = json!({"version":"0.33.0"});
        first["cache"] = json!({"kv_cache_layout":"NHD"});
        second["tp_rank"] = json!(1);
        let view = json!({"shape":[100,2,16,4],"stride_bytes":[256,128,8,2],"block_axis":0,"storage_id":"s0"});
        second["cache"] = json!({"groups":[{"kind":"attention","spec_type":"vllm.v1.kv_cache_interface.FullAttentionSpec","layer_names":["a","b"]}],
            "storages":[{"storage_id":"s0","device":"cuda:0"}],"tensor_allocations":[{"layers":["a","b"],"layer_stride":25600}],
            "layer_tensors":{"a":[view],"b":[view]}});
        for rows in [
            [first.clone(), second.clone()],
            [second.clone(), first.clone()],
        ] {
            assert!(
                NixlIdentity::compact_workers(&rows, None)
                    .unwrap_err()
                    .to_string()
                    .contains("kv_cache_layout")
            );
        }
        for (field, value) in [
            ("dp_rank", json!(1)),
            ("configuration", json!("other")),
            ("attempt_id", json!("other")),
            ("bundle_sha256", json!("other")),
        ] {
            let mut unrelated = second.clone();
            unrelated[field] = value;
            assert!(NixlIdentity::compact_workers(&[first.clone(),unrelated], None).unwrap()[1]["gpu_cache_layout"].is_null());
        }
        first["runtime"]["version"] = json!("0.32.0");
        assert_eq!(
            NixlIdentity::compact_workers(&[first, second], None).unwrap()[1]["gpu_cache_layout"],
            "LBNHC"
        );
    }

    #[test]
    fn merging_permutation_evidence_restricts_the_registration_layout_in_either_order() {
        let observed = |row: Value| Worker::observed(&row, None).unwrap();
        let named = observed(
            json!({"phase":"prefill","tp_rank":0,"dp_rank":0,"cache":{"kv_cache_layout":"LBNHC"}}),
        );
        let policy = observed(
            json!({"phase":"prefill","tp_rank":0,"dp_rank":0,"resolved_config":{
            "kv_transfer_config":{"kv_buffer_device":"cpu","enable_permute_local_kv":true}, "model_config":{"use_mla":false}}}),
        );
        assert_eq!(named.kv_cache_layout.as_ref().unwrap().names().len(), 2);
        let receiver = observed(
            json!({"phase":"decode","raw_cache_config":{"kv_cache_layout":"LBNHC"},
            "resolved_config":{"model_config":{"use_mla":false},
                "kv_transfer_config":{"kv_buffer_device":"cuda","enable_permute_local_kv":false}}}),
        );
        for (mut left, right) in [(named.clone(), policy.clone()), (policy, named)] {
            left.combine(&right).unwrap();
            assert_eq!(left.kv_cache_layout, Layouts::named("LBHNC"));
            assert!(left.excludes_layout(&receiver, Some("0.33.0"), false));
        }
    }

    #[test]
    fn bound_drafts_require_ranked_observations_and_their_source_digest() {
        let mut probe = legacy_probe(json!([]));
        probe["schema_version"] = json!("aisimulate-onboarding-runtime-probe/v2");
        for (source, kind) in probe["source_artifacts"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .zip(["observations_index", "launch", "model_config"])
        {
            source["kind"] = json!(kind);
        }
        probe["observed_resources"]["runtime_memory"]["kv_cache_bytes"] = json!(2048);
        probe["nixl_observation"] = json!({"runtime":{"version":"0.33.0"},
            "runtime_settings":{"model_config":{"model":"example","dtype":"bfloat16"},"cache_config":{"cache_dtype":"auto"}},
            "worker_observations":NixlIdentity::compact_workers(&[json!({"tp_rank":0,"dp_rank":0,"phase":"prefill"})], None).unwrap()});
        let seal = |probe: &mut Value| {
            probe["nixl_observation"]["worker_observations_sha256"] = json!(
                roster::digest(
                    &probe["nixl_observation"],
                    probe["source_artifacts"][0]["sha256"].as_str(),
                    probe,
                    true,
                    probe.get("observed_resources")
                )
                .unwrap()
            );
        };
        seal(&mut probe);
        let valid = |receipt: &Value| {
            NixlIdentity::observed(None, &receipt.to_string(), Some(1), Some(1), None)
        };
        valid(&probe).unwrap();
        replay_with_phase_receipt("prefill", &probe).unwrap();
        let error = replay_with_phase_receipt("decode", &probe).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("no bound collection phase for decode"),
            "{error}"
        );
        let mut bad = probe.clone();
        bad["nixl_observation"]["worker_observations_sha256"] = json!("1".repeat(64));
        assert!(valid(&bad).is_err());
        assert!(replay_with_phase_receipt("prefill", &bad).is_err());
        let mut unranked = probe;
        unranked["nixl_observation"]["worker_observations"][0]
            .as_object_mut()
            .unwrap()
            .remove("dp_rank");
        // Bind the edited list so a stale digest cannot hide a missing rank check.
        seal(&mut unranked);
        assert!(valid(&unranked).is_err());
        assert!(replay_with_phase_receipt("prefill", &unranked).is_err());
    }

    fn replay_with_phase_receipt(
        selected: &str,
        receipt: &Value,
    ) -> crate::replay::ReplayResult<()> {
        use crate::replay::{ReplayEngineConfig, ReplayTopology};
        let groups = json!([{"name":"full","kind":"attention","num_layers":1,"block_size_tokens":16,
            "page_size_bytes":64,"prefix_cacheable":true,"transfer_bytes_per_block":64}]);
        let role = |phase| {
            // An old shared deployment row omits worker_type. A bound capture still identifies its role.
            let provenance = if phase == selected {
                receipt.to_string()
            } else {
                String::new()
            };
            json!({"rank":{"worker_type":phase,"vllm_version":"0.33.0","enable_prefix_caching":false,
                "kv_cache_groups":groups,"kv_cache_capacity_bytes":2048,
                "timing_model":{"type":"external","provider":"ais","config":{
                    "system":"gpu","backend":"vllm","backend_version":"0.33.0","model":"example",
                    "fpm_profile":{"model":"example","deployments":[{"system":"gpu","backend":"vllm",
                        "backend_version":"0.33.0","tp":1,"pp":1,"dp":1,"moe_tp":1,"moe_ep":1,
                        "resources":{"cache_layout":"grouped","cache_groups":groups,
                            "runtime_memory":{"kv_cache_bytes":2048,"provenance":provenance}}}]}}}}})
        };
        let engine: ReplayEngineConfig =
            serde_json::from_value(json!({"prefill":role("prefill"),"decode":role("decode")}))
                .unwrap();
        let topology: ReplayTopology = serde_json::from_value(json!({"kind":"disaggregated","prefill":{"initial_workers":1},"decode":{"initial_workers":1}})).unwrap();
        engine.validate_topology(&topology).map(|_| ())
    }

    #[test]
    fn bound_single_phase_receipts_apply_only_to_the_captured_role() {
        for (phase, other) in [("prefill", "decode"), ("decode", "prefill")] {
            let receipt = json!({"source":"bound_collection_phases","phases":{(phase):{
                "source":"runtime_observations","launch":{"worker_type":phase,"topology":{"tp":1,"dp":1}},
                "rank_capacities":[{"phase":phase,"tp_rank":0,"dp_rank":0,"kv_cache_bytes":2048}],
                "artifacts":[{"evidence":{"kind":"worker","phase":phase,"tp_rank":0,"dp_rank":0}},
                    {"evidence":{"kind":"scheduler","phase":phase,"dp_rank":0}}]}}});
            replay_with_phase_receipt(phase, &receipt).unwrap();
            let error = replay_with_phase_receipt(other, &receipt).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("no bound collection phase for {other}")),
                "{error}"
            );

            let mut limited = receipt;
            limited["phases"][phase]["rank_capacities"][0]["kv_cache_bytes"] = json!(1024);
            let error = replay_with_phase_receipt(phase, &limited).unwrap_err();
            assert!(error.to_string().contains("kv_cache_bytes"), "{error}");
            let error = replay_with_phase_receipt(other, &limited).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("no bound collection phase for {other}")),
                "{error}"
            );
        }
    }

    #[test]
    fn historical_shared_workers_supply_only_evidence_for_the_selected_phase() {
        let prefill = json!({"evidence":{"kind":"worker","phase":"prefill","attention_backend":"prefill_backend",
            "raw_cache_config":{"kv_cache_layout":"HND"}}});
        let shared = json!({"evidence":{"kind":"worker","attention_backend":"shared",
            "raw_cache_config":{"kv_cache_layout":"NHD"}}});
        let tagged_only = json!({"artifacts":[prefill]});
        assert_eq!(observe(tagged_only.clone(), "prefill").workers.len(), 1);
        assert!(observe(tagged_only.clone(), "decode").workers.is_empty());
        replay_with_phase_receipt("decode", &tagged_only).unwrap();

        let mixed = json!({"artifacts":[prefill, shared]});
        let mut decode = observe(mixed, "decode");
        decode
            .select("decode", Some("shared"), None, None, None, false)
            .unwrap();
        assert_eq!(decode.workers.len(), 1);
        assert_eq!(decode.workers[0].backends, ["shared"]);
        assert_eq!(
            decode.workers[0].gpu_cache_layout.as_ref().unwrap().names(),
            ["LBNHC"]
        );
    }

    #[test]
    fn imported_anonymous_workers_must_match_every_dp_peer_at_their_tp_rank() {
        fn imported(names: Value, tp: u64, phase: &str) -> NixlIdentity {
            let width = names.as_array().unwrap().len() as u64;
            let probe = legacy_probe(names);
            let mut id =
                NixlIdentity::observed(None, &probe.to_string(), Some(width), Some(tp), None)
                    .unwrap();
            id.select(phase, None, None, None, None, false).unwrap();
            id
        }
        let mut missing = NixlIdentity::observed(None, "", Some(2), Some(1), None).unwrap();
        missing
            .select("prefill", None, None, None, None, false)
            .unwrap();
        let mixed = imported(json!(["a", "b"]), 1, "decode");
        assert!(missing.mismatch(&mixed).is_some());
        assert!(mixed.mismatch(&missing).is_some());
        assert!(
            missing
                .mismatch(&imported(json!(["a", null]), 1, "decode"))
                .is_none()
        );
        for (tp, p, d, legal) in [
            (1, json!(["a", "b"]), json!(["a", "b"]), false),
            (1, json!(["a", null]), json!([null, "a"]), true),
            (2, json!(["a", "a", "b", "b"]), json!(["a", "b"]), true),
            (2, json!(["a", "a", "a", "b"]), json!(["a", "b"]), false),
            (
                2,
                json!(["a", "a", "b", null]),
                json!([["b", "c"], "a"]),
                true,
            ),
        ] {
            let p = imported(p, tp, "prefill");
            let d = imported(d, tp, "decode");
            assert_eq!(p.mismatch(&d).is_none(), legal);
            assert_eq!(d.mismatch(&p).is_none(), legal);
        }
    }

    #[test]
    fn complete_anonymous_cells_must_describe_the_same_physical_workers() {
        let cell = |names: Value| {
            let captures = json!({"source":"runtime_observations","observation_schema":"aisimulate-runtime-observation/v1",
                "observations_index":{"path":"observations.json","sha256":"0".repeat(64)},"runtime_settings":{"parallel_config":{"tensor_parallel_size":2}},"artifacts":(["worker-a","worker-b","scheduler"].map(|p| json!({"path":p,"sha256":"0".repeat(64)}))),"worker_attention_backends":names,
                "rank_capacities":[{"phase":"prefill","tp_rank":0,"dp_rank":0},{"phase":"prefill","tp_rank":1,"dp_rank":0}]});
            json!({"runtime_memory":{"provenance":captures.to_string()}})
        };
        let select = |cells: Vec<Value>| {
            let profile =
                json!({"observation_provenance":"source_references","cell_observations":cells});
            let mut id =
                NixlIdentity::observed(None, &profile.to_string(), Some(2), Some(2), None).unwrap();
            id.select("prefill", None, None, None, None, false)
        };
        assert!(select(vec![cell(json!(["a", "b"])), cell(json!(["b", "a"]))]).is_ok());
        assert!(select(vec![cell(json!(["a", null])), cell(json!(["b", null]))]).is_ok());
        assert!(select(vec![cell(json!(["a", "a"])), cell(json!(["b", "b"]))]).is_err());
        // Every two cells share a possibility. All three together still have no consistent assignment.
        assert!(
            select(vec![
                cell(json!([["a", "b"], "x"])),
                cell(json!([["b", "c"], "x"])),
                cell(json!([["a", "c"], "x"]))
            ])
            .is_err()
        );
    }

    #[test]
    fn unsupported_runtime_probe_versions_are_errors_at_a_recognized_location() {
        let future = json!({"schema_version":"aisimulate-onboarding-runtime-probe/v99"});
        let cell =
            json!({"cell_observations":[{"runtime_memory":{"provenance":future.to_string()}}]});
        for value in [future.clone(), json!({"runtime_probe":future}), cell] {
            assert!(NixlIdentity::observed(None, &value.to_string(), None, None, None).is_err());
        }
        assert!(
            NixlIdentity::observed(
                None,
                r#"{"schema_version":"unrelated/v99"}"#,
                None,
                None,
                None
            )
            .is_ok()
        );
    }

    #[test]
    fn gpu_layout_is_common_to_one_engine_and_registration_is_local_to_a_worker() {
        let identity = |phase: &str,
                        layouts: &[(u64, u64, Option<&str>, bool)],
                        scheduler: Option<&str>| {
            let mut records = layouts.iter().map(|(dp,tp,layout,host)| json!({"kind":"worker","phase":phase,
                "dp_rank":dp,"tp_rank":tp,"raw_cache_config":{"kv_cache_layout":layout},
                "resolved_config":{"model_config":{"use_mla": false},"kv_transfer_config":{
                    "kv_buffer_device": if *host { "cpu" } else { "cuda" }, "enable_permute_local_kv":true}}})).collect::<Vec<_>>();
            records.push(json!({"kind":"scheduler","phase":phase,"dp_rank":0,"raw_cache_config":{"kv_cache_layout":scheduler}}));
            let artifacts = records
                .iter()
                .map(|r| json!({"evidence":r}))
                .collect::<Vec<_>>();
            let mut id = NixlIdentity::observed(
                None,
                &json!({"artifacts":artifacts}).to_string(),
                Some(layouts.len() as u64),
                Some(2),
                None,
            )?;
            id.select(phase, None, None, Some("0.33.0"), None, false)?;
            Ok::<_, AicError>(id)
        };
        let p = identity(
            "prefill",
            &[(0, 0, Some("BLHNC"), false), (0, 1, None, false)],
            None,
        )
        .unwrap();
        let d = identity(
            "decode",
            &[(0, 0, None, false), (0, 1, Some("BLNHC"), false)],
            None,
        )
        .unwrap();
        assert_eq!(p.mismatch(&d).unwrap().0, "kv_cache_layout");
        let none = [(0, 0, None, false), (0, 1, None, false)];
        assert!(
            p.mismatch(&identity("decode", &none, Some("BLNHC")).unwrap())
                .is_some()
        );
        assert!(
            p.mismatch(&identity("decode", &none, Some("BLHNC")).unwrap())
                .is_none()
        );
        assert!(
            identity(
                "prefill",
                &[(0, 0, Some("BLNHC"), false), (0, 1, None, false)],
                Some("BLHNC")
            )
            .is_err()
        );
        let host = [(0, 0, Some("LBNHC"), true), (0, 1, Some("LBNHC"), false)];
        let a = identity("prefill", &host, None).unwrap();
        assert!(
            a.mismatch(&identity("decode", &host, None).unwrap())
                .is_none()
        );
        assert!(
            identity(
                "prefill",
                &[
                    host[0],
                    host[1],
                    (1, 0, Some("BLHNC"), false),
                    (1, 1, None, false)
                ],
                None
            )
            .is_ok()
        );
    }

    #[test]
    fn hybrid_attention_views_and_wrapped_state_specs_constrain_the_handoff() {
        let view = json!({"shape":[10,2,16,4],"stride_bytes":[4096,128,8,2],"block_axis":0});
        let standard = "vllm.model_executor.layers.attention.Attention";
        let wrapped = json!({"kind":"state","spec_type":"vllm.v1.kv_cache_interface.UniformTypeKVCacheSpecs",
            "layer_specs":{"s":{"spec_type":"vllm.v1.kv_cache_interface.MambaSpec"}}});
        let mut row = json!({"schema_version":"aisimulate-runtime-observation/v1","runtime":{"version":"0.33.0"},
            "cache":{"groups":[{"kind":"attention","layer_classes":{"a":standard,"b":standard}},wrapped],
            "tensor_allocations":[{"layers":["a","b"],"host_resident":false,"layer_stride":1024}],
            "layer_tensors":{"a":[view],"b":[view]}}});
        let w = Worker::observed(&row, None).unwrap();
        assert_eq!(w.gpu_cache_layout, Layouts::named("BLHNC"));
        assert!(w.requires_hma);
        let mut mixed = row.clone();
        mixed["cache"]["groups"][0]["layer_classes"]["b"] = json!("custom.UnknownAttention");
        let w = Worker::observed(&mixed, None).unwrap();
        assert_eq!(w.use_mla, None);
        assert_eq!(w.gpu_cache_layout, Layouts::named("BLHNC"));
        row["raw_cache_config"] = json!({"kv_cache_layout":"LBNHC"});
        assert!(Worker::observed(&row, None).is_err());
        row["cache"]["layer_tensors"] = json!({});
        let w = Worker::observed(&row, None).unwrap();
        assert!(!w.accepts_layout("LBHNC", "LBNHC", Some("0.33.0"), false));
        row["resolved_config"] = json!({"model_config":{"use_mla":true},"kv_transfer_config":{
            "kv_buffer_device":"cpu","enable_permute_local_kv":true}});
        assert_eq!(
            Worker::observed(&row, None).unwrap().kv_cache_layout,
            Layouts::named("LBNHC")
        );
    }

    #[test]
    fn attention_specs_identify_decoder_layouts_for_subclasses() {
        let subclass = "vllm.model_executor.layers.attention.prefill_prefix_lm_attention.PrefillPrefixLMAttention";
        let view = json!({"shape":[10,2,64,16],"stride_bytes":[10240,2048,32,2],"block_axis":0});
        let mut rank = json!({"schema_version":"aisimulate-runtime-observation/v1","runtime":{"version":"0.33.0"},
            "cache":{"groups":[{"kind":"attention","layer_names":["a","b"],"layer_classes":{"a":subclass,"b":subclass}}],
                "tensor_allocations":[{"layers":["a","b"],"host_resident":false,"layer_stride":4096}],
                "layer_tensors":{"a":[view],"b":[view]}}});
        let class_only = Worker::observed(&rank, None).unwrap();
        assert_eq!(class_only.use_mla, Some(false));
        assert_eq!(class_only.gpu_cache_layout, Layouts::named("BLHNC"));
        for (spec, ordinary) in [
            ("FullAttentionSpec", true),
            ("SlidingWindowSpec", true),
            ("SinkFullAttentionSpec", true),
            ("MLAAttentionSpec", false),
            ("SlidingWindowMLASpec", false),
            ("HiddenStateCacheSpec", false),
            ("UniformTypeKVCacheSpecs", false),
        ] {
            let spec = format!("vllm.v1.kv_cache_interface.{spec}");
            for wrapped in [false, true] {
                let group = &mut rank["cache"]["groups"][0];
                if wrapped {
                    group["spec_type"] =
                        json!("vllm.v1.kv_cache_interface.UniformTypeKVCacheSpecs");
                    group["layer_specs"] = json!({"a":{"spec_type":spec},"b":{"spec_type":spec}});
                } else {
                    group["spec_type"] = json!(spec);
                    group.as_object_mut().unwrap().remove("layer_specs");
                }
                let worker = Worker::observed(&rank, None).unwrap();
                assert_eq!(worker.use_mla, ordinary.then_some(false));
                if ordinary {
                    assert_eq!(worker.gpu_cache_layout, Layouts::named("BLHNC"));
                } else {
                    assert_eq!(worker.gpu_cache_layout, None);
                }
            }
        }
    }

    #[test]
    fn inkling_windows_constrain_layout_without_reporting_ordinary_head_dimensions() {
        let class = "vllm.models.inkling.nvidia.sconv_swa_attn.InklingConvState";
        let full = "vllm.v1.kv_cache_interface.FullAttentionSpec";
        let sliding = "vllm.v1.kv_cache_interface.SlidingWindowSpec";
        let view = json!({"shape":[8,2,4,8],"stride_bytes":[256,64,16,2],"block_axis":0});
        let mut row = json!({"schema_version":"aisimulate-runtime-observation/v1","runtime":{"version":"0.32.0"},
            "cache":{"groups":[{"kind":"attention","spec_type":full,"layer_names":["a"]},
                {"kind":"convolution","spec_type":sliding,"layer_classes":{"b":class,"c":class}}],
                "tensor_allocations":[{"layers":["a"],"host_resident":false,"layer_stride":0},
                    {"layers":["b","c"],"host_resident":false,"layer_stride":128}],
                "layer_tensors":{"a":view,"b":view,"c":view}}});
        let worker = Worker::observed(&row, None).unwrap();
        assert_eq!(worker.gpu_cache_layout, Layouts::named("BLHNC"));
        assert_eq!(
            worker.metadata.layer_heads.keys().collect::<Vec<_>>(),
            ["a"]
        );
        row["cache"]["groups"][0]["layer_specs"] = json!({"a":{"spec_type":"unknown"}});
        assert_eq!(
            Worker::observed(&row, None).unwrap().metadata.layer_heads["a"].num_kv_heads,
            Some(2)
        );
        row["cache"]["groups"][0]["layer_specs"] = json!({"a":{"spec_type":sliding}});
        assert!(Worker::observed(&row, None).is_err());
        row["cache"]["groups"][0]["spec_type"] =
            json!("vllm.v1.kv_cache_interface.UniformTypeKVCacheSpecs");
        assert!(Worker::observed(&row, None).is_ok());
    }

    #[test]
    fn observed_head_geometry_and_connector_mode_survive_worker_compaction() {
        let identity = |heads: u64, dim: u64, compact: bool, connector: &str| {
            let spec = "vllm.v1.kv_cache_interface.FullAttentionSpec";
            let row = json!({"schema_version":"aisimulate-runtime-observation/v1","kind":"worker",
                "resolved_config":{"kv_transfer_config":{"kv_connector":connector}},
                "raw_cache_config":{"groups":[{"spec_type":spec,"layer_names":["a"],"num_kv_heads":heads,"head_size":dim}]},
                "cache":{"groups":[{"kind":"attention","spec_type":spec,"layer_names":["a"]}]}});
            let evidence = if compact {
                json!({"worker_observations":NixlIdentity::compact_workers(&[row], None).unwrap()})
            } else {
                json!({"artifacts":[{"evidence":row}]})
            };
            let mut id =
                NixlIdentity::observed(None, &evidence.to_string(), Some(2), Some(2), None)
                    .unwrap();
            id.select("decode", None, None, None, None, false).unwrap();
            id
        };
        let prefill = identity(2, 128, false, "NixlPullConnector");
        for compact in [false, true] {
            for (heads, width, connector, expected) in [
                (2, 128, "NixlConnector", None),
                (4, 128, "NixlConnector", Some("num_kv_heads")),
                (2, 64, "NixlConnector", Some("head_size")),
                (2, 128, "NixlPushConnector", Some("transfer_mode")),
            ] {
                assert_eq!(
                    prefill
                        .mismatch(&identity(heads, width, compact, connector))
                        .map(|d| d.0),
                    expected
                );
            }
        }
        let model = |count, width| {
            observe(
                json!({"runtime_settings":{"model_config":{"use_mla":false,
            "hf_config":{"model_type":"llama"},
            "hf_text_config":{"model_type":"llama","num_key_value_heads":count,"head_dim":width}}}}),
                "decode",
            )
        };
        assert_eq!(
            model(4, 128).mismatch(&model(8, 128)).unwrap().0,
            "num_kv_heads"
        );
        assert_eq!(
            model(4, 128).mismatch(&model(4, 64)).unwrap().0,
            "head_size"
        );
        assert!(model(4, 128).mismatch(&NixlIdentity::default()).is_none());
    }

    #[test]
    fn effective_model_geometry_depends_on_the_recorded_converter() {
        let model = |over| {
            observe(
                json!({"runtime_settings":{"model_config":{
            "use_mla":false,"hf_overrides":over}}}),
                "decode",
            )
        };
        for family in ["falcon", "unknown"] {
            let first = model(
                json!({"model_type":family,"n_head_kv":4,"multi_query":true,"new_decoder_architecture":false}),
            );
            let second = model(
                json!({"model_type":family,"n_head_kv":8,"multi_query":true,"new_decoder_architecture":false}),
            );
            assert!(first.mismatch(&second).is_none());
        }
        let partial = |n| model(json!({"model_type":"qwen2","num_attention_groups":n}));
        assert!(partial(4).mismatch(&partial(8)).is_none());
        let shadowed = json!({"model_type":"qwen2","num_key_value_heads":4});
        let resolved = json!({"model_type":"qwen2","num_key_value_heads":4,"n_head_kv":8});
        assert!(
            model(shadowed.clone())
                .mismatch(&model(resolved.clone()))
                .is_none()
        );
        for (overlay, effective, expected) in [
            (shadowed.clone(), Value::Null, None),
            (shadowed, resolved.clone(), Some(8)),
            (resolved, Value::Null, Some(8)),
            (
                json!({"model_type":"qwen2","n_head_kv":null,"num_kv_heads":null,"num_key_value_heads":4}),
                Value::Null,
                None,
            ),
        ] {
            let config =
                json!({"model_config":{"hf_overrides":overlay,"hf_text_config":effective}});
            assert_eq!(
                TransferMetadata::configured(&config, Some(false), None, &Value::Null)
                    .unwrap()
                    .model_heads
                    .num_kv_heads,
                expected
            );
        }
        let layers = |n| model(json!({"model_type":"nemotron_h","num_hidden_layers":n}));
        // NemotronH's setter ignores this scalar. A converter result records the actual count.
        assert!(layers(3).mismatch(&layers(4)).is_none());
        let converted = |n| {
            observe(
                json!({"runtime_settings":{"model_config":{"model_arch_config":{
                    "model_type":"nemotron_h","total_num_hidden_layers":n}}}}),
                "decode",
            )
        };
        assert_eq!(
            converted(3).mismatch(&converted(4)).unwrap().0,
            "num_hidden_layers"
        );
        assert!(layers(3).mismatch(&model(json!({}))).is_none());
    }

    #[test]
    fn compact_model_hash_and_rank_geometry_follow_the_selected_decoder() {
        let role = |arch, model: Value, measured: Option<(u64, u64)>| {
            let mut evidence = json!({"runtime_settings":{"model_config":model}});
            if let Some((heads, dim)) = measured {
                let spec = "vllm.v1.kv_cache_interface.FullAttentionSpec";
                evidence["artifacts"] = json!([{"evidence":{"kind":"worker","schema_version":"aisimulate-runtime-observation/v1",
                    "raw_cache_config":{"groups":[{"spec_type":spec,"layer_names":["a"],"num_kv_heads":heads,"head_size":dim}]},
                    "cache":{"groups":[{"kind":"attention","spec_type":spec,"layer_names":["a"]}]}}}]);
            }
            let mut id =
                NixlIdentity::observed(None, &evidence.to_string(), Some(2), Some(2), Some(arch))
                    .unwrap();
            id.select("decode", None, None, None, None, false).unwrap();
            id
        };
        let qwen = |width, measured| {
            role(
                "Qwen2ForCausalLM",
                json!({
                    "use_mla":false,"hf_overrides":{"head_dim":width}
                }),
                measured,
            )
        };
        for measured in [None, Some((4, 64))] {
            // The checkpoint's 512 hidden channels / 8 query heads give both physical caches
            // width 64. NIXL hashes the selected model converter's explicit 64 or 128.
            let a = qwen(64, measured);
            assert!(a.mismatch(&qwen(64, None)).is_none());
            assert_eq!(
                a.mismatch(&qwen(128, Some((4, 64)))).unwrap().0,
                "head_size"
            );
        }
        let nemotron = |query, kv, dim| {
            role(
                "NemotronHForCausalLM",
                json!({"hf_overrides":{
                    "num_attention_heads":query,"num_key_value_heads":kv,"head_dim":dim
                }}),
                None,
            )
        };
        let a = nemotron(8, 4, 128);
        let b = nemotron(16, 8, 64);
        // Projection shapes and cache page bytes agree. At TP2 this is 2 x 128 versus 4 x 64.
        assert!(a.mismatch(&nemotron(8, 4, 128)).is_none());
        assert!(a.mismatch(&b).is_some());
        assert!(b.mismatch(&a).is_some());
        let sparse = |observed| role("NemotronHForCausalLM", json!({}), observed);
        assert!(a.mismatch(&sparse(None)).is_none());
        assert!(a.mismatch(&sparse(Some((2, 128)))).is_none());
        assert_eq!(
            a.mismatch(&sparse(Some((4, 64)))).unwrap().0,
            "num_kv_heads"
        );
        assert_eq!(
            sparse(Some((4, 64))).mismatch(&a).unwrap().0,
            "num_kv_heads"
        );
    }

    #[test]
    fn converter_and_constructor_read_their_own_hf_configuration() {
        let configured = |arch, model: Value| {
            TransferMetadata::configured(
                &json!({"model_config":model}),
                None,
                Some(arch),
                &Value::Null,
            )
            .unwrap()
        };
        let arch = "NemotronHForCausalLM";
        let settings = json!({"hf_config":{"model_type":"nemotron_h","head_dim":128,"num_key_value_heads":4,
            "text_config":{"model_type":"qwen2","n_head_kv":8,"head_dim":96,"num_hidden_layers":16}},
            "hf_overrides":{"num_key_value_heads":16,"head_dim":32}});
        let facts = configured(arch, settings.clone());
        assert_eq!(facts.model_heads.num_kv_heads, Some(8));
        assert_eq!(facts.model_heads.head_size, Some(96));
        assert_eq!(facts.num_hidden_layers, Some(16));
        let rank = facts
            .uniform_attention
            .unwrap()
            .rank_heads(2, Some(arch))
            .unwrap();
        assert_eq!(rank.num_kv_heads, Some(2));
        assert_eq!(rank.head_size, Some(128));
        let mut resolved = settings;
        resolved["model_arch_config"] = json!({"head_size":112,"total_num_kv_heads":12});
        let direct = configured(arch, resolved);
        assert_eq!(direct.model_heads.head_size, Some(112));
        assert_eq!(direct.model_heads.num_kv_heads, Some(12));

        // Rank heads use num_key_value_heads. The ordinary converter's higher-priority
        // KV aliases and head-size fallback can remain on an unobserved checkpoint.
        let sparse = |hf| configured("Qwen2ForCausalLM", json!({"hf_overrides":hf}));
        assert!(
            sparse(json!({"num_key_value_heads":4,"hidden_size_per_head":64}))
                .model_heads
                .is_empty()
        );
        let explicit = sparse(json!({"n_head_kv":8,"head_dim":null,"hidden_size_per_head":96}));
        assert_eq!(explicit.model_heads.num_kv_heads, Some(8));
        assert_eq!(explicit.model_heads.head_size, Some(96));
        for family in ["falcon", "RefinedWeb", "RefinedWebModel"] {
            let falcon = configured(
                "FalconForCausalLM",
                json!({"hf_overrides":{"model_type":family,
                "new_decoder_architecture":false,"multi_query":true,"n_head_kv":8}}),
            );
            assert_eq!(falcon.model_heads.num_kv_heads, Some(1));
        }
        let base = configured(
            "OtherArchitecture",
            json!({"hf_overrides":{"model_type":"gpt_neox","n_head_kv":8,"head_dim":96}}),
        );
        assert_eq!(base.model_heads.num_kv_heads, Some(8));
        assert_eq!(base.model_heads.head_size, Some(96));
        assert!(base.uniform_attention.is_none());
        let mla = configured(
            "DeepseekV3ForCausalLM",
            json!({"use_mla":false,"hf_overrides":{
            "model_type":"deepseek_v3","kv_lora_rank":512,"head_dim":128}}),
        );
        assert_eq!(mla.model_heads.head_size, None);
        let unidentified = configured(
            "OtherArchitecture",
            json!({"hf_text_config":{"model_type":"qwen2","head_dim":96}}),
        );
        assert!(unidentified.model_heads.is_empty());
    }

    #[test]
    fn source_scope_and_native_architecture_order_survive_compaction() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        let outer = json!({"model_type":"qwen2_vl","architectures":["Qwen2VLForConditionalGeneration"],
                          "text_config":{"model_type":"qwen2_vl_text","architectures":["Qwen2ForCausalLM"],"num_key_value_heads":8}}).to_string();
        std::fs::write(&path, &outer).unwrap();
        let source = json!({"launch":{"model_config":{"path":path, "sha256": format!("{:x}", Sha256::digest(outer.as_bytes()))}}});
        let settings = |overrides| json!({"model_config":{"hf_overrides":overrides}});
        let arch = Some("Qwen2ForCausalLM");
        let project =
            |v| TransferMetadata::configured(&settings(v), Some(false), arch, &source).unwrap();
        assert_eq!(
            project(json!({"head_dim":96})).model_heads.head_size,
            Some(128)
        );
        assert_eq!(
            project(json!({"text_config":{"head_dim":128}}))
                .model_heads
                .head_size,
            Some(128)
        );
        let local = project(json!({"num_key_value_heads":2,"text_config":{"hidden_size":512,"num_attention_heads":8}}))
            .uniform_attention.unwrap().rank_heads(2, arch).unwrap();
        assert_eq!((local.num_kv_heads, local.head_size), (Some(4), Some(64)));
        std::fs::write(&path, r#"{"model_type":"qwen2"}"#).unwrap();
        let needed = settings(json!({"head_dim":128}));
        let error = TransferMetadata::configured(&needed, Some(false), arch, &source)
            .err()
            .unwrap();
        assert!(error.to_string().contains("checkpoint config digest"));
        let saved = json!({"model_config":{"hf_config":{"model_type":"qwen2","head_dim":96},"hf_overrides":{}}});
        let geometry = TransferMetadata::configured(&saved, Some(false), arch, &source).unwrap();
        assert_eq!(geometry.model_heads.head_size, Some(96));
        std::fs::remove_file(&path).unwrap();
        assert_eq!(project(json!({"head_dim":128})).model_heads.head_size, None);

        let base = json!({"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2","n_head_kv":4,
            "head_dim":64,"num_key_value_heads":8,"num_attention_heads":8,"hidden_size":512,"num_hidden_layers":12}).to_string();
        std::fs::write(&path, &base).unwrap();
        let source = json!({"launch":{"model_config":{"path":path,"sha256":format!("{:x}",Sha256::digest(base.as_bytes()))}}});
        let read = |overrides| {
            TransferMetadata::configured(&settings(overrides), Some(false), arch, &source).unwrap()
        };
        let a = read(json!({"n_head_kv":8,"head_dim":128}));
        let b = read(json!({"num_kv_heads":8,"hidden_size_per_head":128}));
        assert_eq!(a.model_heads.num_kv_heads, Some(8));
        assert_eq!(b.model_heads.num_kv_heads, Some(4));
        assert_eq!(b.model_heads.head_size, Some(64));
        assert_eq!(b.num_hidden_layers, Some(12));
        // RWConfig cannot load this checkpoint's explicit read-only head_dim.
        assert!(
            TransferMetadata::configured(
                &settings(json!({"model_type":"RefinedWeb"})),
                Some(false),
                arch,
                &source
            )
            .is_err()
        );
        assert_eq!(
            read(json!({"n_head_kv":null})).model_heads.num_kv_heads,
            None
        );
        assert_eq!(
            read(json!({"head_dim":null,"hidden_size_per_head":96}))
                .model_heads
                .head_size,
            Some(96)
        );

        let effective = json!({"resolved_config":settings(json!({"architectures":["Qwen2ForCausalLM","LlamaForCausalLM"],
                           "hidden_size":512,"num_attention_heads":8,"num_key_value_heads":8,"head_dim":128}))});
        let projected =
            NixlIdentity::compact_workers(&[effective], Some("LlamaForCausalLM")).unwrap();
        let worker: Worker = serde_json::from_value(projected[0].clone()).unwrap();
        assert_eq!(worker.metadata.model_heads.head_size, Some(128));
        let physical = worker
            .metadata
            .uniform_attention
            .unwrap()
            .for_selected(Some("LlamaForCausalLM"))
            .unwrap();
        assert_eq!(
            physical
                .rank_heads(2, Some("LlamaForCausalLM"))
                .unwrap()
                .head_size,
            Some(64)
        );
    }

    #[test]
    fn checkpoint_requires_an_unambiguous_text_child_or_the_recorded_selection() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        let child = json!({"model_type":"qwen2", "hidden_size":512, "num_attention_heads":8});
        for keys in [
            vec!["decoder"],
            vec!["text_config"],
            vec!["text_config", "decoder"],
        ] {
            let mut config = json!({"model_type":"qwen2"});
            for key in &keys {
                config[*key] = child.clone();
            }
            let bytes = config.to_string();
            std::fs::write(&path, &bytes).unwrap();
            let source = json!({"launch":{"model_config":{"path":path,"sha256":format!("{:x}",Sha256::digest(bytes.as_bytes()))}}});
            for capture in [true, false] {
                let mut settings =
                    json!({"model_config":{"hf_overrides":{},"trust_remote_code":false}});
                if capture {
                    settings["model_config"]["hf_text_config"] = child.clone();
                }
                let result = TransferMetadata::configured(
                    &settings,
                    Some(false),
                    Some("Qwen2ForCausalLM"),
                    &source,
                );
                assert_eq!(
                    result.is_ok(),
                    capture || keys.len() == 1,
                    "{keys:?} {capture}"
                );
            }
        }
    }

    #[test]
    fn digest_bound_checkpoint_requires_a_json_object() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        let model = json!({"hf_overrides":{}});
        for bytes in [b"{truncated".as_slice(), b"[]"] {
            std::fs::write(&path, bytes).unwrap();
            let mut source = json!({"launch":{"model_config":{"path":path,"sha256":format!("{:x}",Sha256::digest(bytes))}}});
            assert!(heads::checkpoint(&model, &source, None).unwrap().is_err());
            source["launch"]["model_config"]["sha256"] = json!("0".repeat(64));
            assert!(
                heads::checkpoint(&model, &source, None)
                    .unwrap()
                    .err()
                    .unwrap()
                    .to_string()
                    .contains("digest")
            );
            std::fs::remove_file(&path).unwrap();
            assert!(heads::checkpoint(&model, &source, None).is_none());
        }
    }

    #[test]
    fn checkpoint_class_precedes_converter_name_and_post_load_mappings() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        let bytes = br#"{"model_type":"qwen2","num_attention_heads":8,"num_key_value_heads":8,"hidden_size":512,
            "extra":[Infinity,-Infinity,NaN,"NaN and \"Infinity\""],"architectures":["Qwen2ForCausalLM"]}"#;
        std::fs::write(&path, bytes).unwrap();
        let source = json!({"launch":{"model_config":{"path":path,"sha256":format!("{:x}",Sha256::digest(bytes))}}});
        for family in ["qwen2_moe", "falcon"] {
            let mut updates = json!({"model_type":family,"new_decoder_architecture":true,
                "hidden_size_per_head":128, "auto_map":{"AutoConfig":"custom.FalconConfig"}});
            let project = |overrides: &Value| {
                TransferMetadata::configured(
                    &json!({"model_config":{"hf_overrides":overrides,"trust_remote_code":true}}),
                    Some(false),
                    Some("Qwen2ForCausalLM"),
                    &source,
                )
                .unwrap()
            };
            let baseline = project(&updates).model_heads;
            assert_eq!(
                (baseline.num_kv_heads, baseline.head_size),
                (Some(8), Some(128))
            );
            updates["n_head_kv"] = json!(4);
            assert_eq!(project(&updates).model_heads.num_kv_heads, Some(4));
        }

        // Qwen2Config.to_dict() retains the class name even when the instance selects
        // the Falcon converter. Both aliases hash as one multi-query head.
        for kv in [8, 4] {
            let overrides = json!({"model_type":"falcon","new_decoder_architecture":false,
                "multi_query":true,"n_head_kv":kv});
            let mut serialized = overrides.clone();
            serialized["model_type"] = json!("qwen2");
            for (class, checkpoint) in [("qwen2", &source), ("mixtral", &Value::Null)] {
                serialized["model_type"] = json!(class);
                let settings = json!({"model_config":{"hf_config":serialized,
                    "hf_overrides":overrides, "trust_remote_code":false}});
                let heads = TransferMetadata::configured(&settings, Some(false), None, checkpoint)
                    .unwrap()
                    .model_heads;
                assert_eq!(heads.num_kv_heads, Some(1));
            }
        }
    }

    #[test]
    fn verified_wrappers_initialize_the_child_before_text_overrides() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        for (family, heads, width) in [
            ("llava", 32, 64),
            ("llava_next", 32, 64),
            ("idefics2", 8, 64),
            ("voxtral", 8, 128),
        ] {
            let bytes =
                json!({"model_type":family, "text_config":{"hidden_size":2048}}).to_string();
            std::fs::write(&path, &bytes).unwrap();
            let source = json!({"launch":{"model_config":{"path":path,"sha256":format!("{:x}",Sha256::digest(bytes.as_bytes()))}}});
            let project = |overrides| {
                TransferMetadata::configured(
                    &json!({"model_config":{"hf_overrides":overrides}}),
                    Some(false),
                    None,
                    &source,
                )
                .unwrap()
            };
            let baseline = project(json!({})).model_heads;
            assert_eq!(
                (baseline.num_kv_heads, baseline.head_size),
                (Some(heads), Some(width))
            );
            let edited = project(json!({"text_config":{"model_type":"qwen2_moe",
                "n_head_kv":4,"hidden_size":4096}}))
            .model_heads;
            assert_eq!(
                (edited.num_kv_heads, edited.head_size),
                (Some(4), Some(width))
            );
        }
    }

    #[test]
    fn qwen_vl_initializes_the_text_model_before_serving_overrides() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        for (family, architecture) in [
            ("qwen2_vl", "Qwen2VLForConditionalGeneration"),
            ("qwen2_5_vl", "Qwen2_5_VLForConditionalGeneration"),
        ] {
            // A sparse draft can retain the ordered names and an outer scalar alone.
            let sparse = |names: &[&str]| {
                let settings =
                    json!({"model_config":{"hf_overrides":{"architectures":names,"head_dim":96}}});
                TransferMetadata::configured(
                    &settings,
                    Some(false),
                    Some(architecture),
                    &Value::Null,
                )
                .unwrap()
                .model_heads
                .head_size
            };
            assert_eq!(sparse(&["UnregisteredModel", architecture]), None);
            assert_eq!(sparse(&["Qwen2ForCausalLM", architecture]), Some(96));
            let offline = json!({"model_config":{"hf_overrides":{"architectures":[architecture],
                "model_type":"qwen2","head_dim":96}}});
            assert_eq!(
                TransferMetadata::configured(
                    &offline,
                    Some(false),
                    Some(architecture),
                    &json!({"launch":{"model_config":{"path":"/unavailable/config.json"}}})
                )
                .unwrap()
                .model_heads
                .head_size,
                None
            );

            let flat = json!({"model_type":family,"architectures":[architecture],
                "hidden_size":1536,"num_attention_heads":12,"num_key_value_heads":2,
                "num_hidden_layers":28,"head_dim":192,"n_head_kv":1});
            let nested = json!({"hidden_size":512,"num_attention_heads":8,"num_key_value_heads":8});
            let mut typed = nested.clone();
            typed["model_type"] = json!(format!("{family}_text"));
            for (text, kv_heads, width) in
                [(None, 2, 128), (Some(nested), 8, 64), (Some(typed), 8, 64)]
            {
                let mut checkpoint = flat.clone();
                if let Some(text) = text {
                    checkpoint["text_config"] = text;
                }
                let data = serde_json::to_vec(&checkpoint).unwrap();
                std::fs::write(&path, &data).unwrap();
                let source = json!({"launch":{"model_config":{"path":path,"sha256":format!("{:x}",Sha256::digest(&data))}}});
                let facts = |overrides| {
                    TransferMetadata::configured(
                        &json!({"model_config":{"hf_overrides":overrides}}),
                        Some(false),
                        Some(architecture),
                        &source,
                    )
                    .unwrap()
                };
                let observed = |overrides, hash_heads, hash_size| {
                    let projected = facts(overrides);
                    assert_eq!(projected.model_heads.num_kv_heads, Some(hash_heads));
                    assert_eq!(projected.model_heads.head_size, Some(hash_size));
                    let rank = projected
                        .uniform_attention
                        .unwrap()
                        .rank_heads(2, Some(architecture))
                        .unwrap();
                    assert_eq!(
                        (rank.num_kv_heads, rank.head_size),
                        (Some(kv_heads / 2), Some(width))
                    );
                };
                observed(json!({}), kv_heads, width);
                observed(
                    json!({"head_dim":256,"num_key_value_heads":16}),
                    kv_heads,
                    width,
                );
                observed(json!({"text_config":{"head_dim":96,"n_head_kv":4}}), 4, 96);
                observed(
                    json!({"text_config":{"head_dim":null,"hidden_size_per_head":112}}),
                    kv_heads,
                    112,
                );
            }
        }
    }

    #[test]
    fn exact_kv_head_count_must_shard_or_replicate_on_the_selected_tp() {
        for (heads, valid) in [
            (json!(3), false),
            (json!(4), true),
            (json!(1), true),
            (Value::Null, true),
        ] {
            let mut role = NixlIdentity {
                architecture: Some("LlamaForCausalLM".into()),
                tp_size: Some(2),
                metadata: serde_json::from_value(json!({"uniform_attention":{
                    "architecture":"LlamaForCausalLM","ordered_architecture":true,"num_kv_heads":heads,"head_size":64
                }})).unwrap(), ..Default::default()
            };
            assert_eq!(
                role.select("decode", None, None, None, None, false).is_ok(),
                valid
            );
        }
    }

    #[test]
    fn configured_heads_and_attention_owners_must_match_the_selected_role() {
        let qwen = |heads| {
            let mut id = NixlIdentity {
                architecture: Some("Qwen2ForCausalLM".into()), tp_size: Some(2),
                metadata: serde_json::from_value(json!({
                    "uniform_attention":{"architecture":"Qwen2ForCausalLM","ordered_architecture":true,
                                         "num_kv_heads":heads,"divided_head_size":64},
                    "layer_heads":{"model.layers.0.self_attn.attn":{"num_kv_heads":4,"head_size":64}}
                })).unwrap(), ..Default::default()};
            id.select("prefill", None, None, None, None, false)
        };
        assert!(qwen(8).is_ok());
        assert!(qwen(4).is_err());

        let nemotron = |second, layout, measured: &[usize]| {
            let mut id = NixlIdentity {
                architecture: Some("NemotronHForCausalLM".into()),
                metadata: TransferMetadata {
                    nemotron_attention_layers: Some(vec![0, second]),
                    nemotron_state_regions: Some(layout::LayerRegions::exact(BTreeSet::new())),
                    registered_layers: (!measured.is_empty()).then(|| {
                        measured
                            .iter()
                            .map(|i| format!("model.layers.{i}.mixer.attn"))
                            .collect()
                    }),
                    ..Default::default()
                },
                recorded_groups: Some(vec![json!({"kind":"attention","num_layers":2})]),
                workers: vec![Worker {
                    gpu_cache_layout: Layouts::named(layout),
                    ..Default::default()
                }],
                ..Default::default()
            };
            id.select("prefill", None, None, None, None, false)?;
            Ok::<_, AicError>(id)
        };
        assert!(nemotron(1, "LBHNC", &[0, 2]).is_err());
        let layer_major = nemotron(1, "LBHNC", &[]).unwrap();
        assert!(
            layer_major
                .mismatch(&nemotron(1, "LBHNC", &[0, 1]).unwrap())
                .is_none()
        );
        assert!(
            layer_major
                .mismatch(&nemotron(2, "LBHNC", &[]).unwrap())
                .is_some()
        );
        let block_major = nemotron(1, "BLHNC", &[]).unwrap();
        assert!(
            block_major
                .mismatch(&nemotron(2, "BLHNC", &[]).unwrap())
                .is_none()
        );
    }

    #[test]
    fn raw_scheduler_limits_are_bound_to_the_launch_and_rank_records() {
        let settings = json!({"scheduler_config":{"max_num_seqs":8,"max_num_batched_tokens":128},
                              "cache_config":{"gpu_memory_utilization":0.9},
                              "model_config":{"max_model_len":1024}});
        let launch = json!({"collection":{"max_num_seqs":8,"max_num_batched_tokens":128,"max_model_len":1024,"gpu_memory_utilization":0.9}});
        let raw = json!({"source":"runtime_observations","launch":launch,"runtime_settings":settings,
                         "artifacts":[{"evidence":{"kind":"worker","launch":launch,"resolved_config":settings}}]});
        let validate = |entry: &Value| {
            roster::record_cell_memory(&Value::Null, entry, &Value::Null, &mut json!({}))
        };
        assert!(validate(&raw).is_ok());
        for path in [
            "/launch/collection/max_num_batched_tokens",
            "/launch/collection/gpu_memory_utilization",
            "/artifacts/0/evidence/resolved_config/scheduler_config/max_num_seqs",
            "/artifacts/0/evidence/resolved_config/cache_config/gpu_memory_utilization",
            "/artifacts/0/evidence/launch/collection/max_model_len",
            "/artifacts/0/evidence/launch/collection/gpu_memory_utilization",
        ] {
            let mut changed = raw.clone();
            *changed.pointer_mut(path).unwrap() = json!(1);
            assert!(validate(&changed).is_err());
        }
    }

    #[test]
    fn ordered_native_fallback_depends_on_the_first_transformers_class() {
        let select = |first, may_load_dynamic| {
            registry::select(
                [Some(first), Some("NemotronHForConditionalGeneration")].into_iter(),
                Some("0.32.0"),
                false,
                may_load_dynamic,
            )
        };
        assert!(
            select("UnregisteredGenerationName", false).and_then(registry::Registration::decoder)
                == Some(Decoder::NemotronH)
        );
        assert!(select("UnregisteredGenerationName", true).is_none());
        assert!(select("AlbertModel", true).is_none());
        assert!(select("PreTrainedModel", false).is_none());
        assert!(
            select("ReformerModel", true).and_then(registry::Registration::decoder)
                == Some(Decoder::NemotronH)
        );
    }

    #[test]
    fn model_mapping_applies_only_after_a_missing_literal_and_with_trust() {
        for (first, map, trust, native) in [
            ("MissingModel", "AutoConfig", true, true),
            ("MissingModel", "AutoModelForCausalLM", true, false),
            ("MissingModel", "AutoModel", false, true),
            ("ReformerModel", "AutoModel", true, true),
            ("AlbertModel", "AutoModel", true, false),
            ("AlbertModel", "AutoConfig", false, false),
        ] {
            let config = json!({"model_config":{"trust_remote_code":trust, "hf_config":{
                "architectures":[first,"NemotronHForConditionalGeneration"],
                "model_type":"nemotron_h","layer_types":["mlp","full_attention"],
                "auto_map":{map:"modeling_custom.CustomModel"}
            }}});
            let state =
                TransferMetadata::configured(&config, Some(false), None, &Value::Null).unwrap();
            assert_eq!(state.nemotron_attention_layers, native.then_some(vec![1]));
        }
    }

    #[test]
    fn refined_web_connector_and_attention_read_the_initialized_aliases() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        for family in ["RefinedWeb", "RefinedWebModel"] {
            let arch = "FalconForCausalLM";
            let saved = json!({"model_type":family,"architectures":[arch],"n_head":8,
                "n_layer":2,"n_head_kv":8,"hidden_size":512,"multi_query":false,
                "new_decoder_architecture":false});
            let bytes = serde_json::to_vec(&saved).unwrap();
            std::fs::write(&path, &bytes).unwrap();
            let source = json!({"launch":{"model_config":{"path":path,"sha256":format!("{:x}", Sha256::digest(&bytes))}}});
            let check = |model: Value, hashes, rank_heads, width, layers| {
                let state = TransferMetadata::configured(
                    &json!({"model_config":model}),
                    Some(false),
                    Some(arch),
                    &source,
                )
                .unwrap();
                assert_eq!(
                    (state.model_heads.num_kv_heads, state.model_heads.head_size),
                    (Some(hashes), Some(width))
                );
                assert_eq!(state.num_hidden_layers, Some(layers));
                let rank = state
                    .uniform_attention
                    .unwrap()
                    .rank_heads(2, Some(arch))
                    .unwrap();
                assert_eq!(
                    (rank.num_kv_heads, rank.head_size),
                    (Some(rank_heads), Some(width))
                );
            };
            for (updates, hashes, rank_heads, width, layers) in [
                (json!({}), 8, 4, 64, 2),
                (json!({"num_kv_heads":4}), 4, 4, 64, 2),
                (json!({"n_head_kv":4}), 4, 4, 64, 2),
                (
                    json!({"num_kv_heads":4, "new_decoder_architecture":true}),
                    4,
                    2,
                    64,
                    2,
                ),
                (json!({"n_head":4, "num_hidden_layers":3}), 8, 2, 128, 3),
                (json!({"num_attention_heads":4, "n_layer":3}), 8, 2, 128, 3),
            ] {
                check(
                    json!({"hf_overrides":updates}),
                    hashes,
                    rank_heads,
                    width,
                    layers,
                );
            }
            // RWConfig.to_dict() stores n_head and omits its read-only head_dim.
            let mut serialized = saved.clone();
            serialized["hidden_size_per_head"] = json!(128);
            check(json!({"hf_config":serialized}), 8, 4, 64, 2);
        }
    }

    #[test]
    fn registered_rw_constructor_preserves_possible_setter_orders() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        let bytes = br#"{"model_type":"falcon","hidden_size":512,"n_layer":2,"n_head":8,
            "n_head_kv":8,"multi_query":false,"new_decoder_architecture":false}"#;
        std::fs::write(&path, bytes).unwrap();
        let source = json!({"launch":{"model_config":{"path":path,"sha256":format!("{:x}", Sha256::digest(bytes))}}});
        let project = |mut updates: Value| {
            updates["model_type"] = json!("RefinedWeb");
            TransferMetadata::configured(
                &json!({"model_config":{"hf_overrides":updates}}),
                Some(false),
                Some("FalconForCausalLM"),
                &source,
            )
            .unwrap()
        };
        let base = project(json!({}));
        assert_eq!(base.model_heads.num_kv_heads, Some(8));
        assert_eq!(
            project(json!({"n_head_kv":4})).model_heads.num_kv_heads,
            Some(4)
        );
        let ambiguous = project(json!({"num_hidden_layers":4,"n_layer":3,
            "num_attention_heads":4,"n_head":2}));
        assert_eq!(
            ambiguous.possible_model_layers,
            Some(BTreeSet::from([3, 4]))
        );
        assert_eq!(
            ambiguous.possible_head_sizes,
            Some(BTreeSet::from([128, 256]))
        );
        let overrides = json!({"model_type":"RefinedWeb","num_hidden_layers":4,"n_layer":3,
            "num_attention_heads":4,"n_head":2,"hidden_size":512,"multi_query":false,"new_decoder_architecture":false});
        let settings = |layers| {
            json!({"model_config":{"hf_overrides":overrides,
            "model_arch_config":{"total_num_hidden_layers":layers}}})
        };
        let arch = Some("FalconForCausalLM");
        let offline =
            TransferMetadata::configured(&settings(Value::Null), Some(false), arch, &Value::Null)
                .unwrap();
        assert_eq!(
            offline.possible_model_layers,
            ambiguous.possible_model_layers
        );
        let physical = offline.uniform_attention.unwrap();
        let rank = physical.rank_heads(2, arch).unwrap();
        assert_eq!(
            physical.rank_heads(4, arch).unwrap().possible_heads,
            Some(BTreeSet::from([(1, Some(128))]))
        );
        assert_eq!(
            rank.possible_heads.as_ref(),
            Some(&BTreeSet::from([(1, Some(256)), (2, Some(128))]))
        );
        for (heads, width, fits) in [
            (1, 256, true),
            (2, 128, true),
            (1, 128, false),
            (2, 256, false),
        ] {
            let peer = HeadGeometry {
                num_kv_heads: Some(heads),
                head_size: Some(width),
                ..Default::default()
            };
            assert_eq!(rank.mismatch(&peer).is_none(), fits);
            assert_eq!(peer.mismatch(&rank).is_none(), fits);
        }
        for (layers, fits) in [(2, false), (3, true), (4, true)] {
            let resolved =
                TransferMetadata::configured(&settings(json!(layers)), Some(false), arch, &source)
                    .unwrap();
            assert_eq!(TransferMetadata::default().merge(&resolved).is_ok(), fits);
        }
        for (layers, heads, fits) in [(3, 2, true), (4, 4, true), (2, 4, false), (4, 8, false)] {
            let peer = project(json!({"n_layer":layers,"n_head":heads}));
            assert_eq!(ambiguous.possible_mismatch(&peer, true).is_none(), fits);
            assert_eq!(peer.possible_mismatch(&ambiguous, true).is_none(), fits);
            assert_eq!(ambiguous.clone().merge(&peer).is_ok(), fits);
        }
    }

    #[test]
    fn authenticated_decoder_constructor_precedes_recorded_updates() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        for (family, arch, absent_kv, absent_width) in [
            ("qwen2", "Qwen2ForCausalLM", 32, 64),
            ("qwen3", "Qwen3ForCausalLM", 32, 128),
            ("llama", "LlamaForCausalLM", 16, 64),
            ("mistral", "MistralForCausalLM", 8, 64),
            ("nemotron_h", "NemotronHForCausalLM", 8, 128),
            ("falcon", "FalconForCausalLM", 16, 64),
        ] {
            let kv_field = if family == "falcon" {
                "num_kv_heads"
            } else {
                "num_key_value_heads"
            };
            for null in [false, true] {
                // NemotronH rejects both null fields. Mistral accepts a null width only.
                if null && family == "nemotron_h" {
                    continue;
                }
                let mut config = json!({"model_type":family,"architectures":[arch],
                    "num_attention_heads":16,"hidden_size":1024});
                if null {
                    if family != "mistral" {
                        config[kv_field] = Value::Null;
                    }
                    if matches!(family, "llama" | "mistral") {
                        config["head_dim"] = Value::Null;
                    }
                }
                if family == "falcon" {
                    config["new_decoder_architecture"] = json!(true);
                    config["hidden_size"] = json!(512);
                    config["n_embed"] = json!(1024);
                }
                let data = serde_json::to_vec(&config).unwrap();
                std::fs::write(&path, &data).unwrap();
                let source = json!({"launch":{"model_config":{"path":path,"sha256":format!("{:x}",Sha256::digest(&data))}}});
                let project = |overrides| {
                    TransferMetadata::configured(
                        &json!({"model_config":{"hf_overrides":overrides}}),
                        Some(false),
                        Some(arch),
                        &source,
                    )
                    .unwrap()
                };
                let expected_kv = if null && family != "mistral" {
                    16
                } else {
                    absent_kv
                };
                let observed = |overrides, hash_heads, hash_width, rank_width| {
                    let facts = project(overrides);
                    let rank = facts
                        .uniform_attention
                        .unwrap()
                        .rank_heads(2, Some(arch))
                        .unwrap();
                    assert_eq!(
                        (facts.model_heads.num_kv_heads, facts.model_heads.head_size),
                        (Some(hash_heads), Some(hash_width)),
                        "{family} null={null}"
                    );
                    assert_eq!(
                        (rank.num_kv_heads, rank.head_size),
                        (Some(expected_kv / 2), Some(rank_width)),
                        "{family} null={null}"
                    );
                };
                observed(json!({}), expected_kv, absent_width, absent_width);
                // n_head_kv changes the connector hash while the actual cache stays the same.
                let hash_width = if family == "qwen2" { 96 } else { absent_width };
                observed(
                    json!({"n_head_kv":4,"hidden_size_per_head":96}),
                    4,
                    hash_width,
                    absent_width,
                );
                assert_eq!(
                    project(json!({kv_field:null})).model_heads.num_kv_heads,
                    None
                );
                if matches!(family, "llama" | "mistral") {
                    observed(
                        json!({"head_dim":null,"hidden_size_per_head":96}),
                        expected_kv,
                        96,
                        64,
                    );
                }
                if family == "falcon" {
                    observed(json!({"n_embed":2048}), expected_kv, 64, 64);
                    assert_eq!(
                        project(json!({"new_decoder_architecture":null}))
                            .model_heads
                            .num_kv_heads,
                        Some(1)
                    );
                    assert_eq!(
                        project(json!({"new_decoder_architecture":null,"multi_query":null}))
                            .model_heads
                            .num_kv_heads,
                        Some(expected_kv)
                    );
                }
                let updated_width = if matches!(family, "qwen2" | "falcon") {
                    128
                } else {
                    absent_width
                };
                for update in [
                    json!({"hidden_size":2048}),
                    json!({"num_attention_heads":8}),
                ] {
                    observed(update, expected_kv, updated_width, updated_width);
                }
            }
        }
    }

    #[test]
    fn serialized_falcon_config_omits_its_computed_width() {
        let mut config = json!({"model_type":"falcon","num_attention_heads":8,"hidden_size":512,"hidden_size_per_head":128});
        let width = |config: &Value| {
            TransferMetadata::configured(
                &json!({"model_config":{"hf_config":config}}),
                Some(false),
                Some("FalconForCausalLM"),
                &Value::Null,
            )
            .unwrap()
            .model_heads
            .head_size
        };
        assert_eq!(width(&config), Some(64));
        config["new_decoder_architecture"] = Value::Null;
        config["multi_query"] = json!(true);
        let saved = json!({"model_config":{"hf_config":config}});
        assert_eq!(
            TransferMetadata::configured(
                &saved,
                Some(false),
                Some("FalconForCausalLM"),
                &Value::Null
            )
            .unwrap()
            .model_heads
            .num_kv_heads,
            Some(1)
        );
        config["auto_map"] = json!({"AutoConfig":"custom.FalconConfig"});
        assert_eq!(width(&config), Some(128));
        config["head_dim"] = json!(96);
        assert_eq!(width(&config), Some(96));
    }

    #[test]
    fn verified_nemotron_layers_drive_both_positions_and_count() {
        use sha2::{Digest, Sha256};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        let data = br#"{"model_type":"nemotron_h","architectures":["NemotronHForCausalLM"],"hybrid_override_pattern":"**--","num_hidden_layers":4}"#;
        std::fs::write(&path, data).unwrap();
        let source = json!({"launch":{"model_config":{"path":path,"sha256":format!("{:x}",Sha256::digest(data))}}});
        let project = |overrides| {
            TransferMetadata::configured(
                &json!({"model_config":{"hf_overrides":overrides}}),
                None,
                Some("NemotronHForCausalLM"),
                &source,
            )
            .unwrap()
        };
        let baseline = project(json!({"num_hidden_layers":5}));
        assert_eq!(
            (
                baseline.nemotron_attention_layers,
                baseline.num_hidden_layers
            ),
            (Some(vec![0, 1]), Some(4))
        );
        for alias in ["layer_types", "layers_block_type"] {
            let changed = project(json!({alias:["mlp","mlp","full_attention","full_attention"]}));
            assert_eq!(
                (changed.nemotron_attention_layers, changed.num_hidden_layers),
                (Some(vec![2, 3]), Some(4))
            );
        }
    }

    #[test]
    fn nemotron_regions_require_the_first_registered_generation_class() {
        let nemotron = "NemotronHForCausalLM";
        let foreign = "Qwen2MoeForCausalLM";
        let regions = |version, names: &[&str], model_impl| {
            let model = json!({"hf_overrides":{"model_type":"nemotron_h","architectures":names,
                "hybrid_override_pattern":"**--"}, "model_impl":model_impl});
            TransferMetadata::configured(
                &json!({"model_config":model}),
                None,
                Some(nemotron),
                &json!({"runtime":{"version":version}}),
            )
            .unwrap()
            .nemotron_attention_layers
        };
        for version in ["0.31.0", "0.32.0", "0.33.0"] {
            for names in [
                vec!["NemotronHModel", nemotron],
                vec!["UnknownModel", nemotron],
                vec![nemotron, foreign],
                vec!["NemotronHPuzzleForCausalLM", foreign],
                vec![nemotron, nemotron],
            ] {
                assert_eq!(regions(version, &names, "auto"), Some(vec![0, 1]));
            }
            assert_eq!(regions(version, &[foreign, nemotron], "auto"), None);
            assert_eq!(regions(version, &[nemotron], "transformers"), None);
            assert_eq!(
                regions(
                    version,
                    &["NemotronHForConditionalGeneration", foreign],
                    "auto"
                ),
                Some(vec![0, 1])
            );
            assert_eq!(
                regions(version, &["NemotronHForConditionalGeneration"], "vllm"),
                Some(vec![0, 1])
            );
        }
        let normalized = |auto_map: Value| {
            let model = json!({"hf_config":{"model_type":"qwen2","architectures":["Qwen2LMHeadModel"],
                "auto_map":auto_map,"num_attention_heads":8,"num_key_value_heads":4,"hidden_size":512}});
            TransferMetadata::configured(
                &json!({"model_config":model}),
                Some(false),
                None,
                &Value::Null,
            )
            .unwrap()
            .uniform_attention
        };
        assert!(normalized(Value::Null).is_some());
        assert!(normalized(json!({"AutoModel":"custom.Model"})).is_none());
        let names = ["DomynEdgeForCausalLM", nemotron];
        assert_eq!(regions("0.31.0", &names, "auto"), Some(vec![0, 1]));
        assert_eq!(regions("0.32.0", &names, "auto"), Some(vec![0, 1]));
        assert_eq!(regions("0.33.0", &names, "auto"), None);
        assert_eq!(regions("", &names, "auto"), None);
    }

    #[test]
    fn nemotron_state_registration_respects_aliased_mixers() {
        let role = |pattern| {
            let fields = json!({"hf_overrides":{"architectures":["NemotronHForCausalLM","LlamaForCausalLM"],
              "hybrid_override_pattern":pattern}});
            let arch = "NemotronHForCausalLM";
            let mut identity = NixlIdentity::observed(
                None,
                &json!({"runtime_settings":{"model_config":fields}}).to_string(),
                None,
                Some(2),
                Some(arch),
            )
            .unwrap();
            identity
                .select("prefill", None, None, None, None, false)
                .unwrap();
            identity
        };
        let a = role("MMMM-**");
        assert!(a.mismatch(&role("MMM-M**")).is_none());
        assert_eq!(
            a.mismatch(&role("-MMMM**")).unwrap().0,
            "Mamba layer positions"
        );
        assert_eq!(
            role("-MMMM**").mismatch(&a).unwrap().0,
            "Mamba layer positions"
        );
    }

    #[test]
    fn compact_uniform_attention_compares_with_measured_logical_heads_in_either_direction() {
        let config = |family, width| {
            json!({"model_config":{"use_mla":false,"hf_overrides":{
            "model_type":family,"num_attention_heads":8,"hidden_size":1024,"head_dim":width,"num_key_value_heads":4}}})
        };
        for (family, arch, local_width) in [
            ("qwen2", "Qwen2ForCausalLM", 128),
            ("qwen3", "Qwen3ForCausalLM", 64),
        ] {
            let mut compact = observe(json!({"runtime_settings":config(family,64)}), "prefill");
            compact.architecture = Some(arch.to_owned());
            compact.tp_size = Some(8);
            let mut other = config(family, 32);
            other["model_config"]["hf_overrides"]["hidden_size"] = json!(512);
            let mut peer = observe(json!({"runtime_settings":other}), "decode");
            peer.architecture = Some(arch.to_owned());
            peer.tp_size = Some(8);
            assert_eq!(compact.mismatch(&peer).unwrap().0, "head_size");
            assert_eq!(peer.mismatch(&compact).unwrap().0, "head_size");
            assert!(compact.mismatch(&compact).is_none());
            let mut measured = NixlIdentity {
                tp_size: Some(8),
                ..Default::default()
            };
            let heads = |dim| HeadGeometry {
                num_kv_heads: Some(1),
                head_size: Some(dim),
                content_size: Some(512),
                ..Default::default()
            };
            measured
                .metadata
                .layer_heads
                .insert("attention".into(), heads(local_width));
            assert!(compact.mismatch(&measured).is_none());
            measured
                .metadata
                .layer_heads
                .insert("attention".into(), heads(local_width * 2));
            assert_eq!(compact.mismatch(&measured).unwrap().0, "head_size");
            assert_eq!(measured.mismatch(&compact).unwrap().0, "head_size");
            compact.architecture = Some("CustomModel".into());
            assert!(compact.mismatch(&measured).is_none());
        }
    }

    #[test]
    fn cross_tp_transfer_checks_recorded_attention_head_geometry() {
        use crate::perfmodel::FpmCacheGroup;
        use crate::replay::CrossTpTransfer;

        let observed = |count, width, content| NixlIdentity {
            metadata: TransferMetadata {
                layer_heads: BTreeMap::from([(
                    "a".to_owned(),
                    HeadGeometry {
                        num_kv_heads: Some(count),
                        head_size: Some(width),
                        content_size: Some(content),
                        ..Default::default()
                    },
                )]),
                ..Default::default()
            },
            ..Default::default()
        };
        let group = |bytes| {
            serde_json::from_value::<FpmCacheGroup>(json!({
                "name": "full", "kind": "attention", "num_layers": 1,
                "block_size_tokens": 64, "page_size_bytes": bytes,
                "transfer_bytes_per_block": bytes,
            }))
            .unwrap()
        };
        let narrow = observed(4, 64, 64);
        let narrow_group = [group(65_536)];
        let wide_group = [group(32_768)];
        let check = |wide: &NixlIdentity| {
            CrossTpTransfer::for_observed((2, &narrow_group), (4, &wide_group), &narrow, wide)
        };
        assert!(check(&observed(2, 64, 64)).is_ok());
        assert!(check(&NixlIdentity::default()).is_ok());
        assert!(
            CrossTpTransfer::for_observed(
                (2, &narrow_group),
                (4, &wide_group),
                &NixlIdentity::default(),
                &observed(2, 64, 64),
            )
            .is_ok()
        );
        let unpaired = CrossTpTransfer::for_observed(
            (2, &[group(49_152)]),
            (4, &[group(24_576)]),
            &observed(3, 64, 64),
            &NixlIdentity::default(),
        );
        assert!(unpaired.unwrap_err().to_string().contains("num_kv_heads"));
        for (wide, field) in [
            (observed(1, 128, 128), "head_size"),
            (observed(2, 64, 128), "kv_cache_head_width"),
            (observed(1, 64, 64), "num_kv_heads"),
        ] {
            assert!(check(&wide).unwrap_err().to_string().contains(field));
            assert!(
                CrossTpTransfer::for_observed((4, &wide_group), (2, &narrow_group), &wide, &narrow)
                    .unwrap_err()
                    .to_string()
                    .contains(field)
            );
        }
        let configured = |tp, total_heads, width| NixlIdentity {
            tp_size: Some(tp),
            architecture: Some("Qwen3ForCausalLM".into()),
            metadata: serde_json::from_value(json!({"uniform_attention": {
                "architecture": "Qwen3ForCausalLM", "ordered_architecture": true,
                "num_kv_heads": total_heads, "head_size": width
            }}))
            .unwrap(),
            ..Default::default()
        };
        for (narrow, wide) in [
            (configured(2, 8, 64), observed(1, 128, 128)),
            (observed(4, 64, 64), configured(4, 4, 128)),
            (configured(2, 8, 64), configured(4, 4, 128)),
        ] {
            let result =
                CrossTpTransfer::for_observed((2, &narrow_group), (4, &wide_group), &narrow, &wide);
            assert!(result.unwrap_err().to_string().contains("head_size"));
        }
        assert!(check(&configured(4, 8, 64)).is_ok());
        let mut ambiguous = configured(4, 8, 64);
        let heads = &mut ambiguous.metadata.uniform_attention.as_mut().unwrap().heads;
        heads.num_kv_heads = None;
        heads.possible_heads = Some(BTreeSet::from([(4, Some(64)), (8, Some(64))]));
        assert!(check(&ambiguous).is_ok());
        ambiguous
            .metadata
            .uniform_attention
            .as_mut()
            .unwrap()
            .heads
            .possible_heads = Some(BTreeSet::from([(4, Some(64))]));
        assert!(
            check(&ambiguous)
                .unwrap_err()
                .to_string()
                .contains("num_kv_heads")
        );
        let replicated = observed(1, 64, 64);
        let replicated_group = [group(16_384)];
        assert!(
            CrossTpTransfer::for_observed(
                (2, &replicated_group),
                (4, &replicated_group),
                &replicated,
                &replicated,
            )
            .is_ok()
        );
        assert!(
            CrossTpTransfer::for_observed(
                (2, &wide_group),
                (8, &replicated_group),
                &observed(2, 64, 64),
                &replicated,
            )
            .is_ok()
        );
    }

    #[test]
    fn cross_tp_pull_allows_unequal_contiguous_singleton_head_blocks() {
        use crate::replay::CrossTpTransfer;

        let role = |heads| {
            let metadata = TransferMetadata {
                layer_heads: BTreeMap::from([(
                    "a".to_owned(),
                    HeadGeometry {
                        num_kv_heads: heads,
                        ..Default::default()
                    },
                )]),
                ..Default::default()
            };
            NixlIdentity {
                workers: vec![Worker {
                    host_buffer: Some(false),
                    kv_cache_layout: Layouts::named("LHBNC"),
                    group_layers: BTreeSet::from([vec![Some(BTreeSet::from(["a".to_owned()]))]]),
                    metadata: metadata.clone(),
                    ..Default::default()
                }],
                metadata,
                ..Default::default()
            }
        };
        let group = |tokens: u32| FpmCacheGroup {
            name: "full".to_owned(),
            kind: FpmCacheKind::Attention,
            num_layers: 1,
            block_size_tokens: tokens,
            page_size_bytes: u64::from(tokens) * 512,
            transfer_bytes_per_block: Some(u64::from(tokens) * 512),
            sliding_window: None,
            blocks_per_request: None,
            prefix_cacheable: None,
            prefill_checkpoint_blocks: None,
            prefill_checkpoint_alignment: None,
        };
        let prefill = role(Some(1));
        let check = |decode: &NixlIdentity| {
            CrossTpTransfer::for_observed((1, &[group(16)]), (2, &[group(32)]), &prefill, decode)
        };
        assert!(check(&role(Some(1))).is_ok());
        for heads in [None, Some(2)] {
            assert!(
                check(&role(heads))
                    .unwrap_err()
                    .to_string()
                    .contains("contiguous")
            );
        }
        let mut missing_layer = role(Some(1));
        missing_layer.workers[0].group_layers.clear();
        assert!(
            check(&missing_layer)
                .unwrap_err()
                .to_string()
                .contains("contiguous")
        );
        let mut missing_worker_heads = role(Some(1));
        missing_worker_heads.workers[0].metadata.layer_heads.clear();
        assert!(
            check(&missing_worker_heads)
                .unwrap_err()
                .to_string()
                .contains("contiguous")
        );
    }

    #[test]
    fn cross_tp_uniform_head_choices_apply_to_all_layers() {
        let configured = |tp| NixlIdentity {
            tp_size: Some(tp),
            architecture: Some("Qwen3ForCausalLM".into()),
            metadata: serde_json::from_value(json!({"uniform_attention": {
                "architecture": "Qwen3ForCausalLM", "ordered_architecture": true,
                "possible_heads": [[8, 64], [4, 128]]
            }}))
            .unwrap(),
            ..Default::default()
        };
        let observed = |heads, other_heads, other_width| NixlIdentity {
            metadata: serde_json::from_value(json!({"layer_heads": {
                "a": {"num_kv_heads": heads, "head_size": 64},
                "b": {"num_kv_heads": other_heads, "head_size": other_width}
            }}))
            .unwrap(),
            ..Default::default()
        };
        assert!(
            configured(2)
                .check_cross_tp_heads(&observed(2, 2, 64), 2)
                .is_ok()
        );
        assert!(
            configured(2)
                .check_cross_tp_heads(&observed(2, 1, 128), 2)
                .is_err()
        );
        assert!(
            observed(4, 4, 64)
                .check_cross_tp_heads(&configured(4), 2)
                .is_ok()
        );
        assert!(
            observed(4, 2, 128)
                .check_cross_tp_heads(&configured(4), 2)
                .is_err()
        );
        let mut complementary_observations = observed(2, 2, 128);
        let layers = &mut complementary_observations.metadata.layer_heads;
        layers.get_mut("a").unwrap().head_size = None;
        layers.get_mut("b").unwrap().num_kv_heads = None;
        assert!(
            configured(2)
                .check_cross_tp_heads(&complementary_observations, 2)
                .unwrap_err()
                .to_string()
                .contains("num_kv_heads and head_size")
        );
        let registered = |tp, layer: &str, heads| {
            NixlIdentity {
            tp_size: Some(tp),
            architecture: Some("NemotronHForCausalLM".into()),
            metadata: serde_json::from_value(json!({
                "uniform_attention": {"architecture": "NemotronHForCausalLM", "ordered_architecture": true},
                "layer_heads": {layer: {"num_kv_heads": heads}}
            }))
            .unwrap(),
            ..Default::default()
        }
        };
        let wide = registered(2, "model.layers.3.mixer.attn", 4);
        assert!(
            registered(1, "model.layers.0.mixer.attn", 8)
                .check_cross_tp_heads(&wide, 2)
                .is_ok()
        );
        assert!(
            registered(1, "model.layers.0.mixer.attn", 4)
                .check_cross_tp_heads(&wide, 2)
                .is_err()
        );
    }

    #[test]
    fn selected_groups_preserve_observed_geometry_and_allow_unmeasured_transfer_bytes() {
        let group =
            json!({"kind":"attention","num_layers":1,"block_size_tokens":64,"page_size_bytes":256});
        let mut id = NixlIdentity::default();
        id.normalized_groups(&json!([group])).unwrap();
        let mut selected = group.clone();
        selected["transfer_bytes_per_block"] = json!(128);
        id.selected_groups(&json!([selected])).unwrap();
        let cache = json!({"groups":[{"kind":"attention","block_size_tokens":64,"layer_names":["a"],
            "spec_page_size_bytes":128}],"allocated_cache_bytes":1024,"num_blocks":4});
        let mut raw = NixlIdentity::default();
        raw.worker_groups(&cache, None).unwrap();
        raw.selected_groups(&json!([selected])).unwrap();
        for (field, value) in [
            ("block_size_tokens", 128),
            ("num_layers", 2),
            ("page_size_bytes", 512),
            ("sliding_window", 32),
        ] {
            let mut changed = selected.clone();
            changed[field] = json!(value);
            assert!(raw.selected_groups(&json!([changed])).is_err());
            assert!(
                id.selected_groups(&json!([changed]))
                    .unwrap_err()
                    .to_string()
                    .contains(field)
            );
        }
    }

    #[test]
    fn explicit_push_requires_a_common_layout_across_peers() {
        let worker = |connector, layout, permute, role| {
            observe(
                json!({"artifacts":[{"evidence":{
                    "kind":"worker","phase":role,"tp_rank":0,"dp_rank":0,"raw_cache_config":{"kv_cache_layout":layout},
                    "resolved_config":{"model_config":{"use_mla":false},"kv_transfer_config":{
                        "kv_connector":connector,"enable_permute_local_kv":permute,"kv_buffer_device":"cuda"}}
                }}]}),
                role,
            )
        };
        for (connector, can_permute) in [
            ("NixlConnector", true),
            ("NixlPullConnector", true),
            ("NixlPushConnector", false),
        ] {
            let p = worker(connector, "LBHNC", false, "prefill");
            assert!(
                p.mismatch(&worker(connector, "LBHNC", false, "decode"))
                    .is_none()
            );
            assert_eq!(
                p.mismatch(&worker(connector, "LBNHC", true, "decode"))
                    .is_none(),
                can_permute
            );
        }
    }

    #[test]
    fn mla_push_compares_physical_orders_after_removing_the_singleton_head() {
        let worker = |name, compact, flag: Option<bool>, heads: Option<u64>| {
            let row = json!({"kind":"worker","phase":"decode","tp_rank":0,"dp_rank":0,
                "raw_cache_config":{"kv_cache_layout":name},
                "cache":{"groups":[{"kind":"attention","layer_names":["a"],"spec_type":"vllm.v1.kv_cache_interface.MLAAttentionSpec","num_kv_heads":heads}]},
                "resolved_config":{"model_config":{"use_mla":flag},"kv_transfer_config":{"kv_connector":"NixlPushConnector"}}});
            let evidence = if compact {
                json!({"worker_observations":NixlIdentity::compact_workers(&[row], None).unwrap()})
            } else {
                json!({"artifacts":[{"evidence":row}]})
            };
            observe(evidence, "decode")
        };
        for compact in [false, true] {
            let a = worker("LBHNC", compact, Some(true), None);
            for (flag, heads) in [(Some(true), None), (None, Some(1))] {
                let b = worker("LBNHC", !compact, flag, heads);
                assert!(a.mismatch(&b).is_none() && b.mismatch(&a).is_none());
                assert_eq!(
                    a.mismatch(&worker("BLHNC", !compact, flag, heads))
                        .unwrap()
                        .0,
                    "kv_cache_layout"
                );
            }
            for heads in [None, Some(2)] {
                assert_eq!(
                    a.mismatch(&worker("LBNHC", !compact, None, heads))
                        .unwrap()
                        .0,
                    "kv_cache_layout"
                );
            }
        }
    }

    #[test]
    fn normalized_uniform_mla_specs_identify_the_singleton_head_for_push() {
        let regions = |layout, raw_heads| {
            let uniform = "vllm.v1.kv_cache_interface.UniformTypeKVCacheSpecs";
            let mla = "vllm.v1.kv_cache_interface.MLAAttentionSpec";
            let names = ["latent", "indexer"];
            let raw = json!({"spec_type":uniform,"layer_names":names,"num_kv_heads":raw_heads});
            let group = json!({"kind":"attention","spec_type":uniform,"layer_names":names,
                "layer_specs":{"latent":{"spec_type":mla,"num_kv_heads":1},"indexer":{"spec_type":mla,"num_kv_heads":1}}});
            let row = json!({"kind":"worker","phase":"decode","tp_rank":0,"dp_rank":0,
                "raw_cache_config":{"kv_cache_layout":layout,"groups":[raw]}, "cache":{"groups":[group]},
                "resolved_config":{"model_config":{"use_mla":true},"kv_transfer_config":{"kv_connector":"NixlPushConnector"}}});
            observe(json!({"artifacts":[{"evidence":row}]}), "decode")
        };
        let outer = regions("BLHNC", None);
        assert!(outer.mismatch(&regions("BLNHC", None)).is_none());
        assert_eq!(
            outer.mismatch(&regions("BLNHC", Some(2))).unwrap().0,
            "kv_cache_layout"
        );
    }

    #[test]
    fn omitted_transfer_device_can_merge_with_a_cpu_worker() {
        let mut record = json!({"kind":"worker","phase":"decode","dp_rank":0,"tp_rank":0,
            "resolved_config":{"cache_config":{"kv_cache_layout":"NHD"},"kv_transfer_config":{"enable_permute_local_kv":true}}});
        let mut unobserved = Worker::observed(&record, None).unwrap();
        assert_eq!(unobserved.host_buffer, None);
        assert_eq!(
            serde_json::to_value(&unobserved).unwrap()["host_buffer"],
            Value::Null
        );
        record["resolved_config"]["kv_transfer_config"]["kv_buffer_device"] = json!("cpu");
        let cpu = Worker::observed(&record, None).unwrap();
        unobserved.combine(&cpu).unwrap();
        assert_eq!(unobserved.host_buffer, Some(true));
        record["resolved_config"]["kv_transfer_config"]["kv_buffer_device"] = json!("cuda");
        let mut gpu = Worker::observed(&record, None).unwrap();
        assert!(gpu.combine(&cpu).is_err());
    }

    #[test]
    fn grouped_workers_preserve_their_initialized_layout_and_buffer_restrictions() {
        let wrap = |name| {
            json!({"kind":"state","spec_type":"vllm.v1.kv_cache_interface.UniformTypeKVCacheSpecs",
            "layer_specs":{"model.layer":{"spec_type":name}}})
        };
        let mut row = json!({"kind":"worker","phase":"decode","dp_rank":0,"tp_rank":0,
            "cache":{"groups":[wrap("vllm.v1.kv_cache_interface.CircularBufferSpec")]},
            "resolved_config":{"kv_transfer_config":{"kv_buffer_device":"cpu"},"cache_config":{"kv_cache_layout":"NHD"}}});
        assert_eq!(
            Worker::observed(&row, None).unwrap().gpu_cache_layout,
            Layouts::named("LBNHC")
        );
        let selected = |row: &Value| {
            let mut id = NixlIdentity::observed(
                None,
                &json!({"artifacts":[{"evidence":row}]}).to_string(),
                Some(1),
                Some(1),
                None,
            )?;
            id.select("decode", None, None, Some("0.33.0"), None, false)
        };
        assert!(selected(&row).is_err());
        row["resolved_config"]["kv_transfer_config"]["kv_buffer_device"] = json!("cuda");
        assert!(selected(&row).is_ok());
        row["cache"]["groups"] = json!([wrap("vllm.v1.kv_cache_interface.MambaSpec")]);
        assert!(selected(&row).is_ok());
        row["resolved_config"]["scheduler_config"] =
            json!({"disable_hybrid_kv_cache_manager":true});
        assert!(selected(&row).is_err());
        row["resolved_config"]["cache_config"]["kv_cache_layout"] = json!("HND");
        assert_eq!(
            Worker::observed(&row, None).unwrap().gpu_cache_layout,
            Layouts::named("LBHNC")
        );
        row["resolved_config"]["cache_config"]["kv_cache_layout"] = json!("LBLNC");
        assert!(Worker::observed(&row, None).is_err());
    }

    #[test]
    fn recorded_dp_coordinates_check_the_physical_layout_across_tp_ranks() {
        let archive = |phase: &str, ranks: &[&[Option<&str>]]| {
            let mut workers = Vec::new();
            let mut capacities = Vec::new();
            for (tp, engines) in ranks.iter().enumerate() {
                for (dp, name) in engines.iter().enumerate() {
                    workers.push(json!({"kind":"worker","phase":phase,"tp_rank":tp,"dp_rank":dp,
                        "raw_cache_config":{"kv_cache_layout":name},"resolved_config":{"model_config":{"use_mla":false}}}));
                    capacities.push(json!({"phase":phase,"tp_rank":tp,"dp_rank":dp}));
                }
            }
            workers.reverse();
            let portable = json!({"artifacts":workers.into_iter().map(|e|json!({"evidence":e})).collect::<Vec<_>>(),
                "rank_capacities":capacities});
            let mut id = NixlIdentity::observed(
                None,
                &portable.to_string(),
                Some(capacities.len() as u64),
                Some(ranks.len() as u64),
                None,
            )?;
            id.select(phase, None, None, Some("0.33.0"), None, false)?;
            Ok::<_, AicError>(id)
        };
        let a = Some("BLHNC");
        let b = Some("BLNHC");
        let p = archive("prefill", &[&[a, a], &[None, None]]).unwrap();
        assert!(
            p.mismatch(&archive("decode", &[&[None, None], &[b, b]]).unwrap())
                .is_some()
        );
        assert!(
            p.mismatch(&archive("decode", &[&[None, None], &[a, a]]).unwrap())
                .is_none()
        );
        assert!(archive("prefill", &[&[a, b, a], &[a, b, a]]).is_ok());
        assert!(archive("prefill", &[&[a, b, a], &[b, a, b]]).is_err());
        let mut large = [a, b].repeat(64);
        assert!(archive("prefill", &[&large]).is_ok());
        let row = &large[..24];
        let reordered = row.to_vec();
        assert!(archive("prefill", &[row, &reordered]).is_ok());
        large[0] = b;
        assert!(archive("prefill", &[&large[..24], &reordered]).is_err());
    }

    #[test]
    fn historical_worker_projection_omits_group_membership() {
        let envelope = json!({"artifacts":[{"evidence":{
            "kind":"worker",
            "cache":{"attention_backends":["FLASH_ATTN", "FLASHINFER"],
                "groups":[{"kind":"attention","block_size_tokens":64,
                "layer_names":["a"],"spec_page_size_bytes":128}]}
        }}]});
        let projection = |previous| {
            NixlIdentity::compact_observation(&envelope, None, None, None, previous).unwrap()
        };
        let current = projection(false);
        let previous = projection(true);
        assert_eq!(current[0]["group_layers"], json!([[["a"]]]));
        assert!(previous[0].get("group_layers").is_none());
        for workers in [current, previous] {
            assert_eq!(
                workers[0]["unphased_backend_sets"],
                json!([["flash_attn", "flashinfer"]])
            );
        }
    }

    #[test]
    fn cross_tp_requires_a_common_layout_per_engine() {
        let worker = |dp_rank, tp_rank, names: &[&str]| {
            let layouts =
                Layouts::from_names(names.iter().map(|name| (*name).to_owned()).collect());
            Worker {
                dp_rank: Some(dp_rank),
                tp_rank: Some(tp_rank),
                gpu_cache_layout: layouts.clone(),
                kv_cache_layout: layouts,
                host_buffer: Some(false),
                use_mla: Some(false),
                ..Default::default()
            }
        };
        let identity = |tp, workers: Vec<_>| NixlIdentity {
            tp_size: Some(tp),
            engines: layout::Deployment::from_workers(&workers, None, Some(tp)).unwrap(),
            workers,
            ..Default::default()
        };
        let a = "BLHNC";
        let b = "BLNHC";
        let narrow = identity(2, vec![worker(0, 0, &[a])]);
        let wide = identity(4, vec![worker(0, 2, &[a])]);
        assert!(narrow.mismatch(&wide).is_none());
        let wide = identity(4, vec![worker(0, 2, &[b])]);
        assert_eq!(narrow.mismatch(&wide).unwrap().0, "kv_cache_layout");
        assert_eq!(wide.mismatch(&narrow).unwrap().0, "kv_cache_layout");

        let narrow = identity(1, vec![worker(0, 0, &[a, b])]);
        let wide = identity(2, vec![worker(0, 0, &[a]), worker(1, 1, &[b])]);
        assert_eq!(narrow.mismatch(&wide).unwrap().0, "kv_cache_layout");
        assert_eq!(wide.mismatch(&narrow).unwrap().0, "kv_cache_layout");

        let partial = |first, second| {
            let mut workers = vec![worker(0, 0, &[first]), worker(1, 1, &[second])];
            for worker in &mut workers {
                worker.dp_rank = None;
            }
            let mut role = identity(2, workers);
            role.phase_width = Some(4);
            role
        };
        assert!(narrow.mismatch(&partial(a, a)).is_none());
        assert_eq!(
            narrow.mismatch(&partial(a, b)).unwrap().0,
            "kv_cache_layout"
        );
        let unranked = |second| {
            let mut wide = partial(a, second);
            wide.workers[1].tp_rank = None;
            wide
        };
        assert!(narrow.mismatch(&unranked(a)).is_none());
        assert_eq!(narrow.mismatch(&unranked(b)).unwrap().0, "kv_cache_layout");
        let mut no_tp_coordinates = unranked(b);
        no_tp_coordinates.phase_width = Some(2);
        no_tp_coordinates.workers[0].tp_rank = None;
        assert_eq!(
            narrow.mismatch(&no_tp_coordinates).unwrap().0,
            "kv_cache_layout"
        );
        let narrow = identity(1, vec![worker(0, 0, &["LBHNC"])]);
        let mut repacked = partial("LBHNC", "LBNHC");
        repacked.workers[1].permit_permute = Some(true);
        assert!(narrow.mismatch(&repacked).is_none());
    }

    #[test]
    fn cross_tp_keeps_engine_layouts_without_tp_coordinates() {
        let worker = |dp_rank, tp_rank, name, mla| Worker {
            dp_rank: Some(dp_rank),
            tp_rank,
            gpu_cache_layout: Layouts::named(name),
            host_buffer: Some(false),
            use_mla: Some(mla),
            ..Default::default()
        };
        let identity = |tp, workers: Vec<_>| NixlIdentity {
            tp_size: Some(tp),
            phase_width: Some(4),
            engines: layout::Deployment::from_workers(&workers, Some(4), Some(tp)).unwrap(),
            workers,
            ..Default::default()
        };
        let prefill = |second| {
            identity(
                2,
                vec![
                    worker(0, None, "BLHNC", false),
                    worker(1, None, second, false),
                ],
            )
        };
        for rank in [Some(0), None] {
            let ordinary = identity(4, vec![worker(0, rank, "", false)]);
            let mla = identity(4, vec![worker(0, rank, "", true)]);
            assert!(prefill("BLHNC").mismatch(&ordinary).is_none());
            assert!(prefill("BLNHC").mismatch(&mla).is_none());
            assert_eq!(
                prefill("BLNHC").mismatch(&ordinary).unwrap().0,
                "kv_cache_layout"
            );
        }
    }

    #[test]
    fn cross_tp_keeps_layouts_from_workers_without_coordinates() {
        let worker = |phase: &str, layout: Option<&str>, use_mla| Worker {
            phase: Some(phase.into()),
            gpu_cache_layout: layout.and_then(Layouts::named),
            host_buffer: Some(false),
            use_mla: Some(use_mla),
            ..Default::default()
        };
        let prefill = |second| NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(4),
            workers: vec![
                worker("prefill", Some("BLHNC"), false),
                worker("prefill", Some(second), false),
            ],
            ..Default::default()
        };
        let decode = |use_mla| NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(4),
            workers: vec![worker("decode", None, use_mla)],
            ..Default::default()
        };
        assert!(prefill("BLHNC").mismatch(&decode(false)).is_none());
        assert!(prefill("BLNHC").mismatch(&decode(true)).is_none());
        assert_eq!(
            prefill("BLNHC").mismatch(&decode(false)).unwrap().0,
            "kv_cache_layout"
        );
    }

    #[test]
    fn cross_tp_places_complete_anonymous_rosters_on_compatible_routes() {
        let roster = |tp, workers: Vec<Worker>| NixlIdentity {
            phase_width: Some(workers.len() as u64),
            tp_size: Some(tp),
            rosters: vec![workers.clone()],
            workers,
            ..Default::default()
        };
        let identity = |host_buffers: &[bool]| {
            let workers = host_buffers
                .iter()
                .map(|&host| Worker {
                    gpu_cache_layout: Layouts::named("LBNHC"),
                    kv_cache_layout: Layouts::named(if host { "LBHNC" } else { "LBNHC" }),
                    host_buffer: Some(host),
                    permit_permute: Some(host),
                    use_mla: Some(false),
                    ..Default::default()
                })
                .collect();
            roster(host_buffers.len() as u64, workers)
        };
        let narrow = identity(&[true, false]);
        let balanced = identity(&[false, true, false, true]);
        let unbalanced = identity(&[true, true, true, false]);
        let mut narrow_dp2 = balanced.workers.clone();
        narrow_dp2[1].tp_rank = Some(1);
        let narrow_dp2 = roster(2, narrow_dp2);
        let mut wide_dp1 = identity(&[false, false, true, true]).workers;
        wide_dp1[2].tp_rank = Some(2);
        wide_dp1[3].tp_rank = Some(3);
        let wide_dp1 = roster(4, wide_dp1);
        for mode in [TransferMode::Pull, TransferMode::Push] {
            let fits = |p: &NixlIdentity, d: &NixlIdentity| {
                p.worker_mismatch(d, Some(mode), layout::ALL).is_none()
            };
            assert!(fits(&narrow, &balanced));
            assert!(fits(&balanced, &narrow));
            assert!(!fits(&narrow, &unbalanced));
            assert!(!fits(&unbalanced, &narrow));
            assert!(fits(&narrow_dp2, &wide_dp1));
        }
        let fixed = NixlIdentity {
            tp_size: Some(2),
            workers: narrow
                .workers
                .iter()
                .cloned()
                .enumerate()
                .map(|(rank, worker)| Worker {
                    tp_rank: Some(rank as u64),
                    ..worker
                })
                .collect(),
            ..Default::default()
        };
        assert!(
            fixed
                .worker_mismatch(&balanced, Some(TransferMode::Push), layout::ALL)
                .is_none()
        );
        assert_eq!(
            fixed
                .worker_mismatch(&unbalanced, Some(TransferMode::Push), layout::ALL)
                .unwrap()
                .0,
            "kv_cache_layout"
        );

        let backend_roster = |names: &[&str]| {
            roster(
                names.len() as u64,
                names
                    .iter()
                    .map(|name| Worker {
                        backends: vec![(*name).to_owned()],
                        ..Default::default()
                    })
                    .collect(),
            )
        };
        let narrow = backend_roster(&["a", "b"]);
        let wide = backend_roster(&["a", "a", "a", "b"]);
        assert_eq!(narrow.mismatch(&wide).unwrap().0, "attention_backend");
    }

    #[test]
    fn cross_tp_routes_match_narrow_ranks_and_allow_partial_observations() {
        let worker = |tp_rank, name| Worker {
            tp_rank,
            gpu_cache_layout: Layouts::named(name),
            kv_cache_layout: Layouts::named(name),
            host_buffer: Some(false),
            use_mla: Some(false),
            ..Default::default()
        };
        let prefill = NixlIdentity {
            tp_size: Some(2),
            workers: vec![worker(Some(0), "BLHNC"), worker(Some(1), "BLNHC")],
            ..Default::default()
        };
        let mut decode = NixlIdentity {
            tp_size: Some(4),
            workers: vec![worker(Some(1), "BLHNC"), worker(Some(2), "BLNHC")],
            ..Default::default()
        };
        assert!(prefill.mismatch(&decode).is_none());
        decode.workers[1] = worker(Some(2), "BLHNC");
        assert_eq!(prefill.mismatch(&decode).unwrap().0, "kv_cache_layout");

        let anonymous = NixlIdentity {
            workers: vec![worker(None, "BLNHC")],
            ..prefill
        };
        assert_eq!(anonymous.mismatch(&decode).unwrap().0, "kv_cache_layout");
        decode.workers.pop();
        assert!(anonymous.mismatch(&decode).is_none());

        let tp1 = NixlIdentity {
            tp_size: Some(1),
            workers: vec![worker(None, "BLNHC")],
            ..Default::default()
        };
        let tp2 = NixlIdentity {
            tp_size: Some(2),
            workers: vec![worker(None, "BLHNC")],
            ..Default::default()
        };
        assert_eq!(tp1.mismatch(&tp2).unwrap().0, "kv_cache_layout");
        assert_eq!(tp2.mismatch(&tp1).unwrap().0, "kv_cache_layout");
    }

    #[test]
    fn cross_tp_keeps_membership_of_groups_that_record_their_layers() {
        let observed = |groups| {
            let worker = Worker::observed(&json!({"cache": {"groups": groups}}), None).unwrap();
            NixlIdentity {
                workers: vec![worker],
                ..Default::default()
            }
        };
        let partial = observed(json!([{"layer_names":["a"]}, {}]));
        let matching = observed(json!([{"layer_names":["a"]}, {"layer_names":["c"]}]));
        let conflicting = observed(json!([{"layer_names":["b"]}, {"layer_names":["c"]}]));
        let worker = serde_json::to_value(&partial.workers[0]).unwrap();
        assert_eq!(worker["group_layers"], json!([[["a"], null]]));
        let restored = NixlIdentity {
            workers: vec![serde_json::from_value(worker).unwrap()],
            ..Default::default()
        };
        assert!(restored.check_group_layer_membership(&matching).is_ok());
        assert!(restored.check_group_layer_membership(&conflicting).is_err());
        assert!(conflicting.check_group_layer_membership(&restored).is_err());
        let complementary = observed(json!([{}, {"layer_names":["c"]}]));
        let moved = observed(json!([{}, {"layer_names":["a"]}]));
        assert!(
            restored
                .check_group_layer_membership(&complementary)
                .is_ok()
        );
        let error = restored.check_group_layer_membership(&moved).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("layer \"a\" is recorded in groups 0 and 1")
        );
    }

    #[test]
    fn worker_observation_rejects_malformed_group_layer_names() {
        for layer_names in [json!("b"), json!(null), json!(["b", 7])] {
            let invalid = json!({"cache": {"groups": [{}, {"layer_names": layer_names}]}});
            assert!(matches!(
                Worker::observed(&invalid, None),
                Err(AicError::InvalidEngineConfig(message))
                    if message == "cache group 1 layer_names must be an array of strings"
            ));
        }
    }

    #[test]
    fn cross_tp_places_anonymous_workers_against_observed_ranks() {
        let worker = |name: &str| Worker {
            backends: vec![name.to_owned()],
            ..Default::default()
        };
        let mut fixed = NixlIdentity {
            workers: ["a", "b"]
                .into_iter()
                .enumerate()
                .map(|(rank, name)| Worker {
                    tp_rank: Some(rank as u64),
                    dp_rank: Some(0),
                    ..worker(name)
                })
                .collect(),
            phase_width: Some(2),
            tp_size: Some(2),
            ..Default::default()
        };
        fixed.engines = layout::Deployment::from_workers(&fixed.workers, Some(2), Some(2)).unwrap();
        let anonymous = |names: &[&str]| {
            let workers: Vec<_> = names.iter().map(|name| worker(name)).collect();
            NixlIdentity {
                phase_width: Some(workers.len() as u64),
                tp_size: Some(4),
                rosters: vec![workers.clone()],
                workers,
                ..Default::default()
            }
        };
        let balanced = anonymous(&["a", "a", "b", "b"]);
        let unbalanced = anonymous(&["a", "a", "a", "b"]);
        let compare = |p: &NixlIdentity, d: &NixlIdentity| {
            p.worker_mismatch(d, Some(TransferMode::Pull), layout::ALL)
        };
        assert!(compare(&fixed, &balanced).is_none());
        assert_eq!(compare(&fixed, &unbalanced).unwrap().0, "attention_backend");
        assert_eq!(compare(&unbalanced, &fixed).unwrap().0, "attention_backend");
        let mut skewed = vec!["a"; 64];
        skewed[63] = "b";
        assert_eq!(
            compare(&fixed, &anonymous(&skewed)).unwrap().0,
            "attention_backend"
        );
        fixed.phase_width = None;
        for worker in &mut fixed.workers {
            worker.dp_rank = None;
        }
        fixed.engines = layout::Deployment::default();
        assert_eq!(compare(&fixed, &unbalanced).unwrap().0, "attention_backend");
        fixed.workers.pop();
        assert!(compare(&fixed, &anonymous(&["a", "a", "c", "c"])).is_none());
        assert!(
            fixed
                .worker_mismatch(&unbalanced, None, layout::ALL)
                .is_none()
        );
    }

    #[test]
    fn cross_tp_routes_require_one_checked_backend() {
        let worker = |names: &[&str]| Worker {
            backends: names.iter().map(|name| name.to_ascii_lowercase()).collect(),
            first_backend_names: Some(names.iter().map(|name| (*name).to_owned()).collect()),
            ..Default::default()
        };
        let roster = |workers: Vec<Worker>| NixlIdentity {
            phase_width: Some(workers.len() as u64),
            tp_size: Some(workers.len() as u64),
            rosters: vec![workers.clone()],
            workers,
            ..Default::default()
        };
        let narrow = roster(vec![worker(&["A", "B"])]);
        let mixed = roster(vec![worker(&["A"]), worker(&["B"])]);
        let common = roster(vec![worker(&["A"]), worker(&["A"])]);
        let compare = |p: &NixlIdentity, d: &NixlIdentity| {
            p.worker_mismatch(d, Some(TransferMode::Pull), layout::ALL)
        };
        assert!(compare(&narrow, &common).is_none());
        assert_eq!(compare(&narrow, &mixed).unwrap().0, "attention_backend");
        assert_eq!(compare(&mixed, &narrow).unwrap().0, "attention_backend");
        let with_layout = |role: &NixlIdentity| {
            let mut workers = role.workers.clone();
            for worker in &mut workers {
                worker.gpu_cache_layout = Layouts::named("LBHNC");
            }
            roster(workers)
        };
        assert_eq!(
            compare(&with_layout(&narrow), &with_layout(&mixed))
                .unwrap()
                .0,
            "attention_backend"
        );
        let mut many_dp = roster([vec![worker(&["A"]); 16], vec![worker(&["B"]); 16]].concat());
        many_dp.tp_size = Some(2);
        assert_eq!(compare(&narrow, &many_dp).unwrap().0, "attention_backend");
        let mut unchecked = roster(mixed.workers.clone());
        unchecked.metadata.enforce_handshake_compat = Some(false);
        assert!(compare(&narrow, &unchecked).is_none());
        let fixed = |mut identity: NixlIdentity| {
            for (rank, worker) in identity.workers.iter_mut().enumerate() {
                worker.tp_rank = Some(rank as u64);
            }
            identity.rosters.clear();
            identity
        };
        let unranked = |identity| {
            let mut identity = fixed(identity);
            identity.workers[1].tp_rank = None;
            identity
        };
        let partial_narrow = fixed(roster(narrow.workers.clone()));
        assert!(compare(&partial_narrow, &unranked(common)).is_none());
        assert_eq!(
            compare(&partial_narrow, &unranked(roster(mixed.workers.clone())))
                .unwrap()
                .0,
            "attention_backend"
        );
        assert_eq!(
            compare(&fixed(narrow), &fixed(mixed)).unwrap().0,
            "attention_backend"
        );
    }

    #[test]
    fn cross_tp_partial_first_backend_handshake_needs_a_route_for_each_unranked_worker() {
        let worker = |tp_rank, names: &[&str]| Worker {
            tp_rank,
            backends: names.iter().map(|name| name.to_ascii_lowercase()).collect(),
            first_backend_names: Some(names.iter().map(|name| (*name).to_owned()).collect()),
            gpu_cache_layout: Layouts::named("LBHNC"),
            host_buffer: Some(false),
            use_mla: Some(false),
            ..Default::default()
        };
        let prefill = |mode| NixlIdentity {
            tp_size: Some(2),
            metadata: TransferMetadata {
                transfer_mode: Some(mode),
                ..Default::default()
            },
            workers: vec![worker(Some(0), &["A", "B"]), worker(Some(1), &["A", "B"])],
            ..Default::default()
        };
        let decode = |second, unranked: &[&str]| NixlIdentity {
            tp_size: Some(4),
            workers: vec![
                worker(Some(0), &["A", "C"]),
                worker(second, &["A", "C"]),
                worker(None, unranked),
            ],
            ..Default::default()
        };
        for mode in [TransferMode::Pull, TransferMode::Push] {
            let mut prefill = prefill(mode);
            assert!(
                prefill
                    .mismatch(&decode(Some(2), &["A", "B", "C"]))
                    .is_none()
            );
            assert!(prefill.mismatch(&decode(None, &["B", "C"])).is_none());
            assert_eq!(
                prefill
                    .mismatch(&decode(Some(2), &["B", "C"]))
                    .map(|conflict| conflict.0),
                Some("attention_backend"),
                "{mode:?}"
            );
            prefill.workers.pop();
            assert!(prefill.mismatch(&decode(None, &["B", "C"])).is_none());
        }
        let packed = |mut role: NixlIdentity| {
            for worker in &mut role.workers {
                worker.gpu_cache_layout = Layouts::named("BLHNC");
                worker.backends = ["a", "b", "c"].map(str::to_owned).to_vec();
                worker.recorded_backend_sets =
                    BTreeSet::from([["A", "B", "C"].map(str::to_owned).to_vec()]);
            }
            role
        };
        assert!(
            packed(prefill(TransferMode::Push))
                .mismatch(&packed(decode(Some(2), &["B", "C"])))
                .is_none()
        );
    }

    #[test]
    fn cross_tp_partial_pull_needs_one_joint_backend_assignment() {
        let worker = |tp_rank, names: &[&str]| Worker {
            tp_rank,
            backends: names.iter().map(|name| name.to_ascii_lowercase()).collect(),
            first_backend_names: Some(names.iter().map(|name| (*name).to_owned()).collect()),
            ..Default::default()
        };
        let prefill = |sets: &[&[&str]]| NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(4),
            workers: sets.iter().map(|names| worker(None, names)).collect(),
            ..Default::default()
        };
        for ranks in [&[0, 2][..], &[0][..], &[][..]] {
            let decode = NixlIdentity {
                tp_size: Some(4),
                phase_width: Some(4),
                workers: ranks
                    .iter()
                    .map(|&rank| worker(Some(rank), &["A", "B", "C"]))
                    .collect(),
                ..Default::default()
            };
            let compare = |p: &NixlIdentity| {
                p.worker_mismatch(&decode, Some(TransferMode::Pull), layout::ALL)
            };
            assert!(compare(&prefill(&[&["A"], &["B"], &["B", "C"]])).is_none());
            assert_eq!(
                compare(&prefill(&[&["A"], &["B"], &["C"]])).unwrap().0,
                "attention_backend"
            );
        }
        let pinned = NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(4),
            workers: vec![worker(Some(0), &["A"]), worker(Some(2), &["B", "C"])],
            ..Default::default()
        };
        assert_eq!(
            prefill(&[&["B"], &["C"]])
                .worker_mismatch(&pinned, Some(TransferMode::Pull), layout::ALL)
                .unwrap()
                .0,
            "attention_backend"
        );
    }

    #[test]
    fn cross_tp_partial_pull_couples_backends_and_registration_layouts() {
        let worker = |tp_rank, backend: &str, host, permute| Worker {
            tp_rank,
            backends: vec![backend.to_owned()],
            gpu_cache_layout: Layouts::named("LBNHC"),
            kv_cache_layout: Layouts::named(if host { "LBHNC" } else { "LBNHC" }),
            host_buffer: Some(host),
            permit_permute: Some(permute),
            use_mla: Some(false),
            ..Default::default()
        };
        let prefill = |rank| NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(2),
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Pull),
                ..Default::default()
            },
            workers: vec![worker(rank, "a", true, true)],
            ..Default::default()
        };
        let decode = |second_permutes| NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(4),
            workers: vec![
                worker(Some(0), "b", false, true),
                worker(Some(2), "a", false, second_permutes),
            ],
            ..Default::default()
        };
        assert_eq!(
            prefill(Some(0)).mismatch(&decode(false)).unwrap().0,
            "attention_backend"
        );
        assert_eq!(
            prefill(Some(1)).mismatch(&decode(false)).unwrap().0,
            "kv_cache_layout"
        );
        assert!(prefill(None).mismatch(&decode(true)).is_none());
        assert_eq!(
            prefill(None).mismatch(&decode(false)).unwrap().0,
            "attention_backend and kv_cache_layout"
        );
        let mut repeated = prefill(None);
        repeated.phase_width = Some(128);
        repeated.workers.extend((0..64).map(|dp_rank| Worker {
            dp_rank: Some(dp_rank),
            ..worker(None, "b", false, false)
        }));
        assert_eq!(
            repeated.mismatch(&decode(false)).unwrap().0,
            "attention_backend and kv_cache_layout"
        );
        let mut partial = decode(false);
        partial.workers.pop();
        assert!(prefill(None).mismatch(&partial).is_none());

        let mut prefill = prefill(None);
        prefill.workers.push(worker(Some(0), "b", false, true));
        let mut decode = decode(false);
        decode.workers[1].tp_rank = None;
        assert!(prefill.mismatch(&decode).is_some());
        decode.workers[1].permit_permute = Some(true);
        assert!(prefill.mismatch(&decode).is_none());
    }

    #[test]
    fn cross_tp_partial_push_couples_backends_and_registration_layouts() {
        let worker = |phase: &str, rank, backend: &str, host| Worker {
            phase: Some(phase.into()),
            tp_rank: rank,
            backends: vec![backend.into()],
            backend_name_source: Some(BackendNameSource::Declared),
            gpu_cache_layout: Layouts::named("LBNHC"),
            kv_cache_layout: Layouts::named(if host { "LBHNC" } else { "LBNHC" }),
            host_buffer: Some(host),
            permit_permute: Some(host),
            use_mla: Some(false),
            ..Default::default()
        };
        let prefill = |rank| NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(4),
            version: Some("0.33.0".into()),
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Push),
                ..Default::default()
            },
            workers: vec![worker("prefill", rank, "a", true)],
            ..Default::default()
        };
        let decode = |first_backend| NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(4),
            workers: vec![
                worker("decode", Some(0), first_backend, true),
                worker("decode", Some(2), "a", false),
            ],
            ..Default::default()
        };
        let conflicting = decode("b");
        for rank in [0, 1] {
            assert!(prefill(Some(rank)).mismatch(&conflicting).is_some());
        }
        assert!(prefill(None).mismatch(&decode("a")).is_none());
        assert_eq!(
            prefill(None).mismatch(&conflicting).map(|result| result.0),
            Some("attention_backend and kv_cache_layout")
        );
    }

    #[test]
    fn cross_tp_partial_registrations_must_fit_a_complete_peer_route() {
        let worker = |phase: &str, host, permute| Worker {
            phase: Some(phase.into()),
            gpu_cache_layout: Layouts::named("LBNHC"),
            kv_cache_layout: Layouts::named(if host { "LBHNC" } else { "LBNHC" }),
            host_buffer: Some(host),
            permit_permute: Some(permute),
            use_mla: Some(false),
            ..Default::default()
        };
        for mode in [TransferMode::Pull, TransferMode::Push] {
            let pull = mode == TransferMode::Pull;
            let prefill = NixlIdentity {
                tp_size: Some(2),
                phase_width: Some(4),
                version: Some("0.33.0".into()),
                metadata: TransferMetadata {
                    transfer_mode: Some(mode),
                    ..Default::default()
                },
                workers: vec![worker("prefill", pull, pull)],
                ..Default::default()
            };
            let decode = |tp, dp, compatible| {
                let width = tp * dp;
                let workers: Vec<_> = (0..width)
                    .map(|index| {
                        let fits = index < compatible;
                        let host = !pull && !fits;
                        worker("decode", host, if pull { fits } else { host })
                    })
                    .collect();
                NixlIdentity {
                    tp_size: Some(tp),
                    phase_width: Some(width),
                    rosters: vec![workers.clone()],
                    workers,
                    ..Default::default()
                }
            };
            assert!(prefill.mismatch(&decode(4, 1, 2)).is_none(), "{mode:?}");
            for (tp, dp, compatible) in [(4, 1, 1), (8, 4, 15)] {
                assert_eq!(
                    prefill
                        .mismatch(&decode(tp, dp, compatible))
                        .map(|result| result.0),
                    Some("kv_cache_layout"),
                    "{mode:?}, TP {tp}, DP {dp}"
                );
            }
        }
    }

    #[test]
    fn cross_tp_partial_pull_binds_unranked_receivers_to_a_compatible_route() {
        let worker = |tp_rank, backend: &str, host| Worker {
            tp_rank,
            dp_rank: Some(0),
            backends: vec![backend.to_owned()],
            gpu_cache_layout: Layouts::named(if tp_rank.is_none() { "LBHNC" } else { "LBNHC" }),
            kv_cache_layout: Layouts::named(if host || tp_rank.is_none() {
                "LBHNC"
            } else {
                "LBNHC"
            }),
            host_buffer: Some(host),
            permit_permute: Some(host),
            use_mla: Some(false),
            ..Default::default()
        };
        let prefill = NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(2),
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Pull),
                ..Default::default()
            },
            workers: vec![worker(Some(0), "a", true), worker(Some(1), "b", false)],
            ..Default::default()
        };
        let decode = |backend| NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(4),
            workers: vec![worker(None, backend, false)],
            ..Default::default()
        };
        assert!(prefill.mismatch(&decode("a")).is_none());
        assert_eq!(
            prefill.mismatch(&decode("b")).unwrap().0,
            "attention_backend and kv_cache_layout"
        );
    }

    #[test]
    fn cross_tp_partial_pull_places_packed_member_maps_on_the_backend_route() {
        let worker = |tp_rank, backend: &str, offset| Worker {
            tp_rank,
            backends: vec![backend.into()],
            gpu_cache_layout: Layouts::named("BLHNC"),
            packed_mla_members: Some(BTreeMap::from([("layer".into(), (offset, 64))])),
            use_mla: Some(true),
            ..Default::default()
        };
        let prefill = NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(2),
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Pull),
                ..Default::default()
            },
            workers: vec![worker(Some(0), "a", 0), worker(Some(1), "b", 64)],
            ..Default::default()
        };
        let decode = |rank, backend, offset| NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(4),
            workers: vec![worker(rank, backend, offset)],
            ..Default::default()
        };
        for rank in [0, 2] {
            assert!(prefill.mismatch(&decode(Some(rank), "a", 64)).is_some());
        }
        assert!(prefill.mismatch(&decode(None, "a", 0)).is_none());
        assert!(prefill.mismatch(&decode(None, "b", 64)).is_none());
        assert!(prefill.mismatch(&decode(None, "a", 64)).is_some());
    }

    #[test]
    fn cross_tp_packed_push_places_supplemental_wire_and_member_map_on_one_route() {
        let worker = |rank: Option<u64>, backend: &str, offset| Worker {
            tp_rank: rank,
            dp_rank: rank.map(|_| 0),
            backends: vec![backend.to_ascii_lowercase()],
            backend_name_source: Some(BackendNameSource::Declared),
            recorded_backend_sets: BTreeSet::from([vec![backend.into()]]),
            gpu_cache_layout: Layouts::named("BLHNC"),
            packed_mla_members: Some(BTreeMap::from([("layer".into(), (offset, 64))])),
            use_mla: Some(true),
            ..Default::default()
        };
        let complete = |tp| {
            let workers: Vec<_> = (0..tp)
                .map(|rank| {
                    if rank < tp / 2 {
                        worker(Some(rank), "A", 0)
                    } else {
                        worker(Some(rank), "B", 64)
                    }
                })
                .collect();
            NixlIdentity {
                tp_size: Some(tp),
                phase_width: Some(tp),
                version: Some("0.33.0".into()),
                rosters: vec![workers.clone()],
                workers,
                ..Default::default()
            }
        };
        let mut prefill = complete(2);
        prefill.metadata.transfer_mode = Some(TransferMode::Push);
        let mut decode = complete(4);
        decode.workers.push(worker(None, "A", 64));
        assert_eq!(
            prefill.mismatch(&decode).map(|m| m.0),
            Some("attention_backend")
        );
        decode.workers[4] = worker(None, "A", 0);
        assert!(prefill.mismatch(&decode).is_none());
        decode.workers[4] = worker(None, "B", 64);
        assert!(prefill.mismatch(&decode).is_none());
    }

    #[test]
    fn cross_tp_packed_push_checks_unranked_backend_evidence() {
        let worker = |rank, layout: Option<&str>, names: &[&str]| Worker {
            tp_rank: rank,
            backends: names.iter().map(|name| name.to_ascii_lowercase()).collect(),
            backend_name_source: Some(BackendNameSource::Declared),
            recorded_backend_sets: BTreeSet::from([names
                .iter()
                .map(|name| (*name).to_owned())
                .collect()]),
            first_backend_names: Some(BTreeSet::from(["A".into()])),
            gpu_cache_layout: layout.and_then(Layouts::named),
            ..Default::default()
        };
        let prefill = |complete: bool| {
            let workers = vec![worker(Some(0), None, &["A"]), worker(Some(1), None, &["A"])];
            NixlIdentity {
                version: Some("0.33.0".into()),
                tp_size: Some(2),
                phase_width: Some(2),
                metadata: TransferMetadata {
                    transfer_mode: Some(TransferMode::Push),
                    ..Default::default()
                },
                rosters: complete.then(|| workers.clone()).into_iter().collect(),
                workers,
                ..Default::default()
            }
        };
        let decode = |wire: &[&str], packed: bool| {
            let ranked = |rank| worker(Some(rank), packed.then_some("BLHNC"), &["A"]);
            NixlIdentity {
                tp_size: Some(4),
                phase_width: Some(4),
                workers: vec![ranked(0), ranked(2), worker(None, None, wire)],
                ..Default::default()
            }
        };
        for prefill in [prefill(false), prefill(true)] {
            assert!(prefill.mismatch(&decode(&["A"], true)).is_none());
            assert!(prefill.mismatch(&decode(&["A", "B"], true)).is_some());
            assert!(prefill.mismatch(&decode(&["A", "B"], false)).is_none());
            let physical = |name, minimum_observed| {
                let mut role = decode(&[name], true);
                let worker = &mut role.workers[2];
                worker.backend_name_source = Some(BackendNameSource::StaticContext);
                worker.first_backend_names = None;
                worker.backend_selected_names = Some(backend_names::SelectedNames {
                    minimum_observed,
                    maximum_unobserved: 1,
                    class_bounds: None,
                });
                role
            };
            assert!(prefill.mismatch(&physical("A", 1)).is_none());
            assert!(prefill.mismatch(&physical("B", 0)).is_none());
            assert!(prefill.mismatch(&physical("B", 1)).is_some());
        }
        let mut wide = prefill(true);
        wide.tp_size = Some(8);
        wide.phase_width = Some(32);
        wide.workers = (0..32)
            .map(|index| {
                worker(
                    None,
                    Some("BLHNC"),
                    if index < 15 { &["A"] } else { &["B"] },
                )
            })
            .collect();
        wide.rosters = vec![wide.workers.clone()];
        let narrow = NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(2),
            workers: vec![worker(None, None, &["A"])],
            ..Default::default()
        };
        assert_eq!(
            wide.mismatch(&narrow).map(|result| result.0),
            Some("attention_backend")
        );
    }

    #[test]
    fn cross_tp_single_head_mla_requires_replicated_token_widths() {
        let group = |bytes| {
            serde_json::from_value::<FpmCacheGroup>(json!({
                "name": "full",
                "kind": "attention",
                "num_layers": 1,
                "block_size_tokens": 64,
                "page_size_bytes": bytes,
                "transfer_bytes_per_block": bytes
            }))
            .unwrap()
        };
        let unknown = NixlIdentity::default();
        let mla = NixlIdentity {
            workers: vec![Worker {
                single_head_mla: true,
                ..Default::default()
            }],
            ..Default::default()
        };
        for (source, destination) in [(&mla, &unknown), (&unknown, &mla)] {
            let plan = |width| {
                crate::replay::CrossTpTransfer::for_observed(
                    (2, &[group(65536)]),
                    (4, &[group(width)]),
                    source,
                    destination,
                )
            };
            assert!(plan(65536).is_ok());
            assert!(
                plan(32768)
                    .unwrap_err()
                    .to_string()
                    .contains("single-head MLA")
            );
        }
    }

    #[test]
    fn cross_tp_pull_keeps_unranked_backends_with_one_complete_roster() {
        let worker = |tp_rank, names: &[&str]| Worker {
            tp_rank,
            backends: names.iter().map(|name| (*name).to_owned()).collect(),
            ..Default::default()
        };
        let prefill_workers = vec![worker(Some(0), &["a", "b"]), worker(Some(1), &["a", "b"])];
        let prefill = NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(2),
            workers: prefill_workers.clone(),
            rosters: vec![prefill_workers],
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Pull),
                ..Default::default()
            },
            ..Default::default()
        };
        let decode = |unranked: &[&str]| NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(4),
            workers: vec![
                worker(Some(0), &["a", "c"]),
                worker(Some(2), &["a", "c"]),
                worker(None, unranked),
            ],
            ..Default::default()
        };
        assert!(prefill.mismatch(&decode(&["a", "b", "c"])).is_none());
        assert_eq!(
            prefill.mismatch(&decode(&["b", "c"])).unwrap().0,
            "attention_backend"
        );
        let mut prefill = prefill;
        for worker in &mut prefill.workers {
            worker.backends.push("c".into());
        }
        prefill.rosters[0] = prefill.workers.clone();
        let unranked = |third: &[&str]| NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(4),
            workers: vec![
                worker(None, &["a"]),
                worker(None, &["b"]),
                worker(None, third),
            ],
            ..Default::default()
        };
        assert!(prefill.mismatch(&unranked(&["a", "b", "c"])).is_none());
        assert_eq!(
            prefill.mismatch(&unranked(&["c"])).unwrap().0,
            "attention_backend"
        );
    }

    #[test]
    fn cross_tp_pull_keeps_phase_less_backends_with_two_complete_rosters() {
        let worker = |tp_rank, names: &[&str], declared| {
            let mut worker = Worker {
                tp_rank,
                dp_rank: tp_rank.map(|_| 0),
                backends: names.iter().map(|name| (*name).to_owned()).collect(),
                ..Default::default()
            };
            if declared {
                worker.backend_name_source = Some(BackendNameSource::Declared);
                worker.recorded_backend_sets.insert(worker.backends.clone());
                worker.use_mla = Some(false);
            }
            worker
        };
        let complete = |tp, backends: &[&str], declared| {
            let workers: Vec<_> = (0..tp)
                .map(|rank| worker(Some(rank), backends, declared))
                .collect();
            NixlIdentity {
                tp_size: Some(tp),
                phase_width: Some(tp),
                rosters: vec![workers.clone()],
                workers,
                ..Default::default()
            }
        };
        for declared in [false, true] {
            let mut prefill = complete(2, &["a", "b"], declared);
            prefill.metadata.transfer_mode = Some(TransferMode::Pull);
            let decode = |names: &[&str]| {
                let mut role = complete(4, &["a", "c"], declared);
                role.workers.push(worker(None, names, declared));
                role
            };
            assert!(prefill.mismatch(&decode(&["a", "b", "c"])).is_none());
            assert_eq!(
                prefill
                    .mismatch(&decode(&["b", "c"]))
                    .map(|result| result.0),
                Some("attention_backend")
            );
        }
    }

    #[test]
    fn cross_tp_partial_pull_shares_gpu_order_with_unobserved_senders() {
        let worker = |tp_rank, backend: &str, host, permute| Worker {
            tp_rank,
            backends: vec![backend.into()],
            backend_name_source: Some(BackendNameSource::Declared),
            gpu_cache_layout: Layouts::named("LBNHC"),
            kv_cache_layout: Layouts::named(if host { "LBHNC" } else { "LBNHC" }),
            host_buffer: Some(host),
            permit_permute: Some(permute),
            use_mla: Some(false),
            ..Default::default()
        };
        let mut sender = worker(None, "a", false, false);
        sender.gpu_cache_layout = None;
        sender.kv_cache_layout = None;
        let prefill = NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(2),
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Pull),
                ..Default::default()
            },
            workers: vec![sender],
            ..Default::default()
        };
        let decode = |second_host, second_permute| NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(4),
            version: Some("0.33.0".into()),
            workers: vec![
                worker(Some(0), "a", true, true),
                worker(Some(2), "b", second_host, second_permute),
            ],
            ..Default::default()
        };
        assert!(prefill.mismatch(&decode(true, true)).is_none());
        assert_eq!(
            prefill
                .mismatch(&decode(false, false))
                .map(|result| result.0),
            Some("attention_backend and kv_cache_layout")
        );
    }

    #[test]
    fn cross_tp_partial_pull_needs_tp_slots_for_distinct_registrations() {
        let worker = |backend: &str, host, permute| Worker {
            backends: vec![backend.into()],
            backend_name_source: Some(BackendNameSource::Declared),
            gpu_cache_layout: Layouts::named("LBNHC"),
            kv_cache_layout: Layouts::named("LBNHC"),
            host_buffer: host,
            permit_permute: permute,
            use_mla: Some(false),
            ..Default::default()
        };
        let prefill = NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(4),
            version: Some("0.33.0".into()),
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Pull),
                ..Default::default()
            },
            workers: ["a", "b"]
                .into_iter()
                .enumerate()
                .map(|(rank, backend)| Worker {
                    tp_rank: Some(rank as u64),
                    dp_rank: Some(0),
                    ..worker(backend, Some(false), Some(false))
                })
                .collect(),
            ..Default::default()
        };
        let mut decode = NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(8),
            workers: vec![
                worker("a", Some(false), Some(false)),
                worker("a", Some(false), Some(true)),
                worker("a", Some(true), Some(false)),
            ],
            ..Default::default()
        };
        assert!(prefill.mismatch(&decode).is_none());
        decode.phase_width = Some(4);
        assert!(prefill.mismatch(&decode).is_some());
        decode.workers[2] = worker("a", None, Some(false));
        assert!(prefill.mismatch(&decode).is_none());
        decode.workers[2] = decode.workers[0].clone();
        assert!(prefill.mismatch(&decode).is_none());

        // All records allow A on the wire, but each declaration describes a
        // different worker. Two DP engines provide only four slots on route 0.
        decode.phase_width = Some(8);
        decode.workers = (0..5)
            .map(|i| {
                let names = vec!["a".into(), format!("aux{i}")];
                Worker {
                    backends: names.clone(),
                    recorded_backend_sets: [names].into_iter().collect(),
                    ..worker("a", Some(false), Some(false))
                }
            })
            .collect();
        assert!(prefill.mismatch(&decode).is_some());
        decode.workers.pop();
        assert!(prefill.mismatch(&decode).is_none());
    }

    #[test]
    fn cross_tp_single_route_uses_the_observed_dp_engines_order() {
        let choices = || Layouts::from_names(vec!["LBHNC".into(), "LBNHC".into()]);
        let prefill = NixlIdentity {
            tp_size: Some(1),
            phase_width: Some(1),
            version: Some("0.33.0".into()),
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Pull),
                ..Default::default()
            },
            workers: vec![Worker {
                gpu_cache_layout: Layouts::named("LBNHC"),
                kv_cache_layout: Layouts::named("LBHNC"),
                host_buffer: Some(true),
                permit_permute: Some(true),
                use_mla: Some(false),
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut decode = NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(2),
            workers: vec![
                Worker {
                    tp_rank: Some(0),
                    dp_rank: Some(0),
                    gpu_cache_layout: Layouts::named("LBNHC"),
                    host_buffer: Some(false),
                    permit_permute: Some(true),
                    use_mla: Some(false),
                    ..Default::default()
                },
                Worker {
                    dp_rank: Some(0),
                    gpu_cache_layout: choices(),
                    host_buffer: Some(false),
                    permit_permute: Some(true),
                    use_mla: Some(false),
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        assert!(prefill.mismatch(&decode).is_none());
        decode.workers[1].permit_permute = Some(false);
        assert!(prefill.mismatch(&decode).is_some());
    }

    #[test]
    fn cross_tp_pull_keeps_phase_less_layouts_with_two_complete_rosters() {
        let both_orders = Layouts::from_names(vec!["BLHNC".into(), "BLNHC".into()]);
        let worker = |tp_rank, orders: Option<Layouts>| Worker {
            tp_rank,
            dp_rank: tp_rank.map(|_| 0),
            gpu_cache_layout: orders,
            host_buffer: Some(false),
            permit_permute: Some(false),
            use_mla: Some(false),
            ..Default::default()
        };
        let complete = |tp, orders: Option<Layouts>| {
            let workers: Vec<_> = (0..tp)
                .map(|rank| worker(Some(rank), orders.clone()))
                .collect();
            NixlIdentity {
                tp_size: Some(tp),
                phase_width: Some(tp),
                rosters: vec![workers.clone()],
                workers,
                ..Default::default()
            }
        };
        let mut prefill = complete(2, both_orders);
        prefill.metadata.transfer_mode = Some(TransferMode::Pull);
        let mut decode = complete(4, Layouts::named("BLNHC"));
        decode.workers.push(worker(None, Layouts::named("BLNHC")));
        assert!(prefill.mismatch(&decode).is_none());
        decode.workers[4].gpu_cache_layout = Layouts::named("BLHNC");
        assert!(prefill.mismatch(&decode).is_some());

        prefill.phase_width = Some(4);
        prefill.rosters.clear();
        prefill.workers = vec![Worker::default()];
        assert_eq!(
            prefill.mismatch(&decode).map(|m| m.0),
            Some("kv_cache_layout")
        );
        decode.workers[4].gpu_cache_layout = Layouts::named("BLNHC");
        assert!(prefill.mismatch(&decode).is_none());
    }

    #[test]
    fn cross_tp_pull_preserves_folded_first_names_in_supplemental_slots() {
        let worker = |rank: Option<u64>, name: &str, exact: bool| Worker {
            tp_rank: rank,
            dp_rank: rank.map(|_| 0),
            gpu_cache_layout: Layouts::named("LBNHC"),
            backends: vec![name.to_ascii_lowercase()],
            first_backend_names: exact.then(|| BTreeSet::from([name.into()])),
            ..Default::default()
        };
        let complete = |tp, exact| {
            let workers: Vec<_> = (0..tp)
                .map(|rank| worker(Some(rank), "FLASH_ATTN", exact))
                .collect();
            NixlIdentity {
                tp_size: Some(tp),
                phase_width: Some(tp),
                rosters: vec![workers.clone()],
                workers,
                ..Default::default()
            }
        };
        let mut prefill = complete(2, true);
        prefill.metadata.transfer_mode = Some(TransferMode::Pull);
        for exact_slot in [true, false] {
            let mut decode = complete(4, exact_slot);
            decode.workers.push(worker(None, "flash_attn", false));
            assert!(prefill.mismatch(&decode).is_none());
            decode.workers[4] = worker(None, "flashinfer", false);
            assert_eq!(
                prefill.mismatch(&decode).map(|m| m.0),
                Some("attention_backend")
            );
            decode.workers[4] = worker(None, "flash_attn", true);
            assert_eq!(
                prefill.mismatch(&decode).map(|m| m.0),
                Some("attention_backend")
            );
        }
        let mut prefill = complete(2, false);
        prefill.metadata.transfer_mode = Some(TransferMode::Pull);
        prefill.workers.push(worker(None, "flash_attn", false));
        assert!(prefill.mismatch(&complete(4, true)).is_none());
    }

    #[test]
    fn cross_tp_pull_places_gpu_only_supplemental_registrations_on_gpu_slots() {
        let complete = |tp, host| {
            let workers: Vec<_> = (0..tp)
                .map(|rank| Worker {
                    tp_rank: Some(rank),
                    dp_rank: Some(0),
                    gpu_cache_layout: Layouts::named("BLHNC"),
                    host_buffer: Some(host),
                    permit_permute: Some(false),
                    use_mla: Some(false),
                    ..Default::default()
                })
                .collect();
            NixlIdentity {
                tp_size: Some(tp),
                phase_width: Some(tp),
                rosters: vec![workers.clone()],
                workers,
                ..Default::default()
            }
        };
        let mut prefill = complete(2, false);
        prefill.metadata.transfer_mode = Some(TransferMode::Pull);
        for order in [None, Layouts::named("BLHNC")] {
            let supplemental = Worker {
                gpu_cache_layout: order,
                requires_gpu_buffer: true,
                ..Default::default()
            };
            let mut decode = complete(4, true);
            decode.workers.push(supplemental.clone());
            assert_eq!(
                prefill.mismatch(&decode).map(|m| m.0),
                Some("kv_cache_layout")
            );

            let mut decode = complete(4, false);
            decode.workers.push(supplemental);
            assert!(prefill.mismatch(&decode).is_none());
        }
    }

    #[test]
    fn cross_tp_pull_places_supplemental_layout_and_backend_on_one_route() {
        let worker = |rank: Option<u64>, host, names: &[&str]| Worker {
            tp_rank: rank,
            dp_rank: rank.map(|_| 0),
            gpu_cache_layout: Layouts::named("LBNHC"),
            kv_cache_layout: Layouts::named(if host { "LBHNC" } else { "LBNHC" }),
            host_buffer: Some(host),
            permit_permute: Some(host),
            use_mla: Some(false),
            backend_name_source: Some(BackendNameSource::Declared),
            backends: names.iter().map(|name| (*name).to_owned()).collect(),
            recorded_backend_sets: [names.iter().map(|name| (*name).to_owned()).collect()]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        let complete = |tp| {
            let workers: Vec<_> = (0..tp)
                .map(|rank| {
                    let host = rank < tp / 2;
                    worker(Some(rank), host, &[if host { "a" } else { "b" }])
                })
                .collect();
            NixlIdentity {
                tp_size: Some(tp),
                phase_width: Some(tp),
                version: Some("0.33.0".into()),
                workers: workers.clone(),
                rosters: vec![workers],
                ..Default::default()
            }
        };
        let mut prefill = complete(2);
        prefill.metadata.transfer_mode = Some(TransferMode::Pull);
        let mut decode = complete(4);
        decode.workers.push(worker(None, true, &["b"]));
        assert_eq!(
            prefill.mismatch(&decode).map(|result| result.0),
            Some("attention_backend")
        );
        decode.workers[4] = worker(None, true, &["a", "b"]);
        assert!(prefill.mismatch(&decode).is_none());

        // The sparse prefill capture supplies no engine. The supplemental
        // decoder still must match a slot on its own roster.
        prefill.phase_width = Some(4);
        prefill.rosters.clear();
        prefill.workers = vec![Worker::default()];
        decode.workers = (0..4)
            .map(|rank| worker(Some(rank), true, &["a"]))
            .collect();
        decode.rosters = vec![decode.workers.clone()];
        decode.workers.push(worker(None, true, &["b"]));
        assert_eq!(
            prefill.mismatch(&decode).map(|result| result.0),
            Some("attention_backend")
        );
        decode.workers[4] = worker(None, true, &["a"]);
        assert!(prefill.mismatch(&decode).is_none());
    }

    #[test]
    fn cross_tp_pull_uses_unseen_sender_engines_on_every_route() {
        let worker = |rank: Option<u64>, layout| Worker {
            tp_rank: rank,
            dp_rank: rank.map(|_| 0),
            gpu_cache_layout: Layouts::named(layout),
            kv_cache_layout: Layouts::named(layout),
            host_buffer: Some(false),
            permit_permute: Some(false),
            use_mla: Some(false),
            ..Default::default()
        };
        let prefill = NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(4),
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Pull),
                ..Default::default()
            },
            workers: vec![worker(None, "BLHNC")],
            ..Default::default()
        };
        let mut decode = NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(4),
            version: Some("0.33.0".into()),
            workers: vec![worker(Some(2), "BLNHC")],
            ..Default::default()
        };
        assert!(prefill.mismatch(&decode).is_some());
        decode.workers[0] = worker(Some(2), "BLHNC");
        assert!(prefill.mismatch(&decode).is_none());
    }

    #[test]
    fn cross_tp_partial_pull_requires_one_gpu_order_per_engine() {
        let prefill = |orders: &[&str]| NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(2),
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Pull),
                ..Default::default()
            },
            workers: ["a", "b"]
                .into_iter()
                .enumerate()
                .map(|(rank, backend)| Worker {
                    tp_rank: Some(rank as u64),
                    dp_rank: Some(0),
                    backends: vec![backend.into()],
                    gpu_cache_layout: Layouts::from_names(
                        orders.iter().map(|s| (*s).into()).collect(),
                    ),
                    host_buffer: Some(false),
                    permit_permute: Some(false),
                    use_mla: Some(false),
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let decode = |unranked_order| NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(8),
            workers: [
                (Some(2), Some(0), "b", "BLNHC"),
                (None, None, "a", unranked_order),
            ]
            .into_iter()
            .map(|(tp_rank, dp_rank, backend, order)| Worker {
                tp_rank,
                dp_rank,
                backends: vec![backend.into()],
                gpu_cache_layout: Layouts::named(order),
                host_buffer: Some(false),
                permit_permute: Some(false),
                use_mla: Some(false),
                ..Default::default()
            })
            .collect(),
            ..Default::default()
        };
        for order in ["BLHNC", "BLNHC"] {
            assert!(prefill(&[order]).mismatch(&decode("BLHNC")).is_some());
        }
        let flexible = prefill(&["BLHNC", "BLNHC"]);
        assert!(flexible.mismatch(&decode("BLNHC")).is_none());
        assert_eq!(
            flexible
                .mismatch(&decode("BLHNC"))
                .map(|(field, _, _)| field),
            Some("attention_backend and kv_cache_layout")
        );
        let mut unchecked = decode("BLHNC");
        unchecked.metadata.enforce_handshake_compat = Some(false);
        assert_eq!(
            flexible.mismatch(&unchecked).map(|(field, _, _)| field),
            Some("kv_cache_layout")
        );
        unchecked.workers[1].gpu_cache_layout = Layouts::named("BLNHC");
        assert!(flexible.mismatch(&unchecked).is_none());

        let mut partial = flexible;
        partial.workers.pop();
        assert!(partial.mismatch(&decode("BLNHC")).is_none());
        assert_eq!(
            partial.mismatch(&decode("BLHNC")).map(|result| result.0),
            Some("attention_backend and kv_cache_layout")
        );
    }

    #[test]
    fn cross_tp_partial_pull_checks_dp_less_workers_against_engine_orders() {
        let worker = |tp_rank, dp_rank, layout, permit_permute| Worker {
            tp_rank,
            dp_rank,
            backends: vec!["a".into()],
            gpu_cache_layout: Layouts::named(layout),
            host_buffer: Some(false),
            permit_permute: Some(permit_permute),
            use_mla: Some(false),
            ..Default::default()
        };
        let mut sender = worker(Some(0), Some(0), "LBNHC", true);
        sender.host_buffer = Some(true);
        let prefill = NixlIdentity {
            tp_size: Some(2),
            phase_width: Some(2),
            version: Some("0.31.0".into()),
            metadata: TransferMetadata {
                transfer_mode: Some(TransferMode::Pull),
                ..Default::default()
            },
            workers: vec![sender],
            ..Default::default()
        };
        let decode = |tp_rank| NixlIdentity {
            tp_size: Some(4),
            phase_width: Some(8),
            workers: vec![
                worker(Some(0), Some(0), "LBNHC", true),
                worker(Some(0), Some(1), "LBNHC", true),
                worker(tp_rank, None, "LBHNC", false),
            ],
            ..Default::default()
        };
        let mismatch = |decode: &NixlIdentity| prefill.mismatch(decode).map(|(field, _, _)| field);
        for tp_rank in [None, Some(1)] {
            let mut decode = decode(tp_rank);
            assert_eq!(
                mismatch(&decode),
                Some("attention_backend and kv_cache_layout")
            );
            decode.phase_width = Some(12);
            assert_eq!(mismatch(&decode), None);
            decode.phase_width = Some(8);
            decode.workers[1].gpu_cache_layout =
                Layouts::from_names(vec!["LBHNC".into(), "LBNHC".into()]);
            assert_eq!(mismatch(&decode), None);
        }
        // Each unseen engine supplies only one GPU order.
        let mut decode = decode(Some(1));
        decode.workers.push(worker(Some(1), None, "BLHNC", true));
        decode.phase_width = Some(12);
        assert_eq!(
            mismatch(&decode),
            Some("attention_backend and kv_cache_layout")
        );
        decode.phase_width = Some(16);
        assert_eq!(mismatch(&decode), None);
        // Three observations use the two unseen engines with different orders.
        decode.workers.push(worker(Some(0), None, "BLHNC", true));
        assert_eq!(mismatch(&decode), None);
    }

    #[test]
    fn cross_tp_pair_rejects_conflicting_observed_layer_membership() {
        let worker = |layers: &[&str]| Worker {
            group_layers: BTreeSet::from([vec![Some(
                layers.iter().map(|name| (*name).to_owned()).collect(),
            )]]),
            ..Default::default()
        };
        let mut observed = worker(&["attn.0"]);
        observed.combine(&worker(&["attn.1"])).unwrap();
        let prefill = NixlIdentity {
            workers: vec![observed],
            ..Default::default()
        };
        let decode = NixlIdentity {
            workers: vec![worker(&["attn.0"])],
            ..Default::default()
        };
        let group = |bytes| {
            serde_json::from_value::<FpmCacheGroup>(json!({
                "name": "full", "kind": "attention", "num_layers": 1,
                "block_size_tokens": 64, "page_size_bytes": bytes,
                "transfer_bytes_per_block": bytes,
            }))
            .unwrap()
        };
        let check = |p, d| {
            crate::replay::CrossTpTransfer::for_observed(
                (1, &[group(65_536)]),
                (2, &[group(32_768)]),
                p,
                d,
            )
        };
        let missing = NixlIdentity::default();
        let extra_layer = NixlIdentity {
            workers: vec![worker(&["attn.0", "attn.1"])],
            ..Default::default()
        };
        assert!(check(&decode, &missing).is_ok());
        assert!(check(&missing, &decode).is_ok());
        for error in [
            check(&prefill, &decode).unwrap_err(),
            check(&extra_layer, &missing).unwrap_err(),
            check(&missing, &extra_layer).unwrap_err(),
        ] {
            assert!(
                error
                    .to_string()
                    .contains("matching cache group layer memberships")
            );
        }
    }

    #[test]
    fn a_bound_receipt_cannot_be_read_as_an_original_receipt() {
        let probe = json!({"schema_version":"aisimulate-onboarding-runtime-probe/v1","nixl_observation":{"worker_observations_sha256":"edited"}});
        let compact =
            json!({"observation_provenance":"source_references","worker_observation_digests":[]});
        let null_snapshot = json!({"schema_version":"aisimulate-onboarding-runtime-probe/v1","nixl_observation":null});
        for record in [probe, compact, null_snapshot] {
            assert!(
                NixlIdentity::observed(None, &record.to_string(), Some(1), Some(1), None).is_err()
            );
        }
    }

    #[test]
    fn original_compact_cells_keep_initialized_layout_and_mamba_requirements() {
        let captured = |layout: &str, groups: Value, transfer: Value| {
            let mut entry = json!({
                "source":"vllm_initialized_cache", "observer_schema_version":"v1",
                "runtime_settings":{"cache_config":{"kv_cache_layout":layout},"model_config":{"use_mla":false}},
                "artifacts":(["worker","scheduler"].map(|p| json!({"path":p,"sha256":"0".repeat(64)}))),
                "rank_capacities":[{"dp_rank":0,"tp_rank":0}]
            });
            if !transfer.is_null() {
                entry["runtime_settings"]["kv_transfer_config"] = transfer;
            }
            json!({"observation_provenance":"source_references","cell_observations":[{
                "cache_groups":groups, "runtime_memory":{"provenance":entry.to_string()}
            }]})
        };
        let compact = |layout: &str, groups: Value| {
            captured(layout, groups, json!({"kv_buffer_device":"cuda"}))
        };
        let unknown = |layout| observe(captured(layout, json!([]), Value::Null), "prefill");
        let left = observe(compact("LBNHC", json!([])), "prefill");
        let right = observe(compact("LBHNC", json!([])), "decode");
        assert_eq!(left.mismatch(&right).unwrap().0, "kv_cache_layout");
        assert!(left.mismatch(&left).is_none());
        // Only the LBNHC -> LBHNC permutation can explain this pair when the buffer is unknown.
        assert!(unknown("LBNHC").mismatch(&right).is_none());
        assert_eq!(
            unknown("BLHNC").mismatch(&right).unwrap().0,
            "kv_cache_layout"
        );
        let no_permutation = observe(
            captured("LBNHC", json!([]), json!({"enable_permute_local_kv":false})),
            "prefill",
        );
        assert_eq!(
            no_permutation.mismatch(&right).unwrap().0,
            "kv_cache_layout"
        );
        let disabled = observe(
            json!({"runtime_settings":{"scheduler_config":{
                "disable_hybrid_kv_cache_manager":true
            }}}),
            "prefill",
        );
        assert!(disabled.mismatch(&right).is_none());
        let window = json!([{"kind":"attention", "sliding_window":128}]);
        let decoder = observe(compact("LBNHC", window), "decode");
        let mut sender = compact("LBHNC", json!([]));
        assert!(
            observe(sender.clone(), "prefill")
                .mismatch(&decoder)
                .is_none()
        );
        sender["runtime_settings"] =
            json!({"scheduler_config":{"disable_hybrid_kv_cache_manager":false}});
        let sender = observe(sender, "prefill");
        assert_eq!(sender.mismatch(&decoder).unwrap().0, "kv_cache_layout");
        assert!(sender.mismatch(&right).is_none());
        for count in [0, 1] {
            let mamba = observe(
                compact(
                    "LBHNC",
                    json!([{"kind":"state","prefill_checkpoint_blocks":count}]),
                ),
                "decode",
            );
            assert!(mamba.workers.iter().all(|w| w.requires_hma));
            assert_eq!(
                disabled.mismatch(&mamba).unwrap().0,
                "disable_hybrid_kv_cache_manager"
            );
        }
    }

    #[test]
    fn ambiguous_physical_layouts_require_a_permitted_pair() {
        let worker = |layouts: &[&str]| Worker {
            kv_cache_layout: Layouts::from_names(
                layouts.iter().map(|name| name.to_string()).collect(),
            ),
            use_mla: Some(false),
            ..Default::default()
        };
        let layer_outer = worker(&["LBHNC", "LBNHC", "LHBNC"]);
        let block_outer = worker(&["BLHNC", "BLNHC", "BHLNC"]);
        for (p, d) in [(&layer_outer, &block_outer), (&block_outer, &layer_outer)] {
            assert!(p.excludes_layout(d, Some("0.32.0"), false));
            assert!(!p.excludes_layout(p, Some("0.32.0"), false));
        }
        let p = worker(&["LBHNC", "BLHNC"]);
        let mut d = worker(&["LBNHC", "BLNHC"]);
        assert!(!p.excludes_layout(&d, Some("0.32.0"), false));
        assert!(d.excludes_layout(&p, Some("0.32.0"), false));
        d.permit_permute = Some(false);
        assert!(p.excludes_layout(&d, Some("0.32.0"), false));
        d.use_mla = Some(true);
        assert!(!p.excludes_layout(&d, Some("0.32.0"), false));
        let mut captured = layer_outer.clone();
        captured.combine(&worker(&["BLNHC", "LHBNC"])).unwrap();
        assert_eq!(captured.kv_cache_layout, Layouts::named("LHBNC"));
        assert!(captured.combine(&block_outer).is_err());
    }

    #[test]
    fn one_physical_layout_has_to_serve_all_routable_dp_peers() {
        let p = Worker {
            kv_cache_layout: Layouts::from_names(
                ["BHLNC", "BLHNC", "BLNHC"].map(str::to_owned).to_vec(),
            ),
            use_mla: Some(false),
            ..Default::default()
        };
        let local = |name| Worker {
            kv_cache_layout: Layouts::named(name),
            ..p.clone()
        };
        let mut receiver = local("LBNHC");
        receiver.permit_permute = Some(true);
        for version in ["0.31.0", "0.32.0", "0.33.0"] {
            let native = local("LBNHC");
            let converted = local("LBHNC");
            assert!(layout::routable(
                &[&native],
                &[&receiver],
                Some(version),
                false,
                layout::ALL
            ));
            assert!(layout::routable(
                &[&converted],
                &[&receiver],
                Some(version),
                false,
                layout::ALL
            ));
            assert!(!layout::routable(
                &[&native, &converted],
                &[&receiver],
                Some(version),
                false,
                layout::ALL
            ));
        }
        let a = local("BLHNC");
        let b = local("BLNHC");
        let mla = Worker {
            use_mla: Some(true),
            ..b.clone()
        };
        assert!(!layout::routable(
            &[],
            &[&a, &b],
            Some("0.32.0"),
            false,
            layout::ALL
        ));
        assert!(layout::routable(
            &[&a, &b],
            &[],
            Some("0.32.0"),
            false,
            layout::ALL
        ));
        assert!(!layout::routable(
            &[&p, &p],
            &[&a, &b],
            Some("0.32.0"),
            false,
            layout::ALL
        ));
        assert!(!layout::routable(
            &[&a, &b],
            &[&p, &p],
            Some("0.32.0"),
            false,
            layout::ALL
        ));
        assert!(layout::routable(
            &[&p, &p],
            &[&a, &mla],
            Some("0.32.0"),
            false,
            layout::ALL
        ));
        assert!(layout::routable(
            &[&p, &p],
            &[&a, &p],
            Some("0.32.0"),
            false,
            layout::ALL
        ));
        let remote = local("LBHNC");
        let permuted = local("LBNHC");
        assert!(!layout::routable(
            &[&remote, &permuted],
            &[&permuted, &permuted],
            Some("0.32.0"),
            false,
            layout::ALL
        ));
        assert!(!layout::routable(
            &[&remote, &permuted],
            &[&remote, &permuted],
            Some("0.32.0"),
            false,
            layout::ALL
        ));
    }

    #[test]
    fn physical_layout_mismatch_follows_the_decoder_transfer_direction() {
        let w = |layout: &str| Worker {
            kv_cache_layout: Layouts::named(layout),
            use_mla: Some(false),
            ..Default::default()
        };
        let (p, mut d) = (w("LBHNC"), w("LBNHC"));
        assert!(!p.excludes_layout(&d, Some("0.33.0"), false));
        assert!(d.excludes_layout(&p, Some("0.33.0"), false));
        assert!(!p.excludes_layout(&w("BLNHC"), Some("0.31.0"), false));
        assert!(p.excludes_layout(&w("BLNHC"), Some("0.32.0"), false));
        d.permit_permute = Some(false);
        assert!(p.excludes_layout(&d, Some("0.33.0"), false));
        d.permit_permute = Some(true);
        d.requires_hma = true;
        assert!(p.excludes_layout(&d, Some("0.33.0"), false));
        for mla in [Some(true), None] {
            d.use_mla = mla;
            assert!(!p.excludes_layout(&d, Some("0.33.0"), false));
        }
    }
}
