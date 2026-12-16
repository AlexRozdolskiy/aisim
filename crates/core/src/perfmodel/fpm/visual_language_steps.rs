// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact visual-context CUDA timing, with backend-specific interval boundaries.

use std::collections::{HashMap, hash_map::Entry};
use std::path::Path;

use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::perfmodel::perf_database::parquet_loader::PerfReader;
use crate::{AicError, BackendKind};

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
enum VisualLanguageClock {
    #[serde(rename = "vllm_visual_language_forward_cuda_v1")]
    VllmLanguageForward,
    #[serde(rename = "sglang_visual_decode_runner_cuda_v1")]
    SglangDecodeRunner,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct VisualLanguageStepScope {
    pub(crate) system: String,
    pub(crate) model: String,
    pub(crate) model_revision: String,
    pub(crate) backend_version: String,
    clock: VisualLanguageClock,
    pub(crate) kv_cache_dtype: String,
    pub(crate) weight_quantization: String,
    graph_config_sha256: String,
    pub(crate) topology: VisualLanguageStepTopology,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct VisualLanguageStepTopology {
    pub(crate) tp: u32,
    pub(crate) pp: u32,
    pub(crate) dp: u32,
    pub(crate) cp: u32,
    pub(crate) dcp: u32,
    pub(crate) moe_tp: u32,
    pub(crate) moe_ep: u32,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq)]
#[serde(rename_all = "snake_case")]
enum GraphMode {
    Full,
    Piecewise,
    None,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Phase {
    Prefill,
    Decode,
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq)]
#[serde(deny_unknown_fields)]
struct Slot {
    phase: Phase,
    fresh_tokens: u32,
    past_kv_tokens: u32,
    prefill_runs_as_decode: bool,
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq)]
#[serde(deny_unknown_fields)]
struct Route {
    cohort: String,
    conditioning_sha256: String,
    graph_mode: GraphMode,
    padded_tokens: u32,
    padded_requests: u32,
    slots: Vec<Slot>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Query {
    scope: VisualLanguageStepScope,
    route: Route,
}

#[derive(Clone, Debug)]
pub(crate) struct VisualLanguageSteps {
    scope: VisualLanguageStepScope,
    measurements: HashMap<Route, f64>,
}

impl VisualLanguageSteps {
    pub(crate) fn from_parquet(path: &Path, sha256: &str) -> Result<Self, AicError> {
        if !is_sha256(sha256) {
            return Err(invalid("library sha256 must be a lowercase SHA-256"));
        }
        let mut parquet = PerfReader::open_verified(path, sha256)?;
        let schema = parquet.col("schema_version")?;
        let scope = parquet.col("scope_json")?;
        let route = parquet.col("route_json")?;
        let latency = parquet.col("latency_ms")?;
        let mut library_scope = None;
        let mut measurements = HashMap::new();
        for row in parquet.rows()? {
            let row = row?;
            if row.u32(schema)? != 1 {
                return Err(invalid("unsupported Parquet schema_version; expected 1"));
            }
            let scope: VisualLanguageStepScope = parse(row.str(scope)?, "scope_json")?;
            let route: Route = parse(row.str(route)?, "route_json")?;
            scope.validate_route(&route)?;
            if let Some(expected) = &library_scope {
                if expected != &scope {
                    return Err(invalid("Parquet rows have different scopes"));
                }
            } else {
                scope.validate()?;
                library_scope = Some(scope);
            }
            let latency = row.f64(latency)?;
            if !latency.is_finite() || latency <= 0.0 {
                return Err(invalid("latency_ms must be finite and positive"));
            }
            match measurements.entry(route) {
                Entry::Occupied(_) => return Err(invalid("duplicate measured route")),
                Entry::Vacant(entry) => entry.insert(latency),
            };
        }
        parquet.verify_sha256(sha256)?;
        let scope = library_scope.ok_or_else(|| invalid("Parquet library has no measurements"))?;
        Ok(Self {
            scope,
            measurements,
        })
    }

    pub(crate) fn scope(&self) -> &VisualLanguageStepScope {
        &self.scope
    }

    pub(crate) fn estimate_latency_ms(&self, query_json: &str) -> Result<f64, AicError> {
        let query: Query = parse(query_json, "query")?;
        query.scope.validate()?;
        query.scope.validate_route(&query.route)?;
        if query.scope != self.scope {
            return Err(AicError::FpmQueryUnsupported(
                "visual language query does not match the measured scope".into(),
            ));
        }
        self.measurements.get(&query.route).copied().ok_or_else(|| {
            AicError::FpmQueryUnsupported(
                "no visual language CUDA measurement for the exact requested route".into(),
            )
        })
    }
}

impl VisualLanguageStepScope {
    pub(crate) fn backend(&self) -> BackendKind {
        match self.clock {
            VisualLanguageClock::VllmLanguageForward => BackendKind::Vllm,
            VisualLanguageClock::SglangDecodeRunner => BackendKind::Sglang,
        }
    }

    fn validate(&self) -> Result<(), AicError> {
        if [
            &self.system,
            &self.model,
            &self.model_revision,
            &self.backend_version,
            &self.kv_cache_dtype,
            &self.weight_quantization,
        ]
        .iter()
        .any(|value| value.trim().is_empty())
        {
            return Err(invalid("scope identity fields must be nonempty"));
        }
        if !is_sha256(&self.graph_config_sha256) {
            return Err(invalid(
                "scope graph_config_sha256 must be a lowercase SHA-256",
            ));
        }
        let topology = &self.topology;
        if topology.dp != 1 {
            return Err(invalid("measured timing requires attention DP1"));
        }
        if [
            topology.tp,
            topology.pp,
            topology.cp,
            topology.dcp,
            topology.moe_tp,
            topology.moe_ep,
        ]
        .contains(&0)
        {
            return Err(invalid("scope topology counts must be positive"));
        }
        if self.clock == VisualLanguageClock::SglangDecodeRunner
            && [
                topology.tp,
                topology.pp,
                topology.cp,
                topology.dcp,
                topology.moe_tp,
                topology.moe_ep,
            ]
            .iter()
            .any(|&count| count != 1)
        {
            return Err(invalid(
                "SGLang Decode runner timing requires a singleton topology",
            ));
        }
        Ok(())
    }

    fn validate_route(&self, route: &Route) -> Result<(), AicError> {
        route.validate()?;
        if self.clock == VisualLanguageClock::SglangDecodeRunner
            && (route.cohort != "c1"
                || route.graph_mode != GraphMode::Full
                || route.padded_tokens != 1
                || route.padded_requests != 1
                || !matches!(
                    &route.slots[..],
                    [Slot {
                        phase: Phase::Decode,
                        ..
                    }]
                ))
        {
            return Err(invalid(
                "SGLang Decode runner timing requires one FULL graph Decode slot",
            ));
        }
        Ok(())
    }
}

impl Route {
    fn validate(&self) -> Result<(), AicError> {
        if self.cohort.trim().is_empty() || self.slots.is_empty() {
            return Err(invalid("route requires a cohort and at least one slot"));
        }
        if !is_sha256(&self.conditioning_sha256) {
            return Err(invalid(
                "route conditioning_sha256 must be a lowercase SHA-256",
            ));
        }
        let requests = u32::try_from(self.slots.len())
            .map_err(|_| invalid("route has too many request slots"))?;
        let mut tokens = 0_u32;
        for slot in &self.slots {
            if slot.fresh_tokens == 0 {
                return Err(invalid("slot fresh_tokens must be positive"));
            }
            if slot.phase == Phase::Decode && slot.fresh_tokens != 1 {
                return Err(invalid(
                    "ordinary Decode slots must schedule one fresh token",
                ));
            }
            if slot.prefill_runs_as_decode
                && (slot.phase != Phase::Prefill
                    || slot.fresh_tokens != 1
                    || slot.past_kv_tokens == 0)
            {
                return Err(invalid(
                    "prefill_runs_as_decode requires one Prefill token over past KV",
                ));
            }
            if self.graph_mode == GraphMode::Full
                && slot.phase == Phase::Prefill
                && !slot.prefill_runs_as_decode
            {
                return Err(invalid(
                    "full graph requires Prefill slots to run as Decode",
                ));
            }
            tokens = tokens
                .checked_add(slot.fresh_tokens)
                .ok_or_else(|| invalid("total fresh tokens overflow"))?;
        }
        if self.padded_requests < requests || self.padded_tokens < tokens {
            return Err(invalid(
                "graph padding cannot be smaller than scheduled requests or tokens",
            ));
        }
        if self.graph_mode == GraphMode::None
            && (self.padded_requests != requests || self.padded_tokens != tokens)
        {
            return Err(invalid("eager route cannot declare graph padding"));
        }
        if self.graph_mode == GraphMode::Full && self.padded_tokens != self.padded_requests {
            return Err(invalid("full graph requires one token per padded request"));
        }
        Ok(())
    }
}

fn parse<T: DeserializeOwned>(text: &str, field: &str) -> Result<T, AicError> {
    serde_json::from_str(text).map_err(|error| invalid(format!("invalid {field}: {error}")))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

fn invalid(message: impl std::fmt::Display) -> AicError {
    AicError::InvalidEngineConfig(format!("visual language CUDA timing: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::sync::Arc;

    use arrow_array::{Float64Array, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use serde_json::{Value, json};
    use sha2::{Digest, Sha256};

    fn scope() -> Value {
        json!({
            "system": "fixture-gpu", "model": "fixture/VisualModel", "model_revision": "fixture-revision",
            "backend_version": "fixture", "clock": "vllm_visual_language_forward_cuda_v1", "kv_cache_dtype": "fp8_e4m3",
            "weight_quantization": "nvfp4", "graph_config_sha256": "a".repeat(64),
            "topology": {"tp": 1, "pp": 1, "dp": 1, "cp": 1, "dcp": 1, "moe_tp": 1, "moe_ep": 1}
        })
    }

    fn route(cohort: &str) -> Value {
        json!({
            "cohort": cohort, "conditioning_sha256": "b".repeat(64),
            "graph_mode": "piecewise", "padded_tokens": 16, "padded_requests": 2,
            "slots": [
                {"phase": "decode", "fresh_tokens": 1, "past_kv_tokens": 8, "prefill_runs_as_decode": false},
                {"phase": "prefill", "fresh_tokens": 9, "past_kv_tokens": 0, "prefill_runs_as_decode": false}
            ]
        })
    }

    fn table(path: &Path, samples: &[(i64, Value, Value, f64)]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("schema_version", DataType::Int64, false),
            Field::new("scope_json", DataType::Utf8, false),
            Field::new("route_json", DataType::Utf8, false),
            Field::new("latency_ms", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int64Array::from_iter_values(
                    samples.iter().map(|row| row.0),
                )),
                Arc::new(StringArray::from_iter_values(
                    samples.iter().map(|row| row.1.to_string()),
                )),
                Arc::new(StringArray::from_iter_values(
                    samples.iter().map(|row| row.2.to_string()),
                )),
                Arc::new(Float64Array::from_iter_values(
                    samples.iter().map(|row| row.3),
                )),
            ],
        )
        .unwrap();
        let mut writer = ArrowWriter::try_new(File::create(path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    fn query(scope: Value, route: Value) -> String {
        json!({"scope": scope, "route": route}).to_string()
    }

    fn table_digest(path: &Path) -> String {
        format!("{:x}", Sha256::digest(std::fs::read(path).unwrap()))
    }

    #[test]
    fn binds_routes_to_ordered_slots_and_cohort() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("measurements.parquet");
        table(
            &path,
            &[
                (1, scope(), route("c2"), 2.5),
                (1, scope(), route("c4"), 7.25),
            ],
        );
        let observations = VisualLanguageSteps::from_parquet(&path, &table_digest(&path)).unwrap();
        assert_eq!(observations.scope().model, "fixture/VisualModel");
        // Distinct exact latencies are the explicit literals in the two fixture rows above.
        assert_eq!(
            observations
                .estimate_latency_ms(&query(scope(), route("c2")))
                .unwrap(),
            2.5
        );
        assert_eq!(
            observations
                .estimate_latency_ms(&query(scope(), route("c4")))
                .unwrap(),
            7.25
        );

        let mut reordered = route("c2");
        reordered["slots"].as_array_mut().unwrap().swap(0, 1);
        let mut foreign = scope();
        foreign["graph_config_sha256"] = json!("c".repeat(64));
        for request in [
            query(scope(), reordered),
            query(foreign, route("c2")),
            query(scope(), route("c3")),
        ] {
            assert!(matches!(
                observations.estimate_latency_ms(&request),
                Err(AicError::FpmQueryUnsupported(_))
            ));
        }
    }

    #[test]
    fn binds_full_graph_prefill_as_decode_and_padding() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("measurements.parquet");
        let mut measured = route("c2");
        measured["graph_mode"] = json!("full");
        measured["padded_tokens"] = json!(4);
        measured["padded_requests"] = json!(4);
        measured["slots"][1]["fresh_tokens"] = json!(1);
        measured["slots"][1]["past_kv_tokens"] = json!(8);
        measured["slots"][1]["prefill_runs_as_decode"] = json!(true);
        table(&path, &[(1, scope(), measured.clone(), 3.5)]);
        let library = VisualLanguageSteps::from_parquet(&path, &table_digest(&path)).unwrap();
        // The only measured row in this fixture is the full graph lane above.
        assert_eq!(
            library
                .estimate_latency_ms(&query(scope(), measured.clone()))
                .unwrap(),
            3.5
        );
        let mut other_capture = measured.clone();
        other_capture["padded_tokens"] = json!(2);
        other_capture["padded_requests"] = json!(2);
        assert!(matches!(
            library.estimate_latency_ms(&query(scope(), other_capture)),
            Err(AicError::FpmQueryUnsupported(_))
        ));
        measured["slots"][1]["prefill_runs_as_decode"] = json!(false);
        assert!(matches!(
            library.estimate_latency_ms(&query(scope(), measured)),
            Err(AicError::InvalidEngineConfig(_))
        ));
    }

    #[test]
    fn rejects_bad_measurement_libraries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("measurements.parquet");
        let mut wrong_clock = scope();
        wrong_clock["clock"] = json!("vllm_native_ar_model_step_cuda_v1");
        let mut multi_rank = scope();
        multi_rank["topology"]["dp"] = json!(2);
        let mut wrong_scope = scope();
        wrong_scope["backend_version"] = json!("other-build");
        let mut wrong_route = route("c2");
        wrong_route["padded_tokens"] = json!(1);
        for samples in [
            vec![],
            vec![(2, scope(), route("c2"), 2.5)],
            vec![(1, wrong_clock, route("c2"), 2.5)],
            vec![(1, multi_rank, route("c2"), 2.5)],
            vec![(1, scope(), wrong_route, 2.5)],
            vec![(1, scope(), route("c2"), f64::NAN)],
            vec![(1, scope(), route("c2"), 0.0)],
            vec![
                (1, scope(), route("c2"), 2.5),
                (1, wrong_scope, route("c4"), 7.25),
            ],
            vec![
                (1, scope(), route("c2"), 2.5),
                (1, scope(), route("c2"), 7.25),
            ],
        ] {
            table(&path, &samples);
            assert!(matches!(
                VisualLanguageSteps::from_parquet(&path, &table_digest(&path)),
                Err(AicError::InvalidEngineConfig(_))
            ));
        }
    }

    #[test]
    fn rejects_wrong_digest_before_admitting_rows() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("measurements.parquet");
        table(&path, &[(1, scope(), route("c2"), 2.5)]);
        assert!(matches!(
            VisualLanguageSteps::from_parquet(&path, &"d".repeat(64)),
            Err(AicError::PerfDatabase(message)) if message.contains("SHA-256 mismatch")
        ));
    }

    #[cfg(unix)]
    #[test]
    fn verifies_the_open_parquet_when_the_path_is_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("measurements.parquet");
        let replacement = dir.path().join("replacement.parquet");
        table(&path, &[(1, scope(), route("c2"), 2.5)]);
        table(&replacement, &[(1, scope(), route("c2"), 7.25)]);
        let digest = table_digest(&path);
        let mut reader = PerfReader::open_verified(&path, &digest).unwrap();
        std::fs::rename(replacement, &path).unwrap();
        let column = reader.col("latency_ms").unwrap();
        let measured = reader.rows().unwrap().next().unwrap().unwrap();
        assert_eq!(measured.f64(column).unwrap(), 2.5);
        assert_ne!(digest, table_digest(&path));
        reader.verify_sha256(&digest).unwrap();
    }
}
