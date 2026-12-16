// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Incremental cost of Kimi K3.1's 279 fused/pure decode collectives after
//! overlap with other GPU work. Rows describe one complete forward per rank.

use crate::AicError;
use crate::common::enums::DatabaseMode;
use crate::operators::kimi_fused_moe::KimiK31FusedMoeOp;
use crate::operators::{Op, PerformanceResult, RuntimeContext, Source};
use crate::perf_database::PerfDatabase;
use crate::perfmodel::DataType;
use crate::perfmodel::engine::spec::EngineSpec;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExposedCell {
    pub batch: u32,
    pub past: u32,
    pub exposed_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KimiK31FusedAllReduceOp {
    pub name: String,
    pub scale_factor: f64,
    #[serde(deserialize_with = "curve_cells")]
    pub cells: Vec<ExposedCell>,
}

fn curve_cells<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<ExposedCell>, D::Error> {
    let cells = Vec::<ExposedCell>::deserialize(d)?;
    validate_cells(&cells).map_err(serde::de::Error::custom)?;
    Ok(cells)
}

fn validate_cells(cells: &[ExposedCell]) -> Result<(), AicError> {
    if cells.is_empty()
        || cells
            .iter()
            .any(|c| c.batch == 0 || c.past == 0 || !c.exposed_ms.is_finite() || c.exposed_ms < 0.0)
        || cells
            .windows(2)
            .any(|c| (c[0].batch, c[0].past) >= (c[1].batch, c[1].past))
    {
        return Err(AicError::InvalidPerfData(
            "expected finite, nonnegative Kimi all-reduce cells sorted by unique (batch, past)"
                .into(),
        ));
    }
    Ok(())
}

fn qualified_model(name: &str) -> bool {
    if name == "moonshotai/Kimi-K3.1-Pro" {
        return true;
    }
    let config = Path::new(name).join("config.json");
    config.is_file()
        && std::fs::read(config).is_ok_and(|bytes| {
            format!("{:x}", Sha256::digest(bytes))
                == "d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202"
        })
}

// Only a primary consisting of the curve itself is certain to succeed at its
// calibrated coordinates. A sibling in a compound primary could trigger fallback.
fn is_curve_primary(op: &Op) -> bool {
    match op.without_identity_wrappers() {
        Op::Fallback(f) => is_curve_primary(&f.primary),
        Op::KimiK31FusedAllReduce(_) | Op::KimiK31FusedMoe(_) => true,
        _ => false,
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum ShapeCoverage {
    Total,
    Table,
    KimiCurve,
}

/// Outside its measured shapes a curve requires a working fallback. Either
/// branch of a nested Fallback can cover all shapes, whereas every child of
/// an overlap or a sequential group must cover a shape to price the group.
fn shape_coverage(op: &Op) -> ShapeCoverage {
    use ShapeCoverage::*;
    let combined = |ops: &[Op]| ops.iter().map(shape_coverage).max().unwrap_or(Total);
    match op {
        Op::KimiK31FusedAllReduce(_) | Op::KimiK31FusedMoe(_) => KimiCurve,
        Op::Embedding(_) | Op::HostEmbedding(_) | Op::Elementwise(_) | Op::P2P(_) => Total,
        Op::CustomAllReduce(comm) if comm.tp_size <= 1 => Total,
        Op::Nccl(comm) if comm.num_gpus <= 1 => Total,
        Op::Overlap(group) => combined(&group.group_a).max(combined(&group.group_b)),
        Op::TokenScale(scale) => shape_coverage(&scale.op),
        Op::Fallback(group) => match (shape_coverage(&group.primary), combined(&group.fallback)) {
            (Total, _) | (_, Total) => Total,
            (primary, fallback) => primary.max(fallback),
        },
        _ => Table,
    }
}

pub(crate) fn needs_component_fallback(op: &Op) -> bool {
    shape_coverage(op) == ShapeCoverage::KimiCurve
}

// On a miss, an empty group contributes zero. A sparse child propagates its
// coverage error even when another child in the sum or overlap has a price.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum MissPath {
    Empty,
    Components,
    Uncovered,
}

fn miss_path<'a>(ops: impl Iterator<Item = &'a Op>) -> MissPath {
    use MissPath::*;
    ops.map(|op| match op {
        Op::KimiK31FusedAllReduce(_) | Op::KimiK31FusedMoe(_) => Uncovered,
        Op::Overlap(group) => miss_path(group.group_a.iter().chain(&group.group_b)),
        Op::TokenScale(scale) => miss_path(std::iter::once(scale.op.as_ref())),
        Op::Fallback(group) => match miss_path(std::iter::once(group.primary.as_ref())) {
            Empty => Empty,
            Components if shape_coverage(&group.primary) == ShapeCoverage::Total => Components,
            _ => miss_path(group.fallback.iter()),
        },
        _ => Components,
    })
    .max()
    .unwrap_or(Empty)
}

pub(crate) fn validate_spec(spec: &EngineSpec, db: &PerfDatabase) -> Result<(), AicError> {
    #[derive(Default)]
    struct Curves<'a> {
        allreduce: Vec<(&'a KimiK31FusedAllReduceOp, &'a [Op], bool)>,
        moe: Vec<(&'a KimiK31FusedMoeOp, &'a [Op], bool)>,
    }

    fn visit<'a>(
        ops: &'a [Op],
        decode: bool,
        spec: &EngineSpec,
        db: &PerfDatabase,
        serial_group: &'a [Op],
        component_fallback: bool,
        curves: &mut Curves<'a>,
    ) -> Result<(), AicError> {
        for op in ops {
            let op = op.without_identity_wrappers();
            match op {
                Op::KimiK31FusedAllReduce(_) | Op::KimiK31FusedMoe(_)
                    if !decode || !qualified_deployment(spec, db) =>
                {
                    return Err(AicError::InvalidEngineConfig(
                        "Kimi graph calibration requires its native Kimi-K3.1-Pro GB300 TP8 decode deployment".into(),
                    ));
                }
                Op::KimiK31FusedAllReduce(ar) => {
                    ar.validate_database(db)?;
                    curves
                        .allreduce
                        .push((ar, serial_group, component_fallback));
                }
                Op::KimiK31FusedMoe(moe) => {
                    moe.validate_database(db)?;
                    curves.moe.push((moe, serial_group, component_fallback));
                }
                _ => {
                    let covers_primary = if let Op::Fallback(group) = op {
                        let covered = miss_path(group.fallback.iter()) == MissPath::Components;
                        if !covered && needs_component_fallback(&group.primary) {
                            return Err(AicError::InvalidEngineConfig(format!(
                                "Kimi graph fallback {} requires component operations for unmeasured shapes",
                                group.name
                            )));
                        }
                        covered
                    } else {
                        false
                    };
                    let preserves_shape = matches!(op, Op::Fallback(_) | Op::Overlap(_));
                    for (i, group) in op.child_groups().into_iter().enumerate() {
                        if group.is_empty() {
                            continue;
                        }
                        // Both sides of a nonempty overlap compete under max. A
                        // fallback arm executes conditionally. Neither can pay
                        // the finalize cost on behalf of a different serial arm.
                        let additive = match op {
                            Op::Overlap(g) => g.group_a.is_empty() || g.group_b.is_empty(),
                            Op::Fallback(g) => i == 0 && is_curve_primary(&g.primary),
                            _ => false,
                        };
                        let scope = if additive { serial_group } else { group };
                        // A missing primary can run this fallback. A missing
                        // alternate can only be caught by a further ancestor.
                        let covered = component_fallback || (i == 0 && covers_primary);
                        visit(
                            group,
                            decode && preserves_shape,
                            spec,
                            db,
                            scope,
                            covered,
                            curves,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
    let mut curves = Curves::default();
    let mut validate = |ops, decode| visit(ops, decode, spec, db, ops, false, &mut curves);
    validate(&spec.generation_ops, true)?;
    validate(&spec.context_ops, false)?;
    if let Some(vision) = &spec.vision {
        for ops in [
            &vision.patch_ops,
            &vision.transformer_ops,
            &vision.output_ops,
        ] {
            validate(ops, false)?;
        }
    }
    if curves.moe.is_empty() {
        return Ok(());
    }
    if let ([(ar, ar_group, ar_covered)], [(moe, moe_group, moe_covered)]) =
        (curves.allreduce.as_slice(), curves.moe.as_slice())
        && std::ptr::eq(*ar_group, *moe_group)
        && ar.scale_factor == moe.scale_factor
        && ar
            .cells
            .iter()
            .map(|r| (r.batch, r.past))
            .eq(moe.cells.iter().map(|r| (r.batch, r.past)))
    {
        if !ar_covered || !moe_covered {
            return Err(AicError::InvalidEngineConfig(
                "Kimi deferred-finalize pair requires component operations for unmeasured shapes of both curves".into(),
            ));
        }
        return Ok(());
    }
    Err(AicError::InvalidEngineConfig(
        "Kimi deferred-finalize MoE requires one serial all-reduce/MoE pair with matching scale and coordinates".into(),
    ))
}

fn qualified_deployment(spec: &EngineSpec, db: &PerfDatabase) -> bool {
    let engine = &spec.engine;
    let map = &engine.parallel;
    let quant = &engine.quantization;
    let extra = |key| engine.extra.get(key).map(String::as_str);
    engine.system_name == db.system
        && engine.backend.as_str() == db.backend
        && engine.backend_version.as_deref() == Some(db.version.as_str())
        && engine.database_mode == DatabaseMode::Silicon
        && matches!(engine.forward_model.as_deref(), None | Some("op_level"))
        && !engine.decoder_replay
        && engine.kv_block_size.is_none()
        && engine.moe_kernel_source.as_deref().unwrap_or("").is_empty()
        && map.tp_size == 8
        && map.pp_size == 1
        && map.moe_tp_size == Some(8)
        && [
            map.moe_ep_size,
            map.attention_dp_size,
            map.cp_size,
            map.dcp_size,
        ]
        .into_iter()
        .all(|size| size.unwrap_or(1) == 1)
        && quant.weight_dtype == Some(DataType::Bfloat16)
        && quant.activation_dtype == Some(DataType::Bfloat16)
        && quant.kv_cache_dtype == Some(DataType::Fp8)
        && quant.moe_dtype == Some(DataType::W4a8Mxfp4Mxfp8)
        && engine
            .speculative
            .as_ref()
            .and_then(|s| s.nextn)
            .unwrap_or(0)
            == 0
        && extra("attention_backend") == Some("flashmla")
        && extra("comm_quant_mode") == Some("half")
        && extra("enable_eplb").unwrap_or("false") == "false"
        && extra("moe_backend").unwrap_or("").is_empty()
        && extra("wideep_num_slots").unwrap_or("").is_empty()
        && spec.afd_plan.is_none()
        && qualified_model(&engine.model_name)
}

pub(super) fn validate_graph_database(
    scale_factor: f64,
    db: &PerfDatabase,
) -> Result<(), AicError> {
    if !scale_factor.is_finite() || scale_factor <= 0.0 {
        return Err(AicError::InvalidPerfData("invalid Kimi graph scale".into()));
    }
    if db.database_mode != DatabaseMode::Silicon
        || db.backend != "sglang"
        || db.system != "gb300"
        || db.system_spec.gpu.sm_version != Some(103)
        || db.system_spec.node.num_gpus_per_node != 4
        || db.system_spec.node.num_gpus_per_rack != Some(72)
        || !matches!(
            db.version.as_str(),
            "0.5.21" | "0.0.0.dev1+ge79de62d2.d20261104"
        )
    {
        return Err(AicError::InvalidEngineConfig(
            "Kimi calibration requires its GB300 NVL72 SGLang graph data view".into(),
        ));
    }
    Ok(())
}

pub(super) fn graph_decode(ctx: &RuntimeContext) -> bool {
    ctx.num_tokens == ctx.batch_size
        && ctx.beam_width == 1
        && ctx.prefix == 0
        && ctx.num_image_tokens == 0
        && ctx.gen_seq_imbalance_correction_scale == 1.0
}

pub(super) fn bracket<T>(
    cells: &[T],
    key: impl Fn(&T) -> (u32, u32),
    batch: u32,
    past: u32,
) -> Option<(&T, &T, f64)> {
    match cells.binary_search_by_key(&(batch, past), &key) {
        Ok(i) => Some((&cells[i], &cells[i], 0.0)),
        Err(i) => {
            let lo = cells.get(i.checked_sub(1)?)?;
            let hi = cells.get(i)?;
            if key(lo).0 != batch || key(hi).0 != batch {
                return None;
            }
            let w = f64::from(past - key(lo).1) / f64::from(key(hi).1 - key(lo).1);
            Some((lo, hi, w))
        }
    }
}

impl KimiK31FusedAllReduceOp {
    pub(crate) fn validate_database(&self, db: &PerfDatabase) -> Result<(), AicError> {
        validate_graph_database(self.scale_factor, db)?;
        validate_cells(&self.cells)
    }
    fn lookup(&self, batch: u32, past: u32) -> Option<(f64, Source)> {
        let (lo, hi, w) = bracket(&self.cells, |c| (c.batch, c.past), batch, past)?;
        Some((
            lo.exposed_ms * (1.0 - w) + hi.exposed_ms * w,
            if w == 0.0 {
                Source::Silicon
            } else {
                Source::Estimated
            },
        ))
    }

    pub fn query(
        &self,
        db: &PerfDatabase,
        ctx: &RuntimeContext,
    ) -> Result<PerformanceResult, AicError> {
        self.validate_database(db)?;
        if graph_decode(ctx)
            && let Some((cost, source)) = self.lookup(ctx.batch_size, ctx.s)
        {
            let latency = cost * self.scale_factor;
            if !latency.is_finite() {
                return Err(AicError::InvalidPerfData(
                    "nonfinite scaled Kimi all-reduce latency".into(),
                ));
            }
            return Ok(PerformanceResult::new(latency, source));
        }
        Err(AicError::InterpolationCoverage(format!(
            "{} has no supported decode curve at batch {}, length {}",
            self.name, ctx.batch_size, ctx.s
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolates_only_between_same_batch_observations() {
        let op: KimiK31FusedAllReduceOp = serde_json::from_str(r#"{"name":"ar","scale_factor":1,"cells":[{"batch":1,"past":2,"exposed_ms":0},{"batch":1,"past":6,"exposed_ms":8},{"batch":4,"past":6,"exposed_ms":1}]}"#).unwrap();
        assert_eq!(op.lookup(1, 2), Some((0.0, Source::Silicon)));
        assert_eq!(op.lookup(1, 3), Some((2.0, Source::Estimated)));
        for shape in [(1, 1), (1, 7), (2, 3), (4, 2), (4, 7)] {
            assert_eq!(op.lookup(shape.0, shape.1), None);
        }
        for invalid in [
            r#"[{"batch":0,"past":2,"exposed_ms":1}]"#,
            r#"[{"batch":1,"past":2,"exposed_ms":-2}]"#,
            r#"[{"batch":1,"past":4,"exposed_ms":2},{"batch":1,"past":4,"exposed_ms":2}]"#,
        ] {
            let json = format!(r#"{{"name":"ar","scale_factor":1,"cells":{invalid}}}"#);
            assert!(serde_json::from_str::<KimiK31FusedAllReduceOp>(&json).is_err());
        }
    }
}
