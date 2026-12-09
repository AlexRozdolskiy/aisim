// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sizing every model of a fleet and packing its workers onto GPUs.
//!
//! [`plan()`] applies admission to a list of models. Per model it sizes
//! each worker at every measured share and keeps the options a packer may
//! use, a lookup on the measured curve. Per GPU it places workers by first
//! fit under the compute test and the memory test, a two-dimensional
//! packing test.

use serde::{Deserialize, Serialize};

use super::api::{GpuOccupancy, GpuSpec, Resident, require_schema};
use super::curves::{CurveIdentity, ShareCurves, Workload};
use super::error::{AdmissionError, AdmissionResult};
use super::packing::{Demand, Gpus, LowerBound, Occupancy};
use super::share::Share;
use super::sizing::{Handoff, HandoffBasis, SizingInputs, WorkerKind, WorkerSizing};
use super::types::{ArrivalProcess, ItlPolicy, ReliabilityTarget, ShareReport, Sizing, Sla};

/// The `schema` of a [`PlanRequest`].
pub const PLAN_REQUEST_SCHEMA: &str = "aisim-colocation-plan-request/v1";
/// The `schema` of a [`PlanResponse`].
pub const PLAN_RESPONSE_SCHEMA: &str = "aisim-colocation-plan/v1";

/// The most workers one packing places. A request beyond it is refused: it
/// is far past any fleet this is meant for, and first fit is quadratic.
const MAX_WORKERS: u64 = 100_000;

/// How a model is deployed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Deployment {
    /// One engine performs prefill and decode.
    Aggregated,
    /// A prefill worker and a decode worker, each on its own share.
    Disaggregated,
}

/// How a request asks for a model to be deployed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeploymentMode {
    Aggregated,
    Disaggregated,
    /// Size the model both ways, report the memory of each, and pack
    /// the fleet twice: once with every such model aggregated and once with
    /// every such model disaggregated.
    Compare,
}

/// Which workers may share a GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolMode {
    /// Aggregated engines, prefill workers and decode workers each have
    /// their own GPUs.
    #[default]
    Separate,
    /// Every worker may share a GPU with every other.
    Shared,
}

/// A set of GPUs that is packed on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pool {
    /// The GPUs of aggregated engines, with [`PoolMode::Separate`].
    Aggregated,
    /// The GPUs of prefill workers, with [`PoolMode::Separate`].
    Prefill,
    /// The GPUs of decode workers, with [`PoolMode::Separate`].
    Decode,
    /// Every GPU, with [`PoolMode::Shared`].
    Shared,
}

impl PoolMode {
    /// The pools of the mode, in the order they are packed: a prefill
    /// worker's pool comes before its decode worker's.
    fn pools(self) -> &'static [Pool] {
        match self {
            Self::Separate => &[Pool::Aggregated, Pool::Prefill, Pool::Decode],
            Self::Shared => &[Pool::Shared],
        }
    }

    /// The pool a worker is packed in.
    fn pool_of(self, worker: WorkerKind) -> Pool {
        match (self, worker) {
            (Self::Shared, _) => Pool::Shared,
            (Self::Separate, WorkerKind::Aggregated) => Pool::Aggregated,
            (Self::Separate, WorkerKind::Prefill) => Pool::Prefill,
            (Self::Separate, WorkerKind::Decode) => Pool::Decode,
        }
    }
}

impl Pool {
    fn name(self) -> &'static str {
        match self {
            Self::Aggregated => "aggregated",
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Shared => "shared",
        }
    }
}

/// One model of a fleet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelRequest {
    /// A name that is unique in the request. It labels the model's workers
    /// in the response.
    pub name: String,
    /// How to deploy the model.
    pub deployment: DeploymentMode,
    /// How many independent copies to place; 1 when absent. Each copy
    /// has its own request stream and carries the full `sla.rate_rps`: the
    /// rate is not divided among the copies. A disaggregated copy is one
    /// prefill worker and one decode worker.
    #[serde(default = "one_replica")]
    pub replicas: u32,
    /// The measured curves, inline. A disaggregated model reads its prefill
    /// and its decode measurements from the same document.
    pub curves: ShareCurves,
    /// The SLA of one replica. `rate_rps` is the rate each replica
    /// serves. Both ceilings are required for every deployment: an
    /// aggregated engine reads both, and a disaggregated pair reads
    /// `ttft_max_s` for its prefill worker and `itl_max_s` for its decode
    /// worker.
    pub sla: Sla,
    /// How requests arrive.
    pub arrivals: ArrivalProcess,
    /// Required under Poisson arrivals and refused under deterministic
    /// ones.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reliability: Option<ReliabilityTarget>,
    /// How an aggregated engine's decode batch is sized for memory.
    #[serde(default)]
    pub sizing: Sizing,
    /// Which passes the inter-token ceiling bounds for an aggregated
    /// engine.
    #[serde(default)]
    pub itl_policy: ItlPolicy,
}

fn one_replica() -> u32 {
    1
}

/// A GPU that already holds workers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExistingGpu {
    /// A label for the caller. It is returned with the GPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The pool the GPU belongs to. It must be one the request's
    /// [`PoolMode`] has.
    pub pool: Pool,
    /// What the GPU already holds. They stay where they are.
    #[serde(default)]
    pub residents: Vec<Resident>,
}

/// Size a fleet of models and pack it onto GPUs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanRequest {
    /// Must be [`PLAN_REQUEST_SCHEMA`].
    pub schema: String,
    /// The GPU. Every GPU of the plan is the same.
    pub gpu: GpuSpec,
    /// Which workers may share a GPU.
    #[serde(default)]
    pub pools: PoolMode,
    /// GPUs that already hold workers, to pack next to. They are filled
    /// before a GPU is opened, in this order within each pool.
    #[serde(default)]
    pub existing_gpus: Vec<ExistingGpu>,
    /// The models to place.
    pub models: Vec<ModelRequest>,
}

/// The sizing of a fleet and its packing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanResponse {
    /// [`PLAN_RESPONSE_SCHEMA`].
    pub schema: String,
    /// The GPU, as the request gave it.
    pub gpu: GpuSpec,
    /// Which workers may share a GPU.
    pub pools: PoolMode,
    /// Every model's sizing, in the order of the request.
    pub models: Vec<ModelPlan>,
    /// One packing, or two when a model is in [`DeploymentMode::Compare`]:
    /// the fleet with those models aggregated, then with them
    /// disaggregated.
    pub packings: Vec<Packing>,
}

/// One model sized for the deployments its request asks for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelPlan {
    /// The model's name in the request.
    pub name: String,
    /// How the request asked for the model to be deployed.
    pub deployment: DeploymentMode,
    /// How many copies are placed.
    pub replicas: u32,
    /// Where the curves come from, as the request gave it.
    pub identity: CurveIdentity,
    /// The request shape the curves were measured for.
    pub workload: Workload,
    /// The aggregated engine, when the model is sized aggregated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aggregated: Option<WorkerSizing>,
    /// The prefill worker, when the model is sized disaggregated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill: Option<WorkerSizing>,
    /// The decode worker, when the model is sized disaggregated. Under
    /// deterministic arrivals there is one sizing, at the arrival rate.
    /// Under Poisson arrivals there is one per option of `prefill`, in the
    /// same order, each at the handoff rate of that prefill share; the
    /// first is for the smallest admissible prefill share.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub decode: Vec<WorkerSizing>,
    /// The memory of the two deployments, for
    /// [`DeploymentMode::Compare`] when both can be served.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison: Option<MemoryComparison>,
    /// For [`DeploymentMode::Compare`]: why there is no `comparison`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub comparison_unavailable: Option<String>,
    /// Measurements that are valid but physically surprising
    /// ([`ShareCurves::warnings`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub curve_warnings: Vec<String>,
}

/// The memory of one replica deployed each way, for the same model and SLA.
///
/// Each deployment is taken at the share its admission chooses: the
/// smallest admissible share of the aggregated engine, of the prefill
/// worker, and of the decode worker downstream of that prefill share. The
/// comparison is made before any placement.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryComparison {
    /// The aggregated engine's share.
    pub aggregated_share: Share,
    /// The prefill worker's share.
    pub prefill_share: Share,
    /// The decode worker's share.
    pub decode_share: Share,
    /// `K_agg = K_oh + b_agg γ (ISL + OSL)`, in bytes.
    pub aggregated_bytes: f64,
    /// `K_p = K_oh + b_p γ ISL`, in bytes.
    pub prefill_bytes: f64,
    /// `K_d = K_oh + b_d γ (ISL + OSL)`, in bytes.
    pub decode_bytes: f64,
    /// `K_disagg = K_p + K_d`, in bytes.
    pub disaggregated_bytes: f64,
    /// `K_disagg − K_agg`, in bytes, from the two totals.
    pub difference_bytes: f64,
    /// `b_p` of the aggregated engine: requests in prefill.
    pub aggregated_prefill_batch: u32,
    /// `b_d^agg`: the aggregated engine's decode batch as sized for memory.
    pub aggregated_decode_batch: u32,
    /// `b_d^disagg`: the decode worker's batch.
    pub disaggregated_decode_batch: u32,
    /// The fixed overhead aggregation saves: the overheads of the two workers less the engine's. It is `K_oh` when
    /// the overhead is the same at the three shares.
    pub saved_fixed_overhead_bytes: f64,
    /// The KV memory aggregation adds:
    /// `γ (ISL + OSL) (b_d^agg − b_d^disagg) + b_p γ OSL`. The first term is
    /// the larger decode batch of an aggregated engine, whose decode passes
    /// share the engine with prefill; the second is the decode
    /// growth reserved for the requests in prefill, which a prefill worker
    /// never holds. It equals `saved_fixed_overhead_bytes − difference_bytes`
    /// whenever both deployments prefill one request at a time, which every
    /// admissible share does.
    pub extra_kv_bytes: f64,
    /// Whether the aggregated engine reserves less memory than the pair:
    /// `difference_bytes > 0`, which holds exactly when the fixed overhead
    /// aggregation saves exceeds the KV memory it adds.
    pub aggregation_needs_less_memory: bool,
}

/// One packing of the fleet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Packing {
    /// How the models in [`DeploymentMode::Compare`] are deployed in this
    /// packing. Absent when the request has none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compare_models_as: Option<Deployment>,
    /// Whether every model was placed.
    pub all_placed: bool,
    /// GPUs that hold at least one worker or resident, over all pools.
    pub gpu_count: u64,
    /// GPUs opened beyond the request's existing ones, over all pools.
    pub new_gpu_count: u64,
    /// The sum of the pools' lower bounds: no packing of the placed workers
    /// uses fewer GPUs.
    pub gpu_count_lower_bound: u64,
    /// The pools that hold a GPU, in the order aggregated, prefill, decode,
    /// or the one shared pool.
    pub pools: Vec<PoolPacking>,
    /// The models that were not placed, in the order of the request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unplaced: Vec<UnplacedModel>,
}

/// The GPUs of one pool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoolPacking {
    /// Which pool.
    pub pool: Pool,
    /// GPUs of the pool that hold at least one worker or resident.
    pub gpu_count: u64,
    /// GPUs opened beyond the pool's existing ones.
    pub new_gpu_count: u64,
    /// `max(compute_lower_bound, memory_lower_bound)`.
    pub gpu_count_lower_bound: u64,
    /// `⌈Σ ϕ⌉` over the residents and each worker's smallest share.
    pub compute_lower_bound: u64,
    /// `⌈Σ K / µ⌉` over the residents and each worker's smallest memory.
    pub memory_lower_bound: u64,
    /// The existing GPUs in the order of the request, then the GPUs that
    /// were opened, in the order they were opened.
    pub gpus: Vec<GpuPacking>,
}

/// One GPU and what it holds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuPacking {
    /// The GPU's position in its pool, from zero.
    pub index: u64,
    /// The label of an existing GPU, when the request gave one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Whether the request listed this GPU.
    pub existing: bool,
    /// What the residents and the placed workers take together.
    pub occupancy: GpuOccupancy,
    /// The residents the request listed for this GPU.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub residents: Vec<Resident>,
    /// The workers placed here, in the order they were placed.
    pub workers: Vec<PlacedWorker>,
}

/// One worker on a GPU.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlacedWorker {
    /// The model's name in the request.
    pub model: String,
    /// Which copy of the model, from zero.
    pub replica: u32,
    /// Which worker of the model.
    pub worker: WorkerKind,
    /// The share the worker was placed with. Its report in the model's
    /// sizing holds what to configure there.
    pub share: Share,
    /// The memory the worker reserves at that share, in bytes.
    pub memory_bytes: f64,
    /// Whether the worker was placed above its smallest admissible share.
    /// The packer does that only where memory blocks the smaller shares: on
    /// every GPU they would fit by compute, or for the decode
    /// worker downstream of a prefill worker.
    pub moved_up_curve: bool,
    /// For a decode worker: the handoff rate it was sized for, in requests
    /// per second.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff_rate_rps: Option<f64>,
}

/// A model that was not placed, and what blocks it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnplacedModel {
    /// The model's name in the request.
    pub model: String,
    /// The deployment that was attempted.
    pub deployment: Deployment,
    /// The worker that cannot be placed.
    pub worker: WorkerKind,
    /// What blocks it, by a stable name: the `verdict.blocking_check` of
    /// the worker's largest measured share when no share meets the SLA,
    /// or `gpu_memory_bytes` when every admissible share needs more memory
    /// than a GPU has.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocking_check: Option<String>,
    /// Why, with the figures.
    pub reason: String,
}

/// Size every model of a fleet and pack every worker onto GPUs.
///
/// A model that cannot be placed is not an error: the packing lists it in
/// `unplaced` with what blocks it, `all_placed` is false, and the other
/// models are packed. An error is a request that cannot be read.
///
/// A model is deployed whole or not at all: if one of its workers has no
/// admissible share, or needs more memory at every admissible share than
/// an empty GPU has, none of its workers is placed.
///
/// Each pool is packed by first fit decreasing: workers in descending order
/// of their smallest share, ties broken by larger memory, then by the
/// model's position in the request, the replica and the worker kind, so the
/// same request always gives the same placement. A worker goes to the first
/// GPU that passes both tests, and is moved up its curve only where memory
/// blocks its smallest share on every GPU. Existing GPUs come
/// first, with their residents counted in both tests.
///
/// Under Poisson arrivals a decode worker is placed after its prefill
/// worker, with the options sized for the share that worker took.
/// When the two share a pool and the decode worker comes first in the
/// order, its prefill worker is placed just before it.
pub fn plan(request: &PlanRequest) -> AdmissionResult<PlanResponse> {
    require_schema("plan", PLAN_REQUEST_SCHEMA, &request.schema)?;
    let capacity_bytes = request.gpu.capacity_bytes()?;
    validate_models(&request.models)?;
    let residents = existing_residents(request, capacity_bytes)?;

    let mut models = Vec::with_capacity(request.models.len());
    let mut sized = Vec::with_capacity(request.models.len());
    for model in &request.models {
        let (plan, model_sized) = size_model(model, &request.gpu, capacity_bytes)?;
        models.push(plan);
        sized.push(model_sized);
    }

    let comparing = request
        .models
        .iter()
        .any(|model| model.deployment == DeploymentMode::Compare);
    let compare_as: &[Option<Deployment>] = if comparing {
        &[
            Some(Deployment::Aggregated),
            Some(Deployment::Disaggregated),
        ]
    } else {
        &[None]
    };
    let packings = compare_as
        .iter()
        .map(|&compare_models_as| {
            pack(
                request,
                &sized,
                &residents,
                capacity_bytes,
                compare_models_as,
            )
        })
        .collect::<AdmissionResult<_>>()?;

    Ok(PlanResponse {
        schema: PLAN_RESPONSE_SCHEMA.to_owned(),
        gpu: request.gpu,
        pools: request.pools,
        models,
        packings,
    })
}

fn invalid(message: impl Into<String>) -> AdmissionError {
    AdmissionError::InvalidInput(message.into())
}

fn validate_models(models: &[ModelRequest]) -> AdmissionResult<()> {
    if models.is_empty() {
        return Err(invalid("models must list at least one model"));
    }
    for (index, model) in models.iter().enumerate() {
        if model.name.trim().is_empty() {
            return Err(invalid(format!("models[{index}].name must not be empty")));
        }
        if models[..index]
            .iter()
            .any(|earlier| earlier.name == model.name)
        {
            return Err(invalid(format!(
                "models[{index}].name \"{}\" is used by an earlier model; names label the \
                 placed workers and must be unique",
                model.name
            )));
        }
        if model.replicas == 0 {
            return Err(invalid(format!(
                "models[{index}] (\"{}\"): replicas must be at least 1",
                model.name
            )));
        }
    }
    // Two workers per replica at most.
    let workers: u64 = models
        .iter()
        .map(|model| 2 * u64::from(model.replicas))
        .sum();
    if workers > MAX_WORKERS {
        return Err(invalid(format!(
            "the request asks for up to {workers} workers; at most {MAX_WORKERS} are packed"
        )));
    }
    Ok(())
}

/// The residents of each existing GPU, in the order of the request, after
/// checking the GPU against the pool mode and the two per-GPU tests.
fn existing_residents(
    request: &PlanRequest,
    capacity_bytes: u64,
) -> AdmissionResult<Vec<Vec<Demand>>> {
    let mut existing = Vec::with_capacity(request.existing_gpus.len());
    for (index, gpu) in request.existing_gpus.iter().enumerate() {
        let scope = match &gpu.name {
            Some(name) => format!("existing_gpus[{index}] (\"{name}\")"),
            None => format!("existing_gpus[{index}]"),
        };
        if !request.pools.pools().contains(&gpu.pool) {
            let (mode, usable) = match request.pools {
                PoolMode::Separate => ("separate", "\"aggregated\", \"prefill\" or \"decode\""),
                PoolMode::Shared => ("shared", "\"shared\""),
            };
            return Err(invalid(format!(
                "{scope}: pool \"{}\" does not exist with pools \"{mode}\"; use {usable}",
                gpu.pool.name(),
            )));
        }
        let residents = gpu
            .residents
            .iter()
            .enumerate()
            .map(|(position, resident)| {
                Demand::new(
                    resident.share.per_mille(),
                    resident.memory_bytes,
                    &format!("{scope}: residents[{position}].memory_bytes"),
                )
            })
            .collect::<AdmissionResult<Vec<_>>>()?;
        let occupancy = Occupancy::of(residents.iter().copied());
        if !occupancy.compute_fits() {
            return Err(invalid(format!(
                "{scope}: its residents take {} per mille of the SMs, more than one GPU has",
                occupancy.per_mille
            )));
        }
        if !occupancy.memory_fits(capacity_bytes) {
            return Err(invalid(format!(
                "{scope}: its residents take {} bytes, more than gpu.hbm_bytes = \
                 {capacity_bytes}",
                occupancy.bytes
            )));
        }
        existing.push(residents);
    }
    Ok(existing)
}

/// A worker option with its footprint in the units of the per-GPU tests.
#[derive(Clone, Debug)]
struct Choice {
    share: Share,
    memory_bytes: f64,
    demand: Demand,
    /// The option's position among the worker's options: above zero, the
    /// worker has an admissible share smaller than this one.
    index: usize,
    /// For a decode worker: the handoff rate it was sized for.
    handoff_rate_rps: Option<f64>,
}

/// One worker of a replica and the options it may be placed with.
#[derive(Clone, Debug)]
struct WorkerChoices {
    kind: WorkerKind,
    /// One list of options, or, for a decode worker that follows its
    /// prefill worker, one list per option of that prefill worker, in the
    /// same order.
    by_prefill: Vec<Vec<Choice>>,
    /// Whether the worker follows its prefill worker: a decode worker
    /// downstream of a queueing prefill.
    follows_prefill: bool,
}

/// Why a model cannot be deployed one way.
#[derive(Clone, Debug)]
struct Blocked {
    worker: WorkerKind,
    check: Option<String>,
    reason: String,
}

/// The workers of one replica deployed one way, or what blocks it.
type Replica = Result<Vec<WorkerChoices>, Blocked>;

/// What a packer may place for one model. An entry is absent when the
/// request did not ask for that deployment.
struct SizedModel {
    aggregated: Option<Replica>,
    disaggregated: Option<Replica>,
}

/// Size one model for the deployments its request asks for.
fn size_model(
    model: &ModelRequest,
    gpu: &GpuSpec,
    capacity_bytes: u64,
) -> AdmissionResult<(ModelPlan, SizedModel)> {
    let inputs = SizingInputs {
        curves: &model.curves,
        sla: &model.sla,
        arrivals: model.arrivals,
        reliability: model.reliability.as_ref(),
        sizing: model.sizing,
        itl_policy: model.itl_policy,
        sm_count: gpu.sm_count,
    };
    let in_model = |error: AdmissionError| error.scoped(format_args!("model \"{}\"", model.name));
    let (as_aggregated, as_disaggregated) = match model.deployment {
        DeploymentMode::Aggregated => (true, false),
        DeploymentMode::Disaggregated => (false, true),
        DeploymentMode::Compare => (true, true),
    };
    if as_disaggregated {
        // A pair reads both ceilings. The decode worker is not sized when
        // no prefill share is admissible, so its ceiling is required here.
        for ceiling in [
            model.sla.required_ttft_max_s("a disaggregated deployment"),
            model.sla.required_itl_max_s("a disaggregated deployment"),
        ] {
            ceiling.map_err(in_model)?;
        }
    }

    let aggregated = as_aggregated
        .then(|| inputs.aggregated())
        .transpose()
        .map_err(in_model)?;
    let coupled = model.arrivals == ArrivalProcess::Poisson;
    let (prefill, decode) = if as_disaggregated {
        let prefill = inputs.prefill().map_err(in_model)?;
        // Under Poisson arrivals decode is sized for the handoff rate of
        // each prefill option, in the same order.
        let handoffs = if coupled {
            prefill
                .options
                .iter()
                .map(|&share| inputs.handoff_from_prefill_share(share))
                .collect::<AdmissionResult<Vec<_>>>()
                .map_err(in_model)?
        } else {
            vec![Handoff {
                rate_rps: model.sla.rate_rps,
                basis: HandoffBasis::ArrivalRate,
                prefill_share: None,
            }]
        };
        let decode = handoffs
            .into_iter()
            .map(|handoff| inputs.decode(handoff))
            .collect::<AdmissionResult<_>>()
            .map_err(in_model)?;
        (Some(prefill), decode)
    } else {
        (None, Vec::new())
    };

    let sized = SizedModel {
        aggregated: aggregated
            .as_ref()
            .map(|sizing| -> AdmissionResult<Replica> {
                Ok(choices(sizing, capacity_bytes)?.map(|choices| {
                    vec![WorkerChoices {
                        kind: WorkerKind::Aggregated,
                        by_prefill: vec![choices],
                        follows_prefill: false,
                    }]
                }))
            })
            .transpose()?,
        disaggregated: prefill
            .as_ref()
            .map(|prefill| pair_choices(prefill, &decode, coupled, capacity_bytes))
            .transpose()?,
    };
    let (comparison, comparison_unavailable) = match (&aggregated, &prefill) {
        (Some(aggregated), Some(prefill)) if model.deployment == DeploymentMode::Compare => {
            match compare_memory(&model.curves, aggregated, prefill, decode.first()) {
                Ok(comparison) => (Some(comparison), None),
                Err(reason) => (None, Some(reason)),
            }
        }
        _ => (None, None),
    };
    let plan = ModelPlan {
        name: model.name.clone(),
        deployment: model.deployment,
        replicas: model.replicas,
        identity: model.curves.identity().clone(),
        workload: model.curves.workload(),
        aggregated,
        prefill,
        decode,
        comparison,
        comparison_unavailable,
        curve_warnings: model.curves.warnings(),
    };
    Ok((plan, sized))
}

/// The options of one worker that an empty GPU can hold, or what blocks
/// the worker.
fn choices(
    sizing: &WorkerSizing,
    capacity_bytes: u64,
) -> AdmissionResult<Result<Vec<Choice>, Blocked>> {
    let options: Vec<(Share, f64)> = sizing.options_with_memory().collect();
    let Some(&(least_share, least_bytes)) = options
        .iter()
        .min_by(|(_, left), (_, right)| left.total_cmp(right))
    else {
        return Ok(Err(Blocked {
            worker: sizing.worker,
            check: sizing.blocking_check.clone(),
            reason: sizing
                .blocking_reason
                .clone()
                .unwrap_or_else(|| "no measured share is admissible".to_owned()),
        }));
    };
    let mut choices = Vec::with_capacity(options.len());
    for (index, &(share, memory_bytes)) in options.iter().enumerate() {
        let demand = Demand::new(share.per_mille(), memory_bytes, "a worker's memory")?;
        if demand.bytes <= capacity_bytes {
            choices.push(Choice {
                share,
                memory_bytes,
                demand,
                index,
                handoff_rate_rps: sizing.handoff.map(|handoff| handoff.rate_rps),
            });
        }
    }
    if choices.is_empty() {
        return Ok(Err(Blocked {
            worker: sizing.worker,
            check: Some("gpu_memory_bytes".to_owned()),
            reason: format!(
                "every admissible share needs more memory than one GPU has: the least is {} \
                 bytes at share {least_share}, and gpu.hbm_bytes is {capacity_bytes}",
                least_bytes
            ),
        }));
    }
    Ok(Ok(choices))
}

/// The workers of a disaggregated replica, or what blocks it.
///
/// When `coupled` (Poisson arrivals), `decode` holds one sizing per prefill
/// option and a prefill option is kept only when the decode worker
/// downstream of it has an option. Otherwise its one sizing goes with
/// every prefill option.
fn pair_choices(
    prefill: &WorkerSizing,
    decode: &[WorkerSizing],
    coupled: bool,
    capacity_bytes: u64,
) -> AdmissionResult<Replica> {
    let prefill_choices = match choices(prefill, capacity_bytes)? {
        Ok(choices) => choices,
        Err(blocked) => return Ok(Err(blocked)),
    };
    let mut usable_prefill = Vec::new();
    let mut by_prefill = Vec::new();
    let mut first_blocked = None;
    for choice in prefill_choices {
        let Some(sizing) = decode.get(if coupled { choice.index } else { 0 }) else {
            return Err(AdmissionError::Numerical(format!(
                "the decode worker was not sized for prefill share {}",
                choice.share
            )));
        };
        match choices(sizing, capacity_bytes)? {
            Ok(choices) => {
                usable_prefill.push(choice);
                by_prefill.push(choices);
            }
            Err(blocked) if !coupled => return Ok(Err(blocked)),
            Err(blocked) => {
                first_blocked.get_or_insert(Blocked {
                    reason: format!(
                        "downstream of prefill share {} (handoff rate {} requests/s): {}",
                        choice.share,
                        sizing.handoff.map_or(f64::NAN, |handoff| handoff.rate_rps),
                        blocked.reason
                    ),
                    ..blocked
                });
            }
        }
    }
    if !coupled {
        by_prefill.truncate(1);
    }
    Ok(match first_blocked {
        Some(blocked) if usable_prefill.is_empty() => Err(blocked),
        _ => Ok(vec![
            WorkerChoices {
                kind: WorkerKind::Prefill,
                by_prefill: vec![usable_prefill],
                follows_prefill: false,
            },
            WorkerChoices {
                kind: WorkerKind::Decode,
                by_prefill,
                follows_prefill: coupled,
            },
        ]),
    })
}

/// The memory of the two deployments at the shares their admission
/// chooses, or why one of them has none.
fn compare_memory(
    curves: &ShareCurves,
    aggregated: &WorkerSizing,
    prefill: &WorkerSizing,
    decode: Option<&WorkerSizing>,
) -> Result<MemoryComparison, String> {
    fn chosen(sizing: &WorkerSizing) -> Option<&ShareReport> {
        let share = *sizing.options.first()?;
        sizing.shares.iter().find(|report| report.share == share)
    }
    let missing = |worker: &str, sizing: Option<&WorkerSizing>| {
        format!(
            "the {worker} has no admissible share: {}",
            sizing
                .and_then(|sizing| sizing.blocking_reason.as_deref())
                .unwrap_or("it was not sized")
        )
    };
    let Some(engine) = chosen(aggregated) else {
        return Err(missing("aggregated engine", Some(aggregated)));
    };
    let Some(prefill_worker) = chosen(prefill) else {
        return Err(missing("prefill worker", Some(prefill)));
    };
    let Some(decode_worker) = decode.and_then(chosen) else {
        return Err(missing("decode worker", decode));
    };
    let unsized_worker = || "an admissible share reports no memory".to_owned();
    let prefill_batch = engine.prefill_batch.ok_or_else(unsized_worker)?;
    let memory = engine.memory.ok_or_else(unsized_worker)?;
    let aggregated_decode_batch = engine.decode_batch.ok_or_else(unsized_worker)?;
    let prefill_bytes = prefill_worker
        .memory
        .ok_or_else(unsized_worker)?
        .total_bytes;
    let decode_bytes = decode_worker.memory.ok_or_else(unsized_worker)?.total_bytes;
    let decode_batch = decode_worker.decode_batch.ok_or_else(unsized_worker)?;
    let overhead_at = |share: Share| {
        curves
            .get(share)
            .map(|curve| curve.fixed_overhead_bytes())
            .ok_or_else(unsized_worker)
    };

    let workload = curves.workload();
    let tokens_at_peak = f64::from(workload.isl) + f64::from(workload.osl);
    let kv_bytes_per_token = curves.kv_bytes_per_token();
    let extra_kv_bytes = kv_bytes_per_token
        * tokens_at_peak
        * (f64::from(aggregated_decode_batch) - f64::from(decode_batch))
        + f64::from(prefill_batch) * kv_bytes_per_token * f64::from(workload.osl);
    let disaggregated_bytes = prefill_bytes + decode_bytes;
    let difference_bytes = disaggregated_bytes - memory.total_bytes;
    Ok(MemoryComparison {
        aggregated_share: engine.share,
        prefill_share: prefill_worker.share,
        decode_share: decode_worker.share,
        aggregated_bytes: memory.total_bytes,
        prefill_bytes,
        decode_bytes,
        disaggregated_bytes,
        difference_bytes,
        aggregated_prefill_batch: prefill_batch,
        aggregated_decode_batch,
        disaggregated_decode_batch: decode_batch,
        saved_fixed_overhead_bytes: overhead_at(prefill_worker.share)?
            + overhead_at(decode_worker.share)?
            - memory.fixed_overhead_bytes,
        extra_kv_bytes,
        aggregation_needs_less_memory: difference_bytes > 0.0,
    })
}

/// One worker to place.
struct Worker<'a> {
    model: usize,
    replica: u32,
    choices: &'a WorkerChoices,
    /// The index of the prefill worker this worker follows.
    prefill: Option<usize>,
}

impl<'a> Worker<'a> {
    /// The options the worker has now: a decode worker that follows its
    /// prefill worker reads the list for the option that worker was placed
    /// with, or for the smallest prefill share while that is still open.
    fn options(&self, placed_options: &[Option<usize>]) -> &'a [Choice] {
        let list = self
            .prefill
            .and_then(|prefill| placed_options[prefill])
            .unwrap_or(0);
        self.choices.by_prefill.get(list).map_or(&[], Vec::as_slice)
    }

    /// The smallest share and the smallest memory the worker can be placed
    /// with, over every option it may end up with.
    fn smallest_demand(&self) -> Demand {
        let demands = || {
            self.choices
                .by_prefill
                .iter()
                .flatten()
                .map(|choice| choice.demand)
        };
        Demand {
            per_mille: demands()
                .map(|demand| demand.per_mille)
                .min()
                .unwrap_or(u16::MAX),
            bytes: demands()
                .map(|demand| demand.bytes)
                .min()
                .unwrap_or(u64::MAX),
        }
    }
}

/// Pack the fleet once, with the models in [`DeploymentMode::Compare`]
/// deployed as `compare_models_as`.
fn pack(
    request: &PlanRequest,
    sized: &[SizedModel],
    residents: &[Vec<Demand>],
    capacity_bytes: u64,
    compare_models_as: Option<Deployment>,
) -> AdmissionResult<Packing> {
    let mut workers = Vec::new();
    let mut unplaced = Vec::new();
    for (index, (model, sized)) in request.models.iter().zip(sized).enumerate() {
        let deployment = match (model.deployment, compare_models_as) {
            (DeploymentMode::Aggregated, _) => Deployment::Aggregated,
            (DeploymentMode::Disaggregated, _) => Deployment::Disaggregated,
            (DeploymentMode::Compare, Some(deployment)) => deployment,
            // `plan` packs once per deployment when a model compares.
            (DeploymentMode::Compare, None) => Deployment::Aggregated,
        };
        let replica = match deployment {
            Deployment::Aggregated => &sized.aggregated,
            Deployment::Disaggregated => &sized.disaggregated,
        };
        match replica {
            Some(Ok(choices)) => {
                for replica in 0..model.replicas {
                    // A replica's prefill worker comes before its decode
                    // worker.
                    let first = workers.len();
                    workers.extend(choices.iter().map(|choices| Worker {
                        model: index,
                        replica,
                        choices,
                        prefill: choices.follows_prefill.then_some(first),
                    }));
                }
            }
            Some(Err(blocked)) => unplaced.push(UnplacedModel {
                model: model.name.clone(),
                deployment,
                worker: blocked.worker,
                blocking_check: blocked.check.clone(),
                reason: blocked.reason.clone(),
            }),
            None => {}
        }
    }

    // The option each worker was placed with.
    let mut placed_options: Vec<Option<usize>> = vec![None; workers.len()];
    let mut pools = Vec::new();
    for &pool in request.pools.pools() {
        let existing: Vec<(&ExistingGpu, &[Demand])> = request
            .existing_gpus
            .iter()
            .zip(residents.iter().map(Vec::as_slice))
            .filter(|(gpu, _)| gpu.pool == pool)
            .collect();
        let mut gpus = Gpus::new(
            capacity_bytes,
            existing
                .iter()
                .map(|(_, residents)| Occupancy::of(residents.iter().copied())),
        );
        let mut order: Vec<usize> = (0..workers.len())
            .filter(|&index| request.pools.pool_of(workers[index].choices.kind) == pool)
            .collect();
        order.sort_by_key(|&index| {
            let worker = &workers[index];
            let smallest = worker
                .options(&placed_options)
                .first()
                .map_or((0, 0), |choice| {
                    (choice.demand.per_mille, choice.demand.bytes)
                });
            (
                std::cmp::Reverse(smallest),
                worker.model,
                worker.replica,
                worker.choices.kind,
            )
        });
        let mut placed = Vec::new();
        for index in order {
            // A prefill worker's pool is packed before its decode worker's,
            // so a prefill worker placed here is in this pool.
            for index in workers[index].prefill.into_iter().chain([index]) {
                if placed_options[index].is_some() {
                    continue;
                }
                let worker = &workers[index];
                let options = worker.options(&placed_options);
                let demands: Vec<Demand> = options.iter().map(|choice| choice.demand).collect();
                // Every option kept for a worker fits an empty GPU.
                let placement = gpus.place(&demands).ok_or_else(|| {
                    AdmissionError::Numerical(format!(
                        "model \"{}\" replica {}: no option of its {:?} worker fits an empty GPU",
                        request.models[worker.model].name, worker.replica, worker.choices.kind
                    ))
                })?;
                placed_options[index] = Some(placement.option);
                placed.push((worker, &options[placement.option], placement.gpu));
            }
        }
        if !gpus.occupancy().is_empty() {
            pools.push(pool_packing(
                request,
                capacity_bytes,
                pool,
                &existing,
                gpus.occupancy(),
                &placed,
            ));
        }
    }

    Ok(Packing {
        compare_models_as,
        all_placed: unplaced.is_empty(),
        gpu_count: pools.iter().map(|pool| pool.gpu_count).sum(),
        new_gpu_count: pools.iter().map(|pool| pool.new_gpu_count).sum(),
        gpu_count_lower_bound: pools.iter().map(|pool| pool.gpu_count_lower_bound).sum(),
        pools,
        unplaced,
    })
}

/// Report one packed pool: its existing GPUs with their residents, the
/// occupancy of every GPU, and each placed worker with its option and GPU,
/// in the order they were placed.
fn pool_packing(
    request: &PlanRequest,
    capacity_bytes: u64,
    pool: Pool,
    existing: &[(&ExistingGpu, &[Demand])],
    occupancy: &[Occupancy],
    placed: &[(&Worker<'_>, &Choice, usize)],
) -> PoolPacking {
    let mut gpus: Vec<GpuPacking> = occupancy
        .iter()
        .enumerate()
        .map(|(index, &occupancy)| {
            let existing = existing.get(index).map(|&(gpu, _)| gpu);
            GpuPacking {
                index: index as u64,
                name: existing.and_then(|gpu| gpu.name.clone()),
                existing: existing.is_some(),
                occupancy: GpuOccupancy::new(occupancy, capacity_bytes),
                residents: existing.map_or_else(Vec::new, |gpu| gpu.residents.clone()),
                workers: Vec::new(),
            }
        })
        .collect();
    for &(worker, choice, gpu) in placed {
        let Some(gpu) = gpus.get_mut(gpu) else {
            continue;
        };
        gpu.workers.push(PlacedWorker {
            model: request.models[worker.model].name.clone(),
            replica: worker.replica,
            worker: worker.choices.kind,
            share: choice.share,
            memory_bytes: choice.memory_bytes,
            moved_up_curve: choice.index > 0,
            handoff_rate_rps: choice.handoff_rate_rps,
        });
    }

    let bound = LowerBound::of(
        capacity_bytes,
        existing
            .iter()
            .flat_map(|(_, residents)| residents.iter().copied())
            .chain(placed.iter().map(|(worker, _, _)| worker.smallest_demand())),
    );
    PoolPacking {
        pool,
        gpu_count: gpus
            .iter()
            .filter(|gpu| !gpu.workers.is_empty() || !gpu.residents.is_empty())
            .count() as u64,
        new_gpu_count: gpus.iter().filter(|gpu| !gpu.existing).count() as u64,
        gpu_count_lower_bound: bound.gpus(),
        compute_lower_bound: bound.compute,
        memory_lower_bound: bound.memory,
        gpus,
    }
}

#[cfg(test)]
mod tests {
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};
    use serde_json::{Value, json};

    use super::super::api::plan_json;
    use super::super::curves::ShareCurveEntry;
    use super::super::test_support::*;
    use super::*;

    /// The GPU the Qwen3-4B-sized model is packed on has 96 GiB.
    const GPU_96_GIB: GpuSpec = GpuSpec {
        hbm_bytes: 96.0 * GIB,
        sm_count: None,
    };

    fn model(
        name: &str,
        deployment: DeploymentMode,
        curves: ShareCurves,
        sla: Sla,
    ) -> ModelRequest {
        ModelRequest {
            name: name.to_owned(),
            deployment,
            replicas: 1,
            curves,
            sla,
            arrivals: ArrivalProcess::Deterministic,
            reliability: None,
            sizing: Sizing::default(),
            itl_policy: ItlPolicy::default(),
        }
    }

    /// The model under Poisson arrivals with the target τ_min = 1 h.
    fn queueing(model: ModelRequest) -> ModelRequest {
        ModelRequest {
            arrivals: ArrivalProcess::Poisson,
            reliability: Some(one_hour()),
            ..model
        }
    }

    /// The Qwen3-4B-sized model, measured at `shares` only, as an aggregated
    /// engine under Poisson arrivals. Where share 0.20 is measured it is the
    /// engine's only option, with 9,269,411,840 bytes.
    fn qwen3_4b_model(name: &str, shares: &[f64]) -> ModelRequest {
        queueing(model(
            name,
            DeploymentMode::Aggregated,
            qwen3_4b_curves(shares),
            qwen3_4b_sla(),
        ))
    }

    /// The round model, disaggregated, at R = 10 requests/s under
    /// deterministic arrivals: a prefill worker of 10.9 GB at share 0.2 and
    /// a decode worker of 60 GB at share 0.2 or 30 GB at share 0.4 (see
    /// `trade_off_curves`).
    fn round_model(name: &str, replicas: u32) -> ModelRequest {
        ModelRequest {
            replicas,
            ..model(
                name,
                DeploymentMode::Disaggregated,
                trade_off_curves(),
                trade_off_sla(),
            )
        }
    }

    /// An aggregated engine measured at one share, which it is admissible
    /// at, so the share it is placed with is `phi`.
    ///
    /// By hand at R = 0.1 requests/s: T_p,max = 0.5 s ≤ 10 s; T_decode =
    /// 9.5 s; ν = 9.5 / 0.02 + 1 = 476; n_c = 256 / 476 < 1, so b_d = 1 and
    /// b_agg = 2; u_p + u_d = 0.05 + 0.1 × 256 × 0.02 = 0.562 ≤ 1. Memory is
    /// `fixed_overhead_bytes` + 2 × 147456 × 2304 = + 679,477,248 bytes.
    fn single_share_engine(name: &str, phi: f64, fixed_overhead_bytes: f64) -> ModelRequest {
        let curves = curves(
            qwen3_4b_curves(&[0.20]).workload(),
            QWEN3_4B_GAMMA,
            vec![ShareCurveEntry {
                phi,
                fixed_overhead_bytes,
                prefill_chunk_s: None,
                batch: vec![1],
                mixed_s: Some(vec![0.5]),
                decode_gpu_s: Some(vec![0.02]),
                decode_real_s: Some(vec![0.02]),
            }],
        );
        model(name, DeploymentMode::Aggregated, curves, qwen3_4b_sla())
    }

    fn request(gpu: GpuSpec, models: Vec<ModelRequest>) -> PlanRequest {
        PlanRequest {
            schema: PLAN_REQUEST_SCHEMA.to_owned(),
            gpu,
            pools: PoolMode::Separate,
            existing_gpus: Vec::new(),
            models,
        }
    }

    fn existing(name: &str, pool: Pool, residents: &[(f64, f64)]) -> ExistingGpu {
        ExistingGpu {
            name: Some(name.to_owned()),
            pool,
            residents: residents
                .iter()
                .map(|&(phi, gigabytes)| Resident {
                    share: share(phi),
                    memory_bytes: gigabytes * GB,
                })
                .collect(),
        }
    }

    /// The packing of a request without a model to compare.
    fn only_packing(response: &PlanResponse) -> &Packing {
        let [packing] = response.packings.as_slice() else {
            panic!("one packing, found {}", response.packings.len());
        };
        assert_eq!(packing.compare_models_as, None);
        packing
    }

    fn pool(packing: &Packing, pool: Pool) -> &PoolPacking {
        packing
            .pools
            .iter()
            .find(|packed| packed.pool == pool)
            .unwrap_or_else(|| panic!("no {pool:?} pool in {:?}", packing.pools))
    }

    /// `(model, replica, worker, per mille)` of each worker on a GPU, in
    /// the order they were placed.
    fn placed(gpu: &GpuPacking) -> Vec<(&str, u32, WorkerKind, u16)> {
        gpu.workers
            .iter()
            .map(|worker| {
                (
                    worker.model.as_str(),
                    worker.replica,
                    worker.worker,
                    worker.share.per_mille(),
                )
            })
            .collect()
    }

    /// The report of the share a worker was placed with, in its model's
    /// sizing: for a decode worker, the sizing for its handoff rate.
    fn report<'a>(response: &'a PlanResponse, worker: &PlacedWorker) -> &'a ShareReport {
        let sized = response
            .models
            .iter()
            .find(|model| model.name == worker.model)
            .unwrap();
        let sizings: Vec<&WorkerSizing> = match worker.worker {
            WorkerKind::Aggregated => sized.aggregated.iter().collect(),
            WorkerKind::Prefill => sized.prefill.iter().collect(),
            WorkerKind::Decode => sized
                .decode
                .iter()
                .filter(|sizing| {
                    sizing.handoff.map(|handoff| handoff.rate_rps) == worker.handoff_rate_rps
                })
                .collect(),
        };
        sizings[0]
            .shares
            .iter()
            .find(|report| report.share == worker.share)
            .unwrap()
    }

    fn occupancy(gpu: &GpuPacking) -> (u64, u64) {
        (
            gpu.occupancy.share_per_mille_used,
            gpu.occupancy.memory_used_bytes,
        )
    }

    /// At share 0.20 five models fit on the GPU, and memory does not limit
    /// the packing, so compute sets it.
    ///
    /// By hand: 5 × 200 = 1000 per mille, exactly one GPU.
    /// 5 × 9,269,411,840 = 46,347,059,200 bytes of 96 GiB =
    /// 103,079,215,104, which leaves 56,732,155,904 free. A sixth
    /// model at 0.20 would make 1200 per mille, so it opens a second GPU.
    #[test]
    fn qwen3_4b_five_models_fill_one_gpu_and_a_sixth_does_not_fit() {
        let models = |count: usize| -> Vec<ModelRequest> {
            (0..count)
                .map(|index| qwen3_4b_model(&format!("model-{index}"), &[0.15, 0.20]))
                .collect()
        };

        let five = plan(&request(GPU_96_GIB, models(5))).unwrap();
        let packing = only_packing(&five);
        assert!(packing.all_placed && packing.unplaced.is_empty());
        assert_eq!((packing.gpu_count, packing.new_gpu_count), (1, 1));
        assert_eq!(packing.gpu_count_lower_bound, 1);
        let [aggregated] = packing.pools.as_slice() else {
            panic!("one pool: {:?}", packing.pools);
        };
        assert_eq!(aggregated.pool, Pool::Aggregated);
        assert_eq!(
            (
                aggregated.compute_lower_bound,
                aggregated.memory_lower_bound
            ),
            (1, 1)
        );
        let [gpu] = aggregated.gpus.as_slice() else {
            panic!("one GPU");
        };
        assert_eq!(
            gpu.occupancy,
            GpuOccupancy {
                share_per_mille_used: 1000,
                share_per_mille_free: 0,
                memory_used_bytes: 46_347_059_200,
                memory_free_bytes: 56_732_155_904,
            }
        );
        assert_eq!(gpu.workers.len(), 5);
        assert!(gpu.workers.iter().all(|worker| {
            worker.share == share(0.20)
                && worker.memory_bytes == 9_269_411_840.0
                && !worker.moved_up_curve
                && worker.handoff_rate_rps.is_none()
        }));
        // Each model's sizing is reported with its packing.
        assert_eq!(five.models.len(), 5);
        let sizing = five.models[0].aggregated.as_ref().unwrap();
        assert_eq!(sizing.shares.len(), 2);
        assert_eq!(sizing.options[0], share(0.20));

        let six = plan(&request(GPU_96_GIB, models(6))).unwrap();
        let packing = only_packing(&six);
        assert!(packing.all_placed);
        assert_eq!((packing.gpu_count, packing.gpu_count_lower_bound), (2, 2));
        let gpus = &pool(packing, Pool::Aggregated).gpus;
        assert_eq!(gpus[0].workers.len(), 5);
        assert_eq!(
            placed(&gpus[1]),
            [("model-5", 0, WorkerKind::Aggregated, 200)]
        );
    }

    /// Six models on one GPU would need a share of at most 1/6 each, and the
    /// largest measured share that allows it is 0.15, which admission
    /// rejects. Six models at 0.15 would fit the compute test, 900 per
    /// mille, but share 0.15 is not admissible, so with only that share
    /// measured nothing is placed.
    #[test]
    fn qwen3_4b_at_an_inadmissible_share_is_not_placed() {
        let models: Vec<ModelRequest> = (0..6)
            .map(|index| qwen3_4b_model(&format!("model-{index}"), &[0.15]))
            .collect();
        let response = plan(&request(GPU_96_GIB, models)).unwrap();
        let packing = only_packing(&response);
        assert!(!packing.all_placed);
        assert_eq!((packing.gpu_count, packing.gpu_count_lower_bound), (0, 0));
        assert!(packing.pools.is_empty());
        assert_eq!(packing.unplaced.len(), 6);
        for (index, unplaced) in packing.unplaced.iter().enumerate() {
            assert_eq!(unplaced.model, format!("model-{index}"));
            assert_eq!(unplaced.deployment, Deployment::Aggregated);
            assert_eq!(unplaced.worker, WorkerKind::Aggregated);
            assert_eq!(
                unplaced.blocking_check.as_deref(),
                Some("mean_time_to_violation_s")
            );
            assert!(unplaced.reason.contains("0.150"), "{}", unplaced.reason);
        }
    }

    /// GPUs for 30 models: 30 at a whole GPU, 15 at share 0.50 and 6 at the
    /// smallest admissible share 0.20. Each row is the model measured at
    /// that share only, so that share is the one it is placed with; the last
    /// row also has share 0.15, which admission rejects.
    ///
    /// By hand: ⌊1000 / 1000⌋ = 1, ⌊1000 / 500⌋ = 2 and
    /// ⌊1000 / 200⌋ = 5 models per GPU, and 30 / 1, 30 / 2 and 30 / 5 GPUs.
    /// Every GPU is full, so the compute lower bound equals the count.
    /// Memory is not binding: the memory bound is ⌈30 × 9,269,411,840 /
    /// 103,079,215,104⌉ = ⌈2.7⌉ = 3.
    #[test]
    fn thirty_models_need_thirty_fifteen_or_six_gpus_by_share() {
        let rows: [(&[f64], u16, usize, u64); 3] = [
            (&[1.00], 1000, 1, 30),
            (&[0.50], 500, 2, 15),
            (&[0.15, 0.20], 200, 5, 6),
        ];
        for (shares, per_mille, models_per_gpu, gpu_count) in rows {
            // Thirty replicas of one model, and thirty models.
            let replicated = vec![ModelRequest {
                replicas: 30,
                ..qwen3_4b_model("qwen3-4b", shares)
            }];
            let distinct: Vec<ModelRequest> = (0..30)
                .map(|index| qwen3_4b_model(&format!("model-{index}"), shares))
                .collect();
            for models in [replicated, distinct] {
                let response = plan(&request(GPU_96_GIB, models)).unwrap();
                let packing = only_packing(&response);
                assert!(packing.all_placed);
                assert_eq!(packing.gpu_count, gpu_count, "shares {shares:?}");
                assert_eq!(packing.new_gpu_count, gpu_count);
                assert_eq!(packing.gpu_count_lower_bound, gpu_count);
                let aggregated = pool(packing, Pool::Aggregated);
                assert_eq!(aggregated.compute_lower_bound, gpu_count);
                assert_eq!(aggregated.memory_lower_bound, 3);
                for gpu in &aggregated.gpus {
                    assert_eq!(gpu.workers.len(), models_per_gpu);
                    assert!(
                        gpu.workers
                            .iter()
                            .all(|worker| worker.share.per_mille() == per_mille)
                    );
                    assert_eq!(gpu.occupancy.share_per_mille_free, 0);
                    // Memory is not binding at any configuration.
                    assert!(gpu.occupancy.memory_free_bytes > gpu.occupancy.memory_used_bytes);
                }
            }
        }
    }

    /// Shares are summed as integers, so ten engines at share 0.1 fill one
    /// GPU exactly and the eleventh opens a second: 10 × 100 = 1000 and
    /// 11 × 100 = 1100 per mille.
    #[test]
    fn ten_engines_at_one_tenth_fill_one_gpu_and_the_eleventh_does_not_fit() {
        let fleet = |replicas| {
            request(
                GPU_96_GIB,
                vec![ModelRequest {
                    replicas,
                    ..single_share_engine("tenth", 0.1, GIB)
                }],
            )
        };
        let ten = plan(&fleet(10)).unwrap();
        let packing = only_packing(&ten);
        assert_eq!((packing.gpu_count, packing.gpu_count_lower_bound), (1, 1));
        let gpu = &pool(packing, Pool::Aggregated).gpus[0];
        assert_eq!(gpu.workers.len(), 10);
        assert_eq!(gpu.occupancy.share_per_mille_used, 1000);
        // GIB + 679,477,248 = 1,753,219,072 bytes each.
        assert_eq!(gpu.occupancy.memory_used_bytes, 17_532_190_720);
        let replicas: Vec<u32> = gpu.workers.iter().map(|worker| worker.replica).collect();
        assert_eq!(replicas, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);

        let eleven = plan(&fleet(11)).unwrap();
        let packing = only_packing(&eleven);
        assert_eq!((packing.gpu_count, packing.gpu_count_lower_bound), (2, 2));
        let gpus = &pool(packing, Pool::Aggregated).gpus;
        assert_eq!(gpus[0].occupancy.share_per_mille_used, 1000);
        assert_eq!(
            placed(&gpus[1]),
            [("tenth", 10, WorkerKind::Aggregated, 100)]
        );
    }

    /// Workers are placed largest share first, whatever the order of the
    /// request. Engines at 0.4, 0.5, 0.6 and 0.5, in that order:
    ///
    /// - In the order of the request, first fit gives {0.4, 0.5}, {0.6},
    ///   {0.5}: three GPUs.
    /// - Largest first, 0.6, 0.5, 0.5, 0.4 gives {0.6, 0.4}, {0.5, 0.5}:
    ///   two GPUs, both full. The two engines at 0.5 tie and keep the
    ///   order of the request.
    #[test]
    fn workers_are_placed_largest_share_first() {
        let response = plan(&request(
            GPU_96_GIB,
            vec![
                single_share_engine("c", 0.4, GIB),
                single_share_engine("b", 0.5, GIB),
                single_share_engine("a", 0.6, GIB),
                single_share_engine("d", 0.5, GIB),
            ],
        ))
        .unwrap();
        let packing = only_packing(&response);
        assert_eq!((packing.gpu_count, packing.gpu_count_lower_bound), (2, 2));
        let gpus = &pool(packing, Pool::Aggregated).gpus;
        assert_eq!(
            placed(&gpus[0]),
            [
                ("a", 0, WorkerKind::Aggregated, 600),
                ("c", 0, WorkerKind::Aggregated, 400)
            ]
        );
        assert_eq!(
            placed(&gpus[1]),
            [
                ("b", 0, WorkerKind::Aggregated, 500),
                ("d", 0, WorkerKind::Aggregated, 500)
            ]
        );
        let indexes: Vec<u64> = gpus.iter().map(|gpu| gpu.index).collect();
        assert_eq!(indexes, [0, 1]);
        // The models are reported in the order of the request.
        let names: Vec<&str> = response
            .models
            .iter()
            .map(|model| model.name.as_str())
            .collect();
        assert_eq!(names, ["c", "b", "a", "d"]);
    }

    /// Moving up the curve saves a GPU. Three replicas of the round
    /// model on 100 GB GPUs, with separate pools. Each decode worker needs
    /// 60 GB at share 0.2 or 30 GB at share 0.4.
    ///
    /// Decode pool, with both shares measured:
    ///
    /// - Replica 0: GPU 0 at 0.2: 200 per mille, 60 GB.
    /// - Replica 1: 0.2 on GPU 0 would be 120 GB > 100 GB. 0.4 on GPU 0:
    ///   600 per mille, 90 GB. It moves up.
    /// - Replica 2: on GPU 0, 0.2 would be 150 GB and 0.4 would be 120 GB.
    ///   It opens GPU 1 at 0.2.
    ///
    /// Two decode GPUs. With share 0.2 alone measured, 60 + 60 > 100, so
    /// each decode worker has its own GPU: three, with 0.8 of each idle.
    ///
    /// Prefill pool, either way: 3 × 200 = 600 per mille and 3 × 10.9 =
    /// 32.7 GB on one GPU. Totals: 3 GPUs against 4.
    ///
    /// Lower bounds with both shares: decode ⌈600 / 1000⌉ = 1 by compute and
    /// ⌈3 × 30 / 100⌉ = 1 by memory; prefill 1. The bound, 2, is below the
    /// packing, 3: no worker can take its smallest share and its smallest
    /// memory at once, which the bound allows.
    #[test]
    fn moving_up_the_curve_saves_a_gpu() {
        let both_shares = plan(&request(GPU_100_GB, vec![round_model("round", 3)])).unwrap();
        let packing = only_packing(&both_shares);
        assert!(packing.all_placed);
        assert_eq!((packing.gpu_count, packing.gpu_count_lower_bound), (3, 2));

        let prefill = pool(packing, Pool::Prefill);
        assert_eq!((prefill.gpu_count, prefill.gpu_count_lower_bound), (1, 1));
        assert_eq!(occupancy(&prefill.gpus[0]), (600, 32_700_000_000));
        assert_eq!(
            placed(&prefill.gpus[0]),
            [
                ("round", 0, WorkerKind::Prefill, 200),
                ("round", 1, WorkerKind::Prefill, 200),
                ("round", 2, WorkerKind::Prefill, 200)
            ]
        );

        let decode = pool(packing, Pool::Decode);
        assert_eq!((decode.gpu_count, decode.new_gpu_count), (2, 2));
        assert_eq!(
            (decode.compute_lower_bound, decode.memory_lower_bound),
            (1, 1)
        );
        assert_eq!(
            placed(&decode.gpus[0]),
            [
                ("round", 0, WorkerKind::Decode, 200),
                ("round", 1, WorkerKind::Decode, 400)
            ]
        );
        assert_eq!(
            placed(&decode.gpus[1]),
            [("round", 2, WorkerKind::Decode, 200)]
        );
        assert_eq!(occupancy(&decode.gpus[0]), (600, 90_000_000_000));
        assert_eq!(occupancy(&decode.gpus[1]), (200, 60_000_000_000));
        let moved: Vec<bool> = decode
            .gpus
            .iter()
            .flat_map(|gpu| &gpu.workers)
            .map(|worker| worker.moved_up_curve)
            .collect();
        assert_eq!(moved, [false, true, false]);
        let moved_worker = &decode.gpus[0].workers[1];
        assert_eq!(moved_worker.memory_bytes, 30.0 * GB);
        assert_eq!(report(&both_shares, moved_worker).decode_batch, Some(20));
        // Under deterministic arrivals decode is handed the arrival rate.
        assert_eq!(moved_worker.handoff_rate_rps, Some(10.0));

        // The same model with its smallest share alone.
        let mut smallest_only = round_model("round", 3);
        smallest_only.curves = curves(
            round_workload(),
            ROUND_GAMMA,
            vec![flat_entry(0.2, 10.0 * GB, 0.050, 0.0493)],
        );
        let response = plan(&request(GPU_100_GB, vec![smallest_only])).unwrap();
        let packing = only_packing(&response);
        assert_eq!(pool(packing, Pool::Prefill).gpu_count, 1);
        assert_eq!(pool(packing, Pool::Decode).gpu_count, 3);
        assert_eq!(packing.gpu_count, 4);
    }

    /// The same fleet with shared pools: prefill and decode workers share
    /// GPUs, and two GPUs hold what separate pools need three for.
    ///
    /// Every worker's smallest share is 0.2, so the larger memory goes
    /// first: the three decode workers as before, {0.2 / 60 GB, 0.4 / 30 GB}
    /// on GPU 0 and {0.2 / 60 GB} on GPU 1. Each prefill worker (0.2,
    /// 10.9 GB) would make GPU 0 100.9 GB, so the three join GPU 1:
    /// 800 per mille and 60 + 32.7 = 92.7 GB.
    ///
    /// Lower bound: ⌈6 × 200 / 1000⌉ = 2 by compute and
    /// ⌈(3 × 30 + 32.7) / 100⌉ = 2 by memory, so this packing is optimal.
    #[test]
    fn shared_pools_pack_prefill_and_decode_workers_together() {
        let separate = request(GPU_100_GB, vec![round_model("round", 3)]);
        let shared = PlanRequest {
            pools: PoolMode::Shared,
            ..separate.clone()
        };
        assert_eq!(only_packing(&plan(&separate).unwrap()).gpu_count, 3);

        let response = plan(&shared).unwrap();
        assert_eq!(response.pools, PoolMode::Shared);
        let packing = only_packing(&response);
        assert_eq!((packing.gpu_count, packing.gpu_count_lower_bound), (2, 2));
        let [pool] = packing.pools.as_slice() else {
            panic!("one pool: {:?}", packing.pools);
        };
        assert_eq!(pool.pool, Pool::Shared);
        assert_eq!((pool.compute_lower_bound, pool.memory_lower_bound), (2, 2));
        assert_eq!(
            placed(&pool.gpus[0]),
            [
                ("round", 0, WorkerKind::Decode, 200),
                ("round", 1, WorkerKind::Decode, 400)
            ]
        );
        assert_eq!(
            placed(&pool.gpus[1]),
            [
                ("round", 2, WorkerKind::Decode, 200),
                ("round", 0, WorkerKind::Prefill, 200),
                ("round", 1, WorkerKind::Prefill, 200),
                ("round", 2, WorkerKind::Prefill, 200)
            ]
        );
        assert_eq!(occupancy(&pool.gpus[0]), (600, 90_000_000_000));
        assert_eq!(occupancy(&pool.gpus[1]), (800, 92_700_000_000));
    }

    /// Existing GPUs are filled before a GPU is opened, and their residents
    /// count in both tests. Three replicas of the round model, with:
    ///
    /// - `gpu-a`, decode pool, one resident with share 0.5 and 35 GB.
    ///   Replica 0 joins it at 0.2: 700 per mille, 95 GB. Replica 1 does
    ///   not fit it (0.2: 155 GB; 0.4: 1100 per mille) and opens GPU 1 at
    ///   0.2. Replica 2 does not fit `gpu-a` either, nor GPU 1 at 0.2
    ///   (120 GB); it fits GPU 1 at 0.4: 600 per mille, 90 GB.
    ///   Lower bound: ⌈(500 + 600) / 1000⌉ = 2 and ⌈(35 + 90) / 100⌉ = 2.
    /// - `gpu-b`, prefill pool, empty: the three prefill workers.
    /// - `gpu-c`, aggregated pool, one resident: nothing is added, and it
    ///   is still reported and counted.
    #[test]
    fn existing_gpus_are_filled_first_and_their_residents_count() {
        let mut fleet = request(GPU_100_GB, vec![round_model("round", 3)]);
        fleet.existing_gpus = vec![
            existing("gpu-c", Pool::Aggregated, &[(0.25, 5.0)]),
            existing("gpu-a", Pool::Decode, &[(0.5, 35.0)]),
            existing("gpu-b", Pool::Prefill, &[]),
        ];
        let response = plan(&fleet).unwrap();
        let packing = only_packing(&response);
        assert!(packing.all_placed);
        assert_eq!((packing.gpu_count, packing.new_gpu_count), (4, 1));
        assert_eq!(packing.gpu_count_lower_bound, 4);
        let pools: Vec<Pool> = packing.pools.iter().map(|packed| packed.pool).collect();
        assert_eq!(pools, [Pool::Aggregated, Pool::Prefill, Pool::Decode]);

        let decode = pool(packing, Pool::Decode);
        assert_eq!((decode.gpu_count, decode.new_gpu_count), (2, 1));
        assert_eq!(
            (decode.compute_lower_bound, decode.memory_lower_bound),
            (2, 2)
        );
        let [gpu_a, opened] = decode.gpus.as_slice() else {
            panic!("two decode GPUs");
        };
        assert_eq!(
            (gpu_a.name.as_deref(), gpu_a.existing),
            (Some("gpu-a"), true)
        );
        assert_eq!(gpu_a.residents, fleet.existing_gpus[1].residents);
        assert_eq!(placed(gpu_a), [("round", 0, WorkerKind::Decode, 200)]);
        assert_eq!(occupancy(gpu_a), (700, 95_000_000_000));
        assert_eq!((opened.name.as_deref(), opened.existing), (None, false));
        assert!(opened.residents.is_empty());
        assert_eq!(
            placed(opened),
            [
                ("round", 1, WorkerKind::Decode, 200),
                ("round", 2, WorkerKind::Decode, 400)
            ]
        );
        assert_eq!(occupancy(opened), (600, 90_000_000_000));

        let prefill = pool(packing, Pool::Prefill);
        assert_eq!((prefill.gpu_count, prefill.new_gpu_count), (1, 0));
        assert_eq!(prefill.gpus[0].name.as_deref(), Some("gpu-b"));
        assert_eq!(prefill.gpus[0].workers.len(), 3);

        let aggregated = pool(packing, Pool::Aggregated);
        assert_eq!((aggregated.gpu_count, aggregated.new_gpu_count), (1, 0));
        assert_eq!(aggregated.gpu_count_lower_bound, 1);
        assert!(aggregated.gpus[0].workers.is_empty());
        assert_eq!(occupancy(&aggregated.gpus[0]), (250, 5_000_000_000));
    }

    /// An existing GPU must belong to a pool of the request's mode, and its
    /// residents must already pass both per-GPU tests.
    #[test]
    fn existing_gpus_that_cannot_be_packed_next_to_are_refused() {
        let with = |pools: PoolMode, gpu: ExistingGpu| {
            let mut fleet = request(GPU_100_GB, vec![round_model("round", 1)]);
            fleet.pools = pools;
            fleet.existing_gpus = vec![gpu];
            message(plan(&fleet))
        };
        let error = with(PoolMode::Separate, existing("g", Pool::Shared, &[]));
        assert!(
            error.contains("existing_gpus[0] (\"g\"): pool \"shared\" does not exist"),
            "{error}"
        );
        let error = with(PoolMode::Shared, existing("g", Pool::Decode, &[]));
        assert!(error.contains("use \"shared\""), "{error}");
        // 0.6 + 0.5 = 1.1 of the SMs.
        let error = with(
            PoolMode::Separate,
            existing("g", Pool::Decode, &[(0.6, 1.0), (0.5, 1.0)]),
        );
        assert!(error.contains("1100 per mille"), "{error}");
        // 70 + 40 = 110 GB.
        let error = with(
            PoolMode::Shared,
            existing("g", Pool::Shared, &[(0.1, 70.0), (0.1, 40.0)]),
        );
        assert!(error.contains("110000000000 bytes"), "{error}");
    }

    /// A model whose prefill worker has two options and whose decode worker
    /// is sized for each. K_oh is 10 GB at shares 0.2 and 0.6 and 6 GB at
    /// 0.4; R = 10 requests/s, Poisson arrivals.
    ///
    /// Prefill:
    ///
    /// | ϕ   | T_p   | ρ   | K_p     | handoff 1 / T_p |                    |
    /// |-----|-------|-----|---------|-----------------|--------------------|
    /// | 0.2 | 50 ms | 0.5 | 10.9 GB | 20 requests/s   | option             |
    /// | 0.4 | 40 ms | 0.4 | 6.9 GB  | 25 requests/s   | option: less memory|
    /// | 0.6 | 40 ms | 0.4 | 10.9 GB | 25 requests/s   | dominated          |
    ///
    /// Decode, b_d = ⌈rate × 100 × F_d⌉:
    ///
    /// | ϕ   | F_d^real | at 20 requests/s    | at 25 requests/s      |
    /// |-----|----------|---------------------|-----------------------|
    /// | 0.2 | 49.3 ms  | ⌈98.6⌉ = 99: 109 GB | ⌈123.25⌉ = 124: 134 GB|
    /// | 0.4 | 19.3 ms  | ⌈38.6⌉ = 39: 45 GB  | ⌈48.25⌉ = 49: 55 GB   |
    /// | 0.6 | 9.3 ms   | ⌈18.6⌉ = 19: 29 GB  | ⌈23.25⌉ = 24: 34 GB   |
    fn coupled_model() -> ModelRequest {
        let curves = curves(
            round_workload(),
            ROUND_GAMMA,
            vec![
                flat_entry(0.2, 10.0 * GB, 0.05, 0.0493),
                flat_entry(0.4, 6.0 * GB, 0.04, 0.0193),
                flat_entry(0.6, 10.0 * GB, 0.04, 0.0093),
            ],
        );
        queueing(model(
            "coupled",
            DeploymentMode::Disaggregated,
            curves,
            trade_off_sla(),
        ))
    }

    /// Under Poisson arrivals the decode worker is sized for the handoff
    /// rate of the prefill share that was placed, and is sized again when
    /// that share moves. See `coupled_model` for the numbers.
    ///
    /// - On empty GPUs the prefill worker takes share 0.2, so decode is
    ///   handed 20 requests/s. Share 0.2 would need 109 GB, more than a
    ///   GPU, so the decode worker takes 0.4 with 45 GB.
    /// - With a prefill GPU that holds a resident of share 0.5 and 90 GB,
    ///   the prefill worker does not fit at 0.2 (100.9 GB) and moves to 0.4
    ///   (900 per mille, 96.9 GB). Decode is now handed 25 requests/s and
    ///   needs 55 GB at 0.4.
    #[test]
    fn a_decode_worker_is_sized_for_the_prefill_share_that_was_placed() {
        let fleet = request(GPU_100_GB, vec![coupled_model()]);
        let response = plan(&fleet).unwrap();

        // The sizing: one decode sizing per prefill option.
        let sized = &response.models[0];
        let prefill = sized.prefill.as_ref().unwrap();
        let options: Vec<_> = prefill.options_with_memory().collect();
        assert_eq!(options, [(share(0.2), 10.9 * GB), (share(0.4), 6.9 * GB)]);
        assert_eq!(sized.decode.len(), 2);
        for ((decode, option), rate_rps) in
            sized.decode.iter().zip(&prefill.options).zip([20.0, 25.0])
        {
            assert_eq!(
                decode.handoff,
                Some(Handoff {
                    rate_rps,
                    basis: HandoffBasis::PrefillServiceTime,
                    prefill_share: Some(*option),
                })
            );
        }
        let decode_memory = |index: usize| -> Vec<f64> {
            sized.decode[index]
                .options_with_memory()
                .map(|(_, memory_bytes)| memory_bytes)
                .collect()
        };
        assert_eq!(decode_memory(0), [109.0 * GB, 45.0 * GB, 29.0 * GB]);
        assert_eq!(decode_memory(1), [134.0 * GB, 55.0 * GB, 34.0 * GB]);

        // Empty GPUs.
        let packing = only_packing(&response);
        assert_eq!(packing.gpu_count, 2);
        let prefill_worker = &pool(packing, Pool::Prefill).gpus[0].workers[0];
        assert_eq!(prefill_worker.share, share(0.2));
        assert!(!prefill_worker.moved_up_curve);
        let decode_pool = pool(packing, Pool::Decode);
        let decode_worker = &decode_pool.gpus[0].workers[0];
        assert_eq!(decode_worker.share, share(0.4));
        assert_eq!(decode_worker.memory_bytes, 45.0 * GB);
        assert_eq!(decode_worker.handoff_rate_rps, Some(20.0));
        assert_eq!(report(&response, decode_worker).decode_batch, Some(39));
        assert!(decode_worker.moved_up_curve);
        // The bound takes the least over every handoff rate: 400 per mille
        // and 29 GB.
        assert_eq!(
            (
                decode_pool.compute_lower_bound,
                decode_pool.memory_lower_bound
            ),
            (1, 1)
        );

        // A resident moves the prefill worker up, and decode follows.
        let mut crowded = fleet.clone();
        crowded.existing_gpus = vec![existing("p0", Pool::Prefill, &[(0.5, 90.0)])];
        let response = plan(&crowded).unwrap();
        let packing = only_packing(&response);
        assert_eq!((packing.gpu_count, packing.new_gpu_count), (2, 1));
        let prefill_gpu = &pool(packing, Pool::Prefill).gpus[0];
        assert_eq!(occupancy(prefill_gpu), (900, 96_900_000_000));
        assert_eq!(prefill_gpu.workers[0].share, share(0.4));
        assert!(prefill_gpu.workers[0].moved_up_curve);
        let decode_worker = &pool(packing, Pool::Decode).gpus[0].workers[0];
        assert_eq!(decode_worker.share, share(0.4));
        assert_eq!(decode_worker.memory_bytes, 55.0 * GB);
        assert_eq!(decode_worker.handoff_rate_rps, Some(25.0));
        assert_eq!(report(&response, decode_worker).decode_batch, Some(49));

        // With shared pools the decode worker has the larger smallest
        // share, so it is first in the order; its prefill worker is placed
        // just before it, on the resident's GPU at 0.4, and decode opens
        // GPU 1 for 25 requests/s (0.4 next to 0.5 + 0.4 does not fit).
        crowded.pools = PoolMode::Shared;
        crowded.existing_gpus = vec![existing("s0", Pool::Shared, &[(0.5, 90.0)])];
        let response = plan(&crowded).unwrap();
        let packing = only_packing(&response);
        let gpus = &pool(packing, Pool::Shared).gpus;
        assert_eq!(placed(&gpus[0]), [("coupled", 0, WorkerKind::Prefill, 400)]);
        assert_eq!(placed(&gpus[1]), [("coupled", 0, WorkerKind::Decode, 400)]);
        assert_eq!(gpus[1].workers[0].handoff_rate_rps, Some(25.0));
        assert_eq!(occupancy(&gpus[1]), (400, 55_000_000_000));
    }

    /// A prefill share whose decode worker cannot be served is not used.
    /// The model: K_oh = 10 GB, F_d^real = 49.3 ms at both shares, F_p =
    /// 50 ms at share 0.2 and 80 ms at share 0.3, which a measured curve
    /// may be. R = 5 requests/s, Poisson arrivals.
    ///
    /// - Prefill 0.2 hands off at 1 / 0.05 = 20 requests/s: b_d = 99 and
    ///   109 GB at either decode share, more than a 100 GB GPU.
    /// - Prefill 0.3 hands off at 1 / 0.08 = 12.5 requests/s: b_d =
    ///   ⌈61.625⌉ = 62 and 72 GB. It is an option because it hands off
    ///   more slowly.
    ///
    /// So the pair is prefill at 0.3 and decode at 0.2 with 72 GB. On a
    /// 60 GB GPU neither pairing can be served, and the model is not
    /// placed.
    #[test]
    fn a_prefill_share_that_leaves_decode_no_option_is_not_used() {
        let curves = curves(
            round_workload(),
            ROUND_GAMMA,
            vec![
                flat_entry(0.2, 10.0 * GB, 0.05, 0.0493),
                flat_entry(0.3, 10.0 * GB, 0.08, 0.0493),
            ],
        );
        let slow_prefill = queueing(model(
            "slow-prefill",
            DeploymentMode::Disaggregated,
            curves,
            sla(5.0, 1.0, 0.1),
        ));
        let response = plan(&request(GPU_100_GB, vec![slow_prefill.clone()])).unwrap();
        let sized = &response.models[0];
        assert_eq!(
            sized.prefill.as_ref().unwrap().options,
            [share(0.2), share(0.3)]
        );
        let rates: Vec<_> = sized
            .decode
            .iter()
            .map(|decode| {
                let handoff = decode.handoff.unwrap();
                (handoff.prefill_share.unwrap(), Some(handoff.rate_rps))
            })
            .collect();
        assert_eq!(rates, [(share(0.2), Some(20.0)), (share(0.3), Some(12.5))]);
        let packing = only_packing(&response);
        assert!(packing.all_placed);
        let prefill_worker = &pool(packing, Pool::Prefill).gpus[0].workers[0];
        assert_eq!(prefill_worker.share, share(0.3));
        assert!(prefill_worker.moved_up_curve);
        let decode_worker = &pool(packing, Pool::Decode).gpus[0].workers[0];
        assert_eq!(decode_worker.share, share(0.2));
        assert_eq!(decode_worker.memory_bytes, 72.0 * GB);
        assert_eq!(decode_worker.handoff_rate_rps, Some(12.5));
        assert!(!decode_worker.moved_up_curve);

        let small_gpu = GpuSpec {
            hbm_bytes: 60.0e9,
            sm_count: None,
        };
        let response = plan(&request(small_gpu, vec![slow_prefill])).unwrap();
        let packing = only_packing(&response);
        assert!(!packing.all_placed);
        assert_eq!(packing.gpu_count, 0);
        let [unplaced] = packing.unplaced.as_slice() else {
            panic!("one model is not placed");
        };
        assert_eq!(unplaced.deployment, Deployment::Disaggregated);
        assert_eq!(unplaced.worker, WorkerKind::Decode);
        assert_eq!(unplaced.blocking_check.as_deref(), Some("gpu_memory_bytes"));
        assert_eq!(
            unplaced.reason,
            "downstream of prefill share 0.200 (handoff rate 20 requests/s): every admissible \
             share needs more memory than one GPU has: the least is 109000000000 bytes at share \
             0.200, and gpu.hbm_bytes is 60000000000"
        );
    }

    /// A model measured for both deployments. ISL 2048, OSL 256, one chunk,
    /// γ = 147456 bytes per token, so γ (ISL + OSL) = 339,738,624 bytes.
    /// R = 1 request/s, deterministic; TTFT_max = 1 s, ITL_max = 40 ms.
    ///
    /// | ϕ    | K_oh         | F_p = F_mixed | F_d^GPU | F_d^real |
    /// |------|--------------|---------------|---------|----------|
    /// | 0.25 | `overhead.0` | 0.6 s         | 30 ms   | 50 ms    |
    /// | 0.5  | `overhead.1` | 0.2 s         | 10 ms   | 20 ms    |
    ///
    /// Share 0.25 misses ITL_max for the engine and for the decode worker
    /// (50 ms > 40 ms), and meets every prefill check (ρ = 0.6 ≤ 1,
    /// T_p = 0.6 s ≤ 1 s). So the engine and the decode worker take share
    /// 0.5 and the prefill worker takes 0.25.
    fn both_ways(name: &str, overhead: (f64, f64)) -> ModelRequest {
        let entry =
            |phi, fixed_overhead_bytes, prefill_s, decode_gpu_s, decode_real_s| ShareCurveEntry {
                phi,
                fixed_overhead_bytes,
                prefill_chunk_s: Some(prefill_s),
                batch: vec![1, 32],
                mixed_s: Some(vec![prefill_s; 2]),
                decode_gpu_s: Some(vec![decode_gpu_s; 2]),
                decode_real_s: Some(vec![decode_real_s; 2]),
            };
        let curves = curves(
            qwen3_4b_curves(&[0.20]).workload(),
            QWEN3_4B_GAMMA,
            vec![
                entry(0.25, overhead.0, 0.6, 0.03, 0.05),
                entry(0.5, overhead.1, 0.2, 0.01, 0.02),
            ],
        );
        model(name, DeploymentMode::Compare, curves, sla(1.0, 1.0, 0.04))
    }

    /// The memory of both deployments by hand, with K_oh = 7 GB at share
    /// 0.25 and 8 GB at 0.5.
    ///
    /// Aggregated at 0.5: T_decode = 1 − 0.2 = 0.8 s; ν = 0.8 /
    /// 0.02 + 1 = 41; n_c = 256 / 41 = 6.24, so b_d^agg = 7, b_p = 1 and
    /// b_agg = 8. K_agg = 8e9 + 8 × 339,738,624 = 10,717,908,992.
    ///
    /// Disaggregated: K_p = 7e9 + 1 × 147456 × 2048 =
    /// 7,301,989,888 at 0.25. b_d^disagg = ⌈1 × 256 × 0.02⌉ = ⌈5.12⌉ = 6 and
    /// K_d = 8e9 + 6 × 339,738,624 = 10,038,431,744 at 0.5. K_disagg =
    /// 17,340,421,632.
    ///
    /// The difference: K_disagg − K_agg = 6,622,512,640. Term by term,
    /// aggregation saves
    /// 7e9 + 8e9 − 8e9 = 7e9 of fixed overhead and adds 339,738,624 ×
    /// (7 − 6) + 1 × 147456 × 256 = 377,487,360 of KV memory; 7e9 −
    /// 377,487,360 = 6,622,512,640, the same difference. Aggregation needs
    /// less memory.
    ///
    /// Both packings, two replicas on 24 GB GPUs: aggregated, 2 × 500 per
    /// mille and 2 × 10.72 GB on one GPU; disaggregated, one prefill GPU
    /// (500 per mille, 14.6 GB) and one decode GPU (1000 per mille,
    /// 20.08 GB). The engine `fixed` is aggregated in both: it opens a
    /// second aggregated GPU in the first packing, since the two engines
    /// fill the first.
    #[test]
    fn compare_reports_the_memory_and_the_gpus_of_both_deployments() {
        let gpu = GpuSpec {
            hbm_bytes: 24.0e9,
            sm_count: None,
        };
        let compared = ModelRequest {
            replicas: 2,
            ..both_ways("both", (7.0e9, 8.0e9))
        };
        let response = plan(&request(
            gpu,
            vec![compared, single_share_engine("fixed", 0.1, GIB)],
        ))
        .unwrap();

        let sized = &response.models[0];
        assert_eq!(sized.deployment, DeploymentMode::Compare);
        assert!(sized.aggregated.is_some() && sized.prefill.is_some());
        assert_eq!(sized.decode.len(), 1);
        assert_eq!(sized.comparison_unavailable, None);
        assert_eq!(
            sized.comparison,
            Some(MemoryComparison {
                aggregated_share: share(0.5),
                prefill_share: share(0.25),
                decode_share: share(0.5),
                aggregated_bytes: 10_717_908_992.0,
                prefill_bytes: 7_301_989_888.0,
                decode_bytes: 10_038_431_744.0,
                disaggregated_bytes: 17_340_421_632.0,
                difference_bytes: 6_622_512_640.0,
                aggregated_prefill_batch: 1,
                aggregated_decode_batch: 7,
                disaggregated_decode_batch: 6,
                saved_fixed_overhead_bytes: 7.0e9,
                extra_kv_bytes: 377_487_360.0,
                aggregation_needs_less_memory: true,
            })
        );
        // A model with one deployment is not compared.
        let fixed = &response.models[1];
        assert!(fixed.comparison.is_none() && fixed.comparison_unavailable.is_none());
        assert!(fixed.prefill.is_none() && fixed.decode.is_empty());

        let [aggregated, disaggregated] = response.packings.as_slice() else {
            panic!("two packings, found {}", response.packings.len());
        };
        assert_eq!(aggregated.compare_models_as, Some(Deployment::Aggregated));
        assert!(aggregated.all_placed);
        assert_eq!(aggregated.gpu_count, 2);
        let gpus = &pool(aggregated, Pool::Aggregated).gpus;
        assert_eq!(
            placed(&gpus[0]),
            [
                ("both", 0, WorkerKind::Aggregated, 500),
                ("both", 1, WorkerKind::Aggregated, 500)
            ]
        );
        assert_eq!(occupancy(&gpus[0]), (1000, 21_435_817_984));
        assert_eq!(
            placed(&gpus[1]),
            [("fixed", 0, WorkerKind::Aggregated, 100)]
        );

        assert_eq!(
            disaggregated.compare_models_as,
            Some(Deployment::Disaggregated)
        );
        assert!(disaggregated.all_placed);
        assert_eq!(disaggregated.gpu_count, 3);
        assert_eq!(
            placed(&pool(disaggregated, Pool::Aggregated).gpus[0]),
            [("fixed", 0, WorkerKind::Aggregated, 100)]
        );
        let prefill = &pool(disaggregated, Pool::Prefill).gpus;
        assert_eq!(prefill.len(), 1);
        assert_eq!(occupancy(&prefill[0]), (500, 14_603_979_776));
        let decode = &pool(disaggregated, Pool::Decode).gpus;
        assert_eq!(decode.len(), 1);
        assert_eq!(occupancy(&decode[0]), (1000, 20_076_863_488));
        assert!(
            decode[0]
                .workers
                .iter()
                .all(|worker| worker.handoff_rate_rps == Some(1.0))
        );
    }

    /// The comparison turns when the fixed overhead is small against the
    /// KV memory aggregation adds. With K_oh = 0.2 GB at both
    /// shares and the batches of the test above:
    ///
    /// K_agg = 0.2e9 + 2,717,908,992 = 2,917,908,992. K_disagg = (0.2e9 +
    /// 301,989,888) + (0.2e9 + 2,038,431,744) = 2,740,421,632. The
    /// difference is −177,487,360 = 0.2e9 − 377,487,360: disaggregation
    /// needs less memory.
    #[test]
    fn a_small_fixed_overhead_favours_disaggregation() {
        let gpu = GpuSpec {
            hbm_bytes: 24.0e9,
            sm_count: None,
        };
        let response = plan(&request(gpu, vec![both_ways("small", (0.2e9, 0.2e9))])).unwrap();
        let comparison = response.models[0].comparison.unwrap();
        assert_eq!(comparison.aggregated_bytes, 2_917_908_992.0);
        assert_eq!(comparison.disaggregated_bytes, 2_740_421_632.0);
        assert_eq!(comparison.difference_bytes, -177_487_360.0);
        assert_eq!(comparison.saved_fixed_overhead_bytes, 0.2e9);
        assert_eq!(comparison.extra_kv_bytes, 377_487_360.0);
        assert!(!comparison.aggregation_needs_less_memory);
        // The difference of the totals and the difference of the terms
        // agree.
        assert_eq!(
            comparison.saved_fixed_overhead_bytes - comparison.extra_kv_bytes,
            comparison.difference_bytes
        );
    }

    /// When one deployment cannot be served there is nothing to compare:
    /// the response says which and why, the packing of that deployment
    /// lists the model, and the other packing places it. Here the curves
    /// have no prefill time, so there is no prefill worker.
    #[test]
    fn a_comparison_needs_both_deployments() {
        let mut one_way = both_ways("one-way", (7.0e9, 8.0e9));
        let mut file = super::super::curves::ShareCurvesFile::from(one_way.curves.clone());
        for entry in &mut file.shares {
            entry.prefill_chunk_s = None;
        }
        one_way.curves = ShareCurves::try_from(file).unwrap();
        let gpu = GpuSpec {
            hbm_bytes: 24.0e9,
            sm_count: None,
        };
        let response = plan(&request(gpu, vec![one_way])).unwrap();
        let sized = &response.models[0];
        assert_eq!(sized.comparison, None);
        let reason = sized.comparison_unavailable.as_deref().unwrap();
        assert!(
            reason.starts_with("the prefill worker has no admissible share")
                && reason.contains("missing prefill_chunk_s"),
            "{reason}"
        );

        let [aggregated, disaggregated] = response.packings.as_slice() else {
            panic!("two packings");
        };
        assert!(aggregated.all_placed);
        assert_eq!(aggregated.gpu_count, 1);
        assert!(!disaggregated.all_placed);
        assert_eq!(disaggregated.gpu_count, 0);
        let [unplaced] = disaggregated.unplaced.as_slice() else {
            panic!("one model is not placed");
        };
        assert_eq!(
            (
                unplaced.model.as_str(),
                unplaced.deployment,
                unplaced.worker
            ),
            ("one-way", Deployment::Disaggregated, WorkerKind::Prefill)
        );
        assert_eq!(
            unplaced.blocking_check.as_deref(),
            Some("missing_measurement")
        );
    }

    /// A model that cannot be placed is named with what blocks it, and the
    /// rest of the fleet is packed.
    ///
    /// - `overpack`: no admissible share.
    /// - `too-big`: admissible, with 200 GiB + 679,477,248 =
    ///   215,427,842,048 bytes, more than the 103,079,215,104 of a GPU.
    #[test]
    fn a_model_that_cannot_be_placed_is_named_and_the_rest_is_packed() {
        let response = plan(&request(
            GPU_96_GIB,
            vec![
                qwen3_4b_model("overpack", &[0.15]),
                qwen3_4b_model("fits", &[0.15, 0.20]),
                single_share_engine("too-big", 0.1, 200.0 * GIB),
            ],
        ))
        .unwrap();
        let packing = only_packing(&response);
        assert!(!packing.all_placed);
        assert_eq!(packing.gpu_count, 1);
        assert_eq!(
            placed(&pool(packing, Pool::Aggregated).gpus[0]),
            [("fits", 0, WorkerKind::Aggregated, 200)]
        );

        let [overpack, too_big] = packing.unplaced.as_slice() else {
            panic!("two models are not placed: {:?}", packing.unplaced);
        };
        assert_eq!(overpack.model, "overpack");
        assert_eq!(
            overpack.blocking_check.as_deref(),
            Some("mean_time_to_violation_s")
        );
        assert_eq!(too_big.model, "too-big");
        assert_eq!(too_big.blocking_check.as_deref(), Some("gpu_memory_bytes"));
        assert_eq!(
            too_big.reason,
            "every admissible share needs more memory than one GPU has: the least is \
             215427842048 bytes at share 0.100, and gpu.hbm_bytes is 103079215104"
        );
        // The sizing of a model that is not placed is still reported.
        assert_eq!(response.models.len(), 3);
        assert!(
            response.models[0]
                .aggregated
                .as_ref()
                .unwrap()
                .options
                .is_empty()
        );
        assert_eq!(
            response.models[2]
                .aggregated
                .as_ref()
                .unwrap()
                .options
                .len(),
            1
        );
    }

    /// A fleet that cannot be read is an error that says what to change.
    #[test]
    fn a_fleet_that_cannot_be_read_is_refused() {
        let fleet = |models| request(GPU_96_GIB, models);
        let error = message(plan(&fleet(Vec::new())));
        assert!(error.contains("at least one model"), "{error}");

        let error = message(plan(&fleet(vec![
            single_share_engine("a", 0.1, GIB),
            single_share_engine("a", 0.2, GIB),
        ])));
        assert!(
            error.contains("models[1].name \"a\" is used by an earlier model"),
            "{error}"
        );

        let error = message(plan(&fleet(vec![single_share_engine(" ", 0.1, GIB)])));
        assert!(
            error.contains("models[0].name must not be empty"),
            "{error}"
        );

        let error = message(plan(&fleet(vec![ModelRequest {
            replicas: 0,
            ..single_share_engine("a", 0.1, GIB)
        }])));
        assert!(error.contains("replicas must be at least 1"), "{error}");

        let error = message(plan(&fleet(vec![ModelRequest {
            replicas: 60_000,
            ..single_share_engine("a", 0.1, GIB)
        }])));
        assert!(error.contains("at most 100000 are packed"), "{error}");

        let error = message(plan(&PlanRequest {
            schema: "aisim-colocation-plan-request/v0".to_owned(),
            ..fleet(vec![single_share_engine("a", 0.1, GIB)])
        }));
        assert!(error.contains("schema must be"), "{error}");

        let error = message(plan(&PlanRequest {
            gpu: GpuSpec {
                hbm_bytes: 0.0,
                sm_count: None,
            },
            ..fleet(vec![single_share_engine("a", 0.1, GIB)])
        }));
        assert!(error.contains("gpu.hbm_bytes"), "{error}");

        // An input the sizing refuses is reported with the model's name.
        let error = reliability_message(plan(&fleet(vec![
            single_share_engine("a", 0.1, GIB),
            ModelRequest {
                reliability: Some(one_hour()),
                ..single_share_engine("b", 0.1, GIB)
            },
        ])));
        assert!(
            error.starts_with("model \"b\": ") && error.contains("only to poisson arrivals"),
            "{error}"
        );
    }

    /// `plan_json` is `plan` behind a parser and a writer, and requests and
    /// responses survive a round trip unchanged. The fleet has every kind
    /// of entry: both pool modes' fields, an existing GPU, a compared
    /// model, a queueing pair and a model that is not placed.
    #[test]
    fn plan_json_matches_plan_and_round_trips() {
        let mut fleet = request(
            GpuSpec {
                hbm_bytes: 100.0e9,
                sm_count: Some(148),
            },
            vec![
                both_ways("both", (7.0e9, 8.0e9)),
                coupled_model(),
                round_model("round", 3),
                qwen3_4b_model("fits", &[0.15, 0.20]),
                qwen3_4b_model("overpack", &[0.15]),
            ],
        );
        fleet.existing_gpus = vec![existing("gpu-a", Pool::Decode, &[(0.5, 35.0)])];

        let request_json = serde_json::to_string(&fleet).unwrap();
        assert_eq!(
            serde_json::from_str::<PlanRequest>(&request_json).unwrap(),
            fleet
        );
        let response_json = plan_json(&request_json).unwrap();
        let response: PlanResponse = serde_json::from_str(&response_json).unwrap();
        assert_eq!(response, plan(&fleet).unwrap());
        assert_eq!(serde_json::to_string(&response).unwrap(), response_json);

        assert_eq!(response.schema, PLAN_RESPONSE_SCHEMA);
        assert_eq!(response.gpu, fleet.gpu);
        assert_eq!(response.packings.len(), 2);
        // The SM count of the request reaches every report: ⌈0.2 × 148⌉ = 30.
        let sizing = response.models[3].aggregated.as_ref().unwrap();
        let report = sizing
            .shares
            .iter()
            .find(|report| report.share == sizing.options[0])
            .unwrap();
        assert_eq!(report.sm_count, Some(30));

        // The same request gives the same bytes.
        assert_eq!(plan_json(&request_json).unwrap(), response_json);
    }

    /// A request written by hand with only the required fields. Defaults:
    /// separate pools, one replica, no existing GPU, nominal sizing.
    #[test]
    fn a_minimal_hand_written_plan_request_is_read() {
        let request = json!({
            "schema": "aisim-colocation-plan-request/v1",
            "gpu": {"hbm_bytes": 100.0e9},
            "models": [{
                "name": "round",
                "deployment": "disaggregated",
                "curves": {
                    "schema": "aisim-share-curves/v1",
                    "identity": {"model": "test-model", "hardware": "test-gpu"},
                    "workload": {"isl": 900, "osl": 100, "chunk_tokens": 900},
                    "kv_bytes_per_token": 1.0e6,
                    "shares": [
                        {"phi": 0.4, "fixed_overhead_bytes": 10.0e9, "prefill_chunk_s": 0.02,
                         "batch": [1, 128], "decode_real_s": [0.0193, 0.0193]},
                        {"phi": 0.2, "fixed_overhead_bytes": 10.0e9, "prefill_chunk_s": 0.05,
                         "batch": [1, 128], "decode_real_s": [0.0493, 0.0493]},
                    ],
                },
                "sla": {"rate_rps": 10.0, "ttft_max_s": 1.0, "itl_max_s": 0.1},
                "arrivals": "deterministic",
            }],
        });
        let response: Value =
            serde_json::from_str(&plan_json(&request.to_string()).unwrap()).unwrap();
        assert_eq!(response["schema"], "aisim-colocation-plan/v1");
        assert_eq!(response["pools"], "separate");
        assert_eq!(response["models"][0]["replicas"], json!(1));
        let packing = &response["packings"][0];
        assert_eq!(packing["all_placed"], json!(true));
        assert_eq!(packing["gpu_count"], json!(2));
        assert_eq!(packing["gpu_count_lower_bound"], json!(2));
        assert!(packing.get("compare_models_as").is_none());
        assert!(packing.get("unplaced").is_none());
        assert_eq!(packing["pools"][0]["pool"], "prefill");
        assert_eq!(packing["pools"][1]["pool"], "decode");
        let worker = &packing["pools"][1]["gpus"][0]["workers"][0];
        assert_eq!(worker["model"], "round");
        assert_eq!(worker["worker"], "decode");
        assert_eq!(worker["share"], json!(0.2));
        assert!(worker.get("share_per_mille").is_none());
        assert_eq!(worker["memory_bytes"], json!(60.0e9));
        assert_eq!(worker["handoff_rate_rps"], json!(10.0));
        // What to configure is in the report of that share.
        let report = response["models"][0]["decode"][0]["shares"]
            .as_array()
            .unwrap()
            .iter()
            .find(|report| report["share"] == json!(0.2))
            .unwrap();
        assert_eq!(report["memory"]["kv_cache_bytes"], json!(50.0e9));
        assert_eq!(report["decode_batch"], json!(50));
    }

    /// An unknown field of a plan request is refused wherever it is, with
    /// its path.
    #[test]
    fn unknown_fields_of_a_plan_request_are_refused_with_their_path() {
        let mut fleet = request(GPU_100_GB, vec![round_model("round", 1)]);
        fleet.existing_gpus = vec![existing("gpu-a", Pool::Decode, &[(0.5, 35.0)])];
        let fleet: Value = serde_json::to_value(fleet).unwrap();
        assert!(plan_json(&fleet.to_string()).is_ok());

        let cases = [
            ("", "objective", "objective"),
            ("/gpu", "count", "gpu"),
            ("/existing_gpus/0", "node", "existing_gpus[0]"),
            (
                "/existing_gpus/0/residents/0",
                "model",
                "existing_gpus[0].residents[0]",
            ),
            ("/models/0", "replica", "models[0]"),
            ("/models/0/sla", "p99_ttft_s", "models[0].sla"),
            ("/models/0/curves/workload", "batch", "models[0].curves"),
        ];
        for (pointer, field, path) in cases {
            let mut request = fleet.clone();
            request
                .pointer_mut(pointer)
                .and_then(Value::as_object_mut)
                .unwrap_or_else(|| panic!("no object at {pointer}"))
                .insert(field.to_owned(), json!(1));
            let error = message(plan_json(&request.to_string()));
            assert!(error.starts_with("plan request: "), "{error}");
            assert!(error.contains(field) && error.contains(path), "{error}");
        }

        // A value outside an enumeration is named with its field.
        let mut request = fleet.clone();
        request["pools"] = json!("per_model");
        let error = message(plan_json(&request.to_string()));
        assert!(
            error.contains("pools") && error.contains("per_model"),
            "{error}"
        );
        let mut request = fleet;
        request["models"][0]["deployment"] = json!("both");
        let error = message(plan_json(&request.to_string()));
        assert!(error.contains("models[0].deployment"), "{error}");
    }

    /// Packing invariants on random fleets: every packing passes both
    /// per-GPU tests on every GPU, places every worker of every placeable
    /// model exactly once with one of its options, opens no empty GPU, and
    /// never uses fewer GPUs than its lower bound.
    ///
    /// The oracle is independent of the packer: it recomputes each GPU's
    /// totals from the residents and the placed workers in the response.
    #[test]
    fn random_fleets_keep_the_packing_invariants() {
        const SHARES: [f64; 7] = [0.1, 0.2, 0.25, 0.4, 0.5, 0.8, 1.0];
        let mut rng = StdRng::seed_from_u64(0x00C0_10CA);
        let mut moved_up = 0_usize;
        let mut above_bound = 0_usize;
        let mut unplaced_models = 0_usize;
        let mut coupled_decodes = 0_usize;

        for fleet_index in 0..150 {
            let capacity_bytes = f64::from(rng.random_range(30_u32..=120)) * GB;
            let mut models = Vec::new();
            for model_index in 0..rng.random_range(1_usize..=5) {
                let mut entries = Vec::new();
                for phi in SHARES {
                    if rng.random_bool(0.6) {
                        let prefill_s = rng.random_range(0.01..0.3);
                        let decode_real_s = rng.random_range(0.004..0.07);
                        entries.push(ShareCurveEntry {
                            phi,
                            fixed_overhead_bytes: rng.random_range(1.0..25.0) * GB,
                            prefill_chunk_s: Some(prefill_s),
                            batch: vec![1, 128],
                            mixed_s: Some(vec![prefill_s; 2]),
                            decode_gpu_s: Some(vec![0.8 * decode_real_s; 2]),
                            decode_real_s: Some(vec![decode_real_s; 2]),
                        });
                    }
                }
                if entries.is_empty() {
                    continue;
                }
                let deployment = match rng.random_range(0..3) {
                    0 => DeploymentMode::Aggregated,
                    1 => DeploymentMode::Disaggregated,
                    _ => DeploymentMode::Compare,
                };
                let mut model = model(
                    &format!("model-{model_index}"),
                    deployment,
                    curves(
                        round_workload(),
                        rng.random_range(0.1..1.0) * ROUND_GAMMA,
                        entries,
                    ),
                    sla(rng.random_range(0.5..8.0), 1.0, 0.05),
                );
                model.replicas = rng.random_range(1..=4);
                if rng.random_bool(0.5) {
                    model.arrivals = ArrivalProcess::Poisson;
                    model.reliability =
                        Some(ReliabilityTarget::MeanTimeToViolation { tau_min_s: 60.0 });
                }
                models.push(model);
            }
            if models.is_empty() {
                continue;
            }
            let mut fleet = request(
                GpuSpec {
                    hbm_bytes: capacity_bytes,
                    sm_count: None,
                },
                models,
            );
            if rng.random_bool(0.5) {
                fleet.pools = PoolMode::Shared;
            }
            for _ in 0..rng.random_range(0..3) {
                let pool = match (fleet.pools, rng.random_range(0..3)) {
                    (PoolMode::Shared, _) => Pool::Shared,
                    (PoolMode::Separate, 0) => Pool::Aggregated,
                    (PoolMode::Separate, 1) => Pool::Prefill,
                    (PoolMode::Separate, _) => Pool::Decode,
                };
                let residents = (0..rng.random_range(0..3))
                    .map(|_| Resident {
                        share: share(SHARES[rng.random_range(0..4)]),
                        memory_bytes: rng.random_range(0.05..0.3) * capacity_bytes,
                    })
                    .collect();
                fleet.existing_gpus.push(ExistingGpu {
                    name: None,
                    pool,
                    residents,
                });
            }

            let response =
                plan(&fleet).unwrap_or_else(|error| panic!("fleet {fleet_index}: {error}"));
            let capacity = capacity_bytes.floor() as u64;
            for packing in &response.packings {
                let mut lower_bound = 0;
                let mut gpu_count = 0;
                let mut seen = std::collections::BTreeSet::new();
                for pool in &packing.pools {
                    assert!(
                        pool.gpu_count_lower_bound <= pool.gpu_count,
                        "fleet {fleet_index}"
                    );
                    assert_eq!(
                        pool.gpu_count_lower_bound,
                        pool.compute_lower_bound.max(pool.memory_lower_bound)
                    );
                    above_bound += usize::from(pool.gpu_count_lower_bound < pool.gpu_count);
                    lower_bound += pool.gpu_count_lower_bound;
                    gpu_count += pool.gpu_count;
                    for (index, gpu) in pool.gpus.iter().enumerate() {
                        assert_eq!(gpu.index, index as u64);
                        assert!(
                            gpu.existing || !gpu.workers.is_empty(),
                            "an empty GPU was opened"
                        );
                        // Both per-GPU tests, recomputed from the response.
                        let per_mille: u64 = gpu
                            .residents
                            .iter()
                            .map(|resident| u64::from(resident.share.per_mille()))
                            .chain(
                                gpu.workers
                                    .iter()
                                    .map(|worker| u64::from(worker.share.per_mille())),
                            )
                            .sum();
                        let bytes: u64 = gpu
                            .residents
                            .iter()
                            .map(|resident| resident.memory_bytes.ceil() as u64)
                            .chain(
                                gpu.workers
                                    .iter()
                                    .map(|worker| worker.memory_bytes.ceil() as u64),
                            )
                            .sum();
                        assert!(
                            per_mille <= 1000,
                            "fleet {fleet_index}: {per_mille} per mille"
                        );
                        assert!(bytes <= capacity, "fleet {fleet_index}: {bytes} bytes");
                        assert_eq!(occupancy(gpu), (per_mille, bytes));

                        for worker in &gpu.workers {
                            assert!(
                                seen.insert((worker.model.clone(), worker.replica, worker.worker)),
                                "fleet {fleet_index}: {worker:?} is placed twice"
                            );
                            moved_up += usize::from(worker.moved_up_curve);
                            // The worker was placed with one of its options.
                            let sized = response
                                .models
                                .iter()
                                .find(|model| model.name == worker.model)
                                .unwrap();
                            let sizings: Vec<&WorkerSizing> = match worker.worker {
                                WorkerKind::Aggregated => sized.aggregated.iter().collect(),
                                WorkerKind::Prefill => sized.prefill.iter().collect(),
                                WorkerKind::Decode => sized.decode.iter().collect(),
                            };
                            coupled_decodes += usize::from(
                                worker.worker == WorkerKind::Decode && sizings.len() > 1,
                            );
                            assert!(
                                sizings.iter().any(|sizing| {
                                    sizing.options_with_memory().any(|(share, memory_bytes)| {
                                        share == worker.share
                                            && memory_bytes == worker.memory_bytes
                                            && sizing.handoff.map(|handoff| handoff.rate_rps)
                                                == worker.handoff_rate_rps
                                    })
                                }),
                                "fleet {fleet_index}: {worker:?} is not an option"
                            );
                        }
                    }
                }
                assert_eq!(packing.gpu_count, gpu_count);
                assert_eq!(packing.gpu_count_lower_bound, lower_bound);
                assert!(packing.gpu_count_lower_bound <= packing.gpu_count);
                assert_eq!(packing.all_placed, packing.unplaced.is_empty());
                unplaced_models += packing.unplaced.len();

                // Every model is placed whole or named as not placed.
                for model in &fleet.models {
                    let deployment = match (model.deployment, packing.compare_models_as) {
                        (DeploymentMode::Aggregated, _) => Deployment::Aggregated,
                        (DeploymentMode::Disaggregated, _) => Deployment::Disaggregated,
                        (DeploymentMode::Compare, as_deployment) => as_deployment.unwrap(),
                    };
                    let kinds: &[WorkerKind] = match deployment {
                        Deployment::Aggregated => &[WorkerKind::Aggregated],
                        Deployment::Disaggregated => &[WorkerKind::Prefill, WorkerKind::Decode],
                    };
                    let not_placed = packing
                        .unplaced
                        .iter()
                        .any(|unplaced| unplaced.model == model.name);
                    let workers = seen
                        .iter()
                        .filter(|(name, _, _)| *name == model.name)
                        .count();
                    let expected = if not_placed {
                        0
                    } else {
                        kinds.len() * model.replicas as usize
                    };
                    assert_eq!(workers, expected, "fleet {fleet_index}: {}", model.name);
                    if !not_placed {
                        for replica in 0..model.replicas {
                            for &kind in kinds {
                                assert!(seen.contains(&(model.name.clone(), replica, kind)));
                            }
                        }
                    }
                }
            }
        }
        // The fleets reach the cases the invariants are about.
        assert!(moved_up > 0, "no worker moved up its curve");
        assert!(above_bound > 0, "every packing met its lower bound");
        assert!(unplaced_models > 0, "every model was placed");
        assert!(
            coupled_decodes > 0,
            "no decode worker followed a queueing prefill"
        );
    }

    /// A replica is an independent copy with its own stream: every replica
    /// carries the model's full rate, and a disaggregated replica is one
    /// prefill worker paired with one decode worker.
    ///
    /// The round model at R = 10 requests/s with three replicas is sized
    /// exactly as with one: the decode batch is ⌈10 × 100 × 0.0493⌉ = 50
    /// for each replica. Splitting one stream would give ⌈3.33 × 4.93⌉ = 17,
    /// and pooling three would give ⌈30 × 4.93⌉ = 148. Under Poisson
    /// arrivals each decode worker is handed 1 / T_p of its own prefill
    /// worker's share, again whatever the replica count.
    #[test]
    fn every_replica_carries_the_full_rate_of_its_model() {
        let sizing = |fleet: &PlanResponse| {
            let model = &fleet.models[0];
            (
                model.aggregated.clone(),
                model.prefill.clone(),
                model.decode.clone(),
            )
        };
        let workers = |fleet: &PlanResponse, pool_kind: Pool| -> Vec<PlacedWorker> {
            pool(only_packing(fleet), pool_kind)
                .gpus
                .iter()
                .flat_map(|gpu| gpu.workers.clone())
                .collect()
        };

        let one = plan(&request(GPU_100_GB, vec![round_model("round", 1)])).unwrap();
        let three = plan(&request(GPU_100_GB, vec![round_model("round", 3)])).unwrap();
        assert_eq!(sizing(&one), sizing(&three));
        assert_eq!((one.models[0].replicas, three.models[0].replicas), (1, 3));

        // Three prefill workers and three decode workers, paired by replica.
        let prefill = workers(&three, Pool::Prefill);
        let decode = workers(&three, Pool::Decode);
        let replicas = |workers: &[PlacedWorker]| -> Vec<u32> {
            workers.iter().map(|worker| worker.replica).collect()
        };
        assert_eq!(replicas(&prefill), [0, 1, 2]);
        assert_eq!(replicas(&decode), [0, 1, 2]);
        assert!(
            decode
                .iter()
                .all(|worker| worker.handoff_rate_rps == Some(10.0))
        );
        // Replica 0 keeps its smallest share: 50 sequences, as with one
        // replica.
        assert_eq!(report(&three, &decode[0]).decode_batch, Some(50));
        assert_eq!(
            report(&one, &workers(&one, Pool::Decode)[0]).decode_batch,
            Some(50)
        );

        // Poisson arrivals: each decode worker follows its own prefill
        // worker, at 1 / 0.05 s = 20 requests/s.
        let queueing_pair = |replicas| ModelRequest {
            replicas,
            ..coupled_model()
        };
        let one = plan(&request(GPU_100_GB, vec![queueing_pair(1)])).unwrap();
        let two = plan(&request(GPU_100_GB, vec![queueing_pair(2)])).unwrap();
        assert_eq!(sizing(&one), sizing(&two));
        let prefill = workers(&two, Pool::Prefill);
        let decode = workers(&two, Pool::Decode);
        assert_eq!((prefill.len(), decode.len()), (2, 2));
        for (prefill_worker, decode_worker) in prefill.iter().zip(&decode) {
            assert_eq!(prefill_worker.replica, decode_worker.replica);
            assert_eq!(prefill_worker.share, share(0.2));
            assert_eq!(decode_worker.handoff_rate_rps, Some(20.0));
        }
    }

    /// A plan needs both SLA ceilings for every deployment, and names the
    /// model and the field when one is absent. A disaggregated pair is
    /// refused even when no prefill share is admissible, which is when its
    /// decode worker is not sized (here TTFT_max = 1 ms under Poisson
    /// arrivals, below every prefill time).
    #[test]
    fn a_plan_requires_both_sla_ceilings() {
        let gpu = GpuSpec {
            hbm_bytes: 100.0e9,
            sm_count: None,
        };
        for deployment in [
            DeploymentMode::Aggregated,
            DeploymentMode::Disaggregated,
            DeploymentMode::Compare,
        ] {
            for field in ["ttft_max_s", "itl_max_s"] {
                let mut one = round_model("one", 1);
                one.deployment = deployment;
                match field {
                    "ttft_max_s" => one.sla.ttft_max_s = None,
                    _ => one.sla.itl_max_s = None,
                }
                let error = plan(&request(gpu, vec![one])).unwrap_err().to_string();
                assert!(
                    error.starts_with(&format!(
                        "invalid co-location input: model \"one\": sla.{field} is required for "
                    )),
                    "{deployment:?}: {error}"
                );
            }
        }

        let mut no_prefill_share = queueing(round_model("one", 1));
        no_prefill_share.sla.ttft_max_s = Some(0.001);
        let response = plan(&request(gpu, vec![no_prefill_share.clone()])).unwrap();
        assert_eq!(
            response.packings[0].unplaced[0].blocking_check.as_deref(),
            Some("queue_ceiling")
        );
        no_prefill_share.sla.itl_max_s = None;
        assert_eq!(
            plan(&request(gpu, vec![no_prefill_share]))
                .unwrap_err()
                .to_string(),
            "invalid co-location input: model \"one\": sla.itl_max_s is required for a \
             disaggregated deployment"
        );
    }
}
