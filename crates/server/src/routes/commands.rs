//! `POST /v1/commands` — first slice of the linear command executor.
//!
//! Accepts exactly two `image.resize@1` stages chained through committed
//! artifact ids. Descriptors come from the server-owned command-block catalog
//! and stage work reuses `run_image_op_units`: no manifest, no generic
//! executor, no new capability claim, no new process-global state. The
//! accepted plan and idempotency claim live under `<data_dir>/commands/…` and
//! the job copy under `<data_dir>/jobs/{job_id}/command.json`, so a retry
//! replays from disk and no 202 precedes durability.

// size-allow: 1050

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use honkbox_api_types::{
    BlockDescriptor, BlockEffect, BlockValue, CommandInput, CommandPlanInput, CommandPlanRequest,
    CommandPlanScenario, CommandRequest, CommandResponse, CommandStage, ImageOpCommand,
    ImageOpResize, OpenAiError,
};
use honkbox_residency::{Demand, ResourceKind};
use salvo::http::{HeaderMap, StatusCode};
use salvo::prelude::{Depot, Json, Request, Response};
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest as _, Sha256};

use super::command_blocks;
use super::command_plan;
use super::commands_exec::{
    CommandExecDeps, ResolvedCommand, ResolvedScenarioRef, ResolvedStage, execute_command,
};
use super::image_ops_dedup::sha256_hex;
use super::middleware::consumer_id;
use super::openai_constraints::openai_error_response;
use super::stage_admission;
use super::{
    AppConfig,
    chat_prep::{admit_then_register, with_job_id},
};
use crate::jobs::{self, AdmissionOutcome, parse_size};
use crate::jobs_registry::{self, JobKind};
use crate::salvo_support::{config, json, respond};

const MAX_KEY_CHARS: usize = 128;
const MAX_LINEAR_STAGES: usize = 8;
const CLAIM_WAIT_MS: u64 = 500;

pub(crate) type Rejection = (StatusCode, String, Option<&'static str>);

/// Durable idempotency claim. `create_new` on `request.json` gives exactly one
/// submitter ownership of a `(consumer, key)` pair.
#[derive(Debug, Serialize, Deserialize)]
struct Claim {
    command_sha256: String,
    plan_sha256: String,
    request: CommandRequest,
}

/// The replayable accepted/final response next to the claim.
#[derive(Debug, Serialize, Deserialize)]
struct Accepted {
    command_sha256: String,
    response: CommandResponse,
}

#[allow(clippy::large_enum_variant)]
enum Reservation {
    Execute,
    Replay(CommandResponse),
    Conflict,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

fn bad(code: &'static str, message: impl Into<String>) -> Rejection {
    (StatusCode::BAD_REQUEST, message.into(), Some(code))
}

fn canonical_digest(value: &serde_json::Value) -> String {
    let bytes = serde_json::to_vec(&command_blocks::canonical(value)).unwrap_or_default();
    sha256_hex(&Sha256::digest(bytes))
}

/// Canonical command hash: the executable command payload only (`request_id`,
/// `Idempotency-Key`, and `client` never affect the digest).
fn canonical_command_hash(req: &CommandRequest) -> String {
    canonical_digest(&json!({
        "stages": &req.stages,
        "scenario": &req.scenario,
        "inputs": &req.inputs,
        "plan": &req.plan,
    }))
}

fn block_resource_kind(block: &BlockDescriptor) -> ResourceKind {
    if block.effects.contains(&BlockEffect::GpuWork) {
        ResourceKind::Sd
    } else {
        ResourceKind::Cpu
    }
}

#[allow(clippy::too_many_lines)]
fn validate_stage_params(
    index: usize,
    block: &BlockDescriptor,
    stage: &CommandStage,
) -> Result<(), Rejection> {
    match block.id.as_str() {
        "image.generate" => {
            if index != 0 || !stage.inputs.is_empty() {
                return Err(bad(
                    "unsupported_command_shape",
                    "image.generate must be the first stage with no upstream inputs",
                ));
            }
            match stage.params.get("prompt") {
                Some(BlockValue::Text { value }) if !value.trim().is_empty() => {}
                _ => {
                    return Err(bad(
                        "invalid_command_request",
                        format!("stage {index} image.generate requires non-empty text prompt"),
                    ));
                }
            }
            if let Some(BlockValue::Text { value }) = stage.params.get("size") {
                let (w, h) = parse_size(value)
                    .map_err(|err| bad("command_limit_exceeded", format!("size: {err}")))?;
                let max = block.limits.max_edge_px.unwrap_or(2048);
                if w > max || h > max {
                    return Err(bad(
                        "command_limit_exceeded",
                        format!("stage {index} size {w}x{h} exceeds {max}px"),
                    ));
                }
            }
            if let Some(BlockValue::U64 { value }) = stage.params.get("steps") {
                let max = u64::from(block.limits.max_steps.unwrap_or(100));
                if *value == 0 || *value > max {
                    return Err(bad(
                        "command_limit_exceeded",
                        format!("stage {index} steps {value} out of 1..={max}"),
                    ));
                }
            }
            if let Some(BlockValue::Number { value }) = stage.params.get("cfg_scale") {
                let max = block.limits.max_cfg.unwrap_or(30.0);
                if *value < 1.0 || *value > max {
                    return Err(bad(
                        "command_limit_exceeded",
                        format!("stage {index} cfg_scale {value} out of 1.0..={max}"),
                    ));
                }
            }
            Ok(())
        }
        "image.resize" => {
            if stage.inputs.len() != 1 {
                return Err(bad(
                    "unsupported_command_shape",
                    format!("stage {index} image.resize must have exactly one input"),
                ));
            }
            validate_chain_input(index, &stage.inputs[0], true)?;
            let (w, h) = if let Some(op) = &stage.op {
                match op {
                    ImageOpCommand::Resize(ImageOpResize { width, height }) => {
                        (u64::from(*width), u64::from(*height))
                    }
                    _ => {
                        return Err(bad(
                            "unsupported_command_stage",
                            format!("stage {index} image.resize only accepts resize op"),
                        ));
                    }
                }
            } else {
                let w = match stage.params.get("width") {
                    Some(BlockValue::U64 { value }) => *value,
                    _ => {
                        return Err(bad(
                            "invalid_command_request",
                            format!("stage {index} image.resize requires width"),
                        ));
                    }
                };
                let h = match stage.params.get("height") {
                    Some(BlockValue::U64 { value }) => *value,
                    _ => {
                        return Err(bad(
                            "invalid_command_request",
                            format!("stage {index} image.resize requires height"),
                        ));
                    }
                };
                (w, h)
            };
            let max_edge = u64::from(block.limits.max_edge_px.unwrap_or(8192));
            let max_pixels = block.limits.max_total_pixels.unwrap_or(16_777_216);
            if w == 0 || h == 0 || w > max_edge || h > max_edge || w.saturating_mul(h) > max_pixels
            {
                return Err(bad(
                    "command_limit_exceeded",
                    format!("stage {index} resize {w}x{h} exceeds bounds"),
                ));
            }
            Ok(())
        }
        "image.edit" => {
            if stage.inputs.len() != 1 {
                return Err(bad(
                    "unsupported_command_shape",
                    format!("stage {index} image.edit must have exactly one input"),
                ));
            }
            validate_chain_input(index, &stage.inputs[0], false)?;
            match stage.params.get("prompt") {
                Some(BlockValue::Text { value }) if !value.trim().is_empty() => {}
                _ => {
                    return Err(bad(
                        "invalid_command_request",
                        format!("stage {index} image.edit requires non-empty text prompt"),
                    ));
                }
            }
            if let Some(BlockValue::Text { value }) = stage.params.get("size") {
                let (w, h) = parse_size(value)
                    .map_err(|err| bad("command_limit_exceeded", format!("size: {err}")))?;
                let max = block.limits.max_edge_px.unwrap_or(2048);
                if w > max || h > max {
                    return Err(bad(
                        "command_limit_exceeded",
                        format!("stage {index} edit size {w}x{h} exceeds {max}px"),
                    ));
                }
            }
            Ok(())
        }
        other => Err(bad(
            "unsupported_command_stage",
            format!("stage {index} block {other:?} is not executable in linear commands"),
        )),
    }
}

fn validate_chain_input(
    index: usize,
    input: &CommandInput,
    allow_data_uri: bool,
) -> Result<(), Rejection> {
    if index == 0 {
        let valid = match input {
            CommandInput::ArtifactId { .. } => true,
            CommandInput::DataUri(_) => allow_data_uri,
            CommandInput::Stage { .. } => false,
        };
        if !valid {
            return Err(bad(
                "unsupported_command_shape",
                "stage 0 must consume a committed artifact id or allowed inline input",
            ));
        }
        return Ok(());
    }
    let expected = u32::try_from(index - 1).unwrap_or(u32::MAX);
    if !matches!(input, CommandInput::Stage { stage } if *stage == expected) {
        return Err(bad(
            "unsupported_command_shape",
            format!(
                "linear stage {index} must consume stage {expected}'s committed output; branching is unsupported until the DAG scheduler lands"
            ),
        ));
    }
    Ok(())
}

fn stage_dimensions(stage: &CommandStage) -> (u32, u32) {
    if let Some(ImageOpCommand::Resize(ImageOpResize { width, height })) = &stage.op {
        return (*width, *height);
    }
    if let (Some(BlockValue::U64 { value: w }), Some(BlockValue::U64 { value: h })) =
        (stage.params.get("width"), stage.params.get("height"))
    {
        return (
            u32::try_from(*w).unwrap_or(1024),
            u32::try_from(*h).unwrap_or(1024),
        );
    }
    if let Some(BlockValue::Text { value }) = stage.params.get("size")
        && let Ok((w, h)) = parse_size(value)
    {
        return (w, h);
    }
    (512, 512)
}

fn resolve_linear_stages(
    command_sha256: String,
    scenario: Option<ResolvedScenarioRef>,
    stages: &[CommandStage],
) -> Result<ResolvedCommand, Rejection> {
    if stages.is_empty() || stages.len() > MAX_LINEAR_STAGES {
        return Err(bad(
            "unsupported_command_shape",
            format!("linear command must have 1..={MAX_LINEAR_STAGES} stages"),
        ));
    }
    let mut resolved_stages = Vec::with_capacity(stages.len());
    let mut gpu_stage_seen = false;
    let mut non_gpu_stage_seen = false;
    let mut peak_demand = Demand::default();
    for (index, stage) in stages.iter().enumerate() {
        let Some(block) = command_blocks::by_version(&stage.block, &stage.version) else {
            return Err(bad(
                "unknown_command_block",
                format!(
                    "stage {index} block {:?}@{} is not registered",
                    stage.block, stage.version
                ),
            ));
        };
        if let Some(pin) = stage.sha256.as_deref()
            && pin != block.sha256
        {
            return Err((
                StatusCode::CONFLICT,
                format!(
                    "stage {index} digest pin does not match {}@{}",
                    block.id, block.version
                ),
                Some("command_block_digest_mismatch"),
            ));
        }
        validate_stage_params(index, block, stage)?;
        let (w, h) = stage_dimensions(stage);
        let profile = stage_admission::resolve_stage_profile(&block.resource_profile, w, h)
            .map_err(|err| {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    err.to_string(),
                    Some("unknown_resource_profile"),
                )
            })?;
        let stage_demand = profile.demand();
        peak_demand.gpu_slots = peak_demand.gpu_slots.max(stage_demand.gpu_slots);
        peak_demand.vram_bytes = peak_demand.vram_bytes.max(stage_demand.vram_bytes);
        peak_demand.ram_bytes = peak_demand.ram_bytes.max(stage_demand.ram_bytes);
        peak_demand.cpu_threads = peak_demand.cpu_threads.max(stage_demand.cpu_threads);
        let kind = block_resource_kind(block);
        if kind == ResourceKind::Sd {
            gpu_stage_seen = true;
        } else {
            non_gpu_stage_seen = true;
        }
        let step_id = stage.id.clone().unwrap_or_else(|| format!("stage_{index}"));
        resolved_stages.push(ResolvedStage {
            index: u32::try_from(index).unwrap_or(u32::MAX),
            step_id,
            block: block.id.clone(),
            version: block.version.clone(),
            block_sha256: block.sha256.clone(),
            resource_profile: block.resource_profile.clone(),
            profile_sha256: profile.sha256,
            resource_kind: kind,
            op: stage.op.clone(),
            params: stage.params.clone(),
            inputs: stage.inputs.clone(),
        });
    }
    let lease_kind = if gpu_stage_seen {
        ResourceKind::Sd
    } else {
        ResourceKind::Cpu
    };
    let mut warnings = Vec::new();
    if gpu_stage_seen && non_gpu_stage_seen {
        warnings.push(
            "p0_scheduling_ceiling: ResourceKind::Sd lease held across CPU image.resize stage"
                .to_owned(),
        );
    }
    let plan_sha256 = canonical_digest(&json!({
        "scenario": &scenario,
        "stages": &resolved_stages,
    }));
    Ok(ResolvedCommand {
        command_sha256,
        plan_sha256,
        scenario,
        stages: resolved_stages,
        warnings,
        lease_kind,
        demand: peak_demand,
    })
}

#[allow(clippy::too_many_lines)]
fn expand_scenario(
    command_sha256: String,
    scenario_req: &CommandPlanScenario,
    inputs: &BTreeMap<String, BlockValue>,
) -> Result<ResolvedCommand, Rejection> {
    let Some(descriptor) =
        command_blocks::by_scenario_version(&scenario_req.id, &scenario_req.version)
    else {
        return Err((
            StatusCode::NOT_FOUND,
            format!(
                "scenario {}@{} is not registered",
                scenario_req.id, scenario_req.version
            ),
            Some("unknown_scenario_version"),
        ));
    };
    if let Some(pin) = scenario_req.sha256.as_deref()
        && pin != descriptor.sha256
    {
        return Err((
            StatusCode::CONFLICT,
            format!(
                "scenario {}@{} digest pin mismatch",
                descriptor.id, descriptor.version
            ),
            Some("command_scenario_digest_mismatch"),
        ));
    }
    if descriptor.id != "image.refine" || descriptor.version != "1" {
        return Err(bad(
            "unsupported_command_stage",
            format!(
                "scenario {}@{} has no linear executor",
                descriptor.id, descriptor.version
            ),
        ));
    }
    let prompt = inputs.get("prompt").cloned().ok_or_else(|| {
        bad(
            "command_required_input_missing",
            "scenario image.refine@1 requires prompt",
        )
    })?;
    let width = inputs.get("width").cloned().ok_or_else(|| {
        bad(
            "command_required_input_missing",
            "scenario image.refine@1 requires width",
        )
    })?;
    let height = inputs.get("height").cloned().ok_or_else(|| {
        bad(
            "command_required_input_missing",
            "scenario image.refine@1 requires height",
        )
    })?;
    let edit_prompt = inputs
        .get("edit_prompt")
        .cloned()
        .unwrap_or_else(|| prompt.clone());
    let mut gen_params = BTreeMap::new();
    gen_params.insert("prompt".to_owned(), prompt);
    for key in [
        "model",
        "size",
        "seed",
        "steps",
        "cfg_scale",
        "output_format",
    ] {
        if let Some(val) = inputs.get(key) {
            gen_params.insert(key.to_owned(), val.clone());
        }
    }
    let mut resize_params = BTreeMap::new();
    resize_params.insert("width".to_owned(), width);
    resize_params.insert("height".to_owned(), height);
    if let Some(val) = inputs.get("output_format") {
        resize_params.insert("output_format".to_owned(), val.clone());
    }
    let mut edit_params = BTreeMap::new();
    edit_params.insert("prompt".to_owned(), edit_prompt);
    for key in ["model", "seed", "output_format"] {
        if let Some(val) = inputs.get(key) {
            edit_params.insert(key.to_owned(), val.clone());
        }
    }
    let stages = vec![
        CommandStage {
            id: Some("generate".to_owned()),
            block: "image.generate".to_owned(),
            version: "1".to_owned(),
            sha256: None,
            op: None,
            params: gen_params,
            inputs: Vec::new(),
        },
        CommandStage {
            id: Some("resize".to_owned()),
            block: "image.resize".to_owned(),
            version: "1".to_owned(),
            sha256: None,
            op: None,
            params: resize_params,
            inputs: vec![CommandInput::Stage { stage: 0 }],
        },
        CommandStage {
            id: Some("edit".to_owned()),
            block: "image.edit".to_owned(),
            version: "1".to_owned(),
            sha256: None,
            op: None,
            params: edit_params,
            inputs: vec![CommandInput::Stage { stage: 1 }],
        },
    ];
    resolve_linear_stages(
        command_sha256,
        Some(ResolvedScenarioRef {
            id: descriptor.id.clone(),
            version: descriptor.version.clone(),
            sha256: descriptor.sha256.clone(),
        }),
        &stages,
    )
}

fn resolve_from_plan(
    config: &AppConfig,
    command_sha256: String,
    plan_req: &CommandPlanRequest,
) -> Result<ResolvedCommand, Rejection> {
    let planned = command_plan::plan_request(config, plan_req)
        .map_err(|(status, msg, code)| (status, msg, Some(code)))?;
    if let Some(sc) = &plan_req.scenario {
        return expand_scenario(command_sha256, sc, &plan_req.inputs);
    }
    for (idx, stage) in planned.stages.iter().enumerate() {
        if idx == 0 {
            if !stage.depends_on.is_empty() {
                return Err(bad(
                    "unsupported_command_shape",
                    "first stage cannot depend on another stage",
                ));
            }
        } else {
            let prev = &planned.stages[idx - 1].step;
            if stage.depends_on.len() != 1 || stage.depends_on[0] != *prev {
                return Err(bad(
                    "unsupported_command_shape",
                    "branching or non-linear DAGs are unsupported until the DAG scheduler lands",
                ));
            }
        }
    }
    let mut stages = Vec::with_capacity(planned.stages.len());
    for (idx, planned_stage) in planned.stages.iter().enumerate() {
        let step = plan_req
            .steps
            .iter()
            .find(|s| s.id == planned_stage.step)
            .ok_or_else(|| {
                bad(
                    "invalid_command_request",
                    "planned step missing from request",
                )
            })?;
        let mut params = BTreeMap::new();
        let mut inputs = Vec::new();
        for (port, input) in &step.inputs {
            match input {
                CommandPlanInput::Value { value } => {
                    if port == "image" {
                        if let BlockValue::Artifact { artifact_id } = value {
                            inputs.push(CommandInput::ArtifactId {
                                artifact_id: artifact_id.clone(),
                            });
                        }
                    } else {
                        params.insert(port.clone(), value.clone());
                    }
                }
                CommandPlanInput::Ref { .. } => {
                    let prev = u32::try_from(idx.saturating_sub(1)).unwrap_or(0);
                    inputs.push(CommandInput::Stage { stage: prev });
                }
            }
        }
        stages.push(CommandStage {
            id: Some(step.id.clone()),
            block: step.block.clone(),
            version: step.version.clone(),
            sha256: step.sha256.clone(),
            op: None,
            params,
            inputs,
        });
    }
    resolve_linear_stages(command_sha256, None, &stages)
}

/// Validate and resolve a `CommandRequest` into an immutable linear command.
pub(crate) fn resolve_request(
    config: &AppConfig,
    req: &CommandRequest,
) -> Result<ResolvedCommand, Rejection> {
    let mode_count = usize::from(!req.stages.is_empty())
        + usize::from(req.scenario.is_some())
        + usize::from(req.plan.is_some());
    if mode_count != 1 {
        return Err(bad(
            "unsupported_command_shape",
            "supply exactly one of `stages`, `scenario`, or `plan`",
        ));
    }
    if req.scenario.is_none() && !req.inputs.is_empty() {
        return Err(bad(
            "invalid_command_request",
            "`inputs` is only valid with `scenario`",
        ));
    }
    let command_sha256 = canonical_command_hash(req);
    if let Some(plan_req) = &req.plan {
        resolve_from_plan(config, command_sha256, plan_req)
    } else if let Some(scenario) = &req.scenario {
        expand_scenario(command_sha256, scenario, &req.inputs)
    } else {
        resolve_linear_stages(command_sha256, None, &req.stages)
    }
}

fn json_response<T: Serialize + Send>(value: T) -> Response {
    let mut response = Response::default();
    response.headers.insert(
        salvo::http::header::CONTENT_TYPE,
        salvo::http::HeaderValue::from_static("application/json"),
    );
    response.status_code = Some(StatusCode::ACCEPTED);
    response.render(Json(value));
    response
}

fn claim_dir(data_dir: &Path, consumer: &str, key: &str) -> Result<PathBuf, Rejection> {
    let dir = data_dir
        .join("commands")
        .join(sha256_hex(consumer.as_bytes()))
        .join(sha256_hex(key.as_bytes()));
    fs::create_dir_all(&dir).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot create command ledger: {error}"),
            None,
        )
    })?;
    Ok(dir)
}

/// Atomically claim a key or replay/conflict against the existing claim.
fn reserve(dir: &Path, claim: &Claim) -> Result<Reservation, Rejection> {
    let bytes = serde_json::to_vec(claim).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot encode command claim: {error}"),
            None,
        )
    })?;
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dir.join("request.json"))
    {
        Ok(mut file) => {
            file.write_all(&bytes)
                .and_then(|()| file.sync_all())
                .map_err(|error| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("cannot persist command claim: {error}"),
                        None,
                    )
                })?;
            Ok(Reservation::Execute)
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            let existing: Claim = fs::read(dir.join("request.json"))
                .ok()
                .and_then(|bytes| serde_json::from_slice(&bytes).ok())
                .ok_or((
                    StatusCode::SERVICE_UNAVAILABLE,
                    "command claim is incomplete; retry".to_owned(),
                    Some("command_claim_incomplete"),
                ))?;
            if existing.command_sha256 != claim.command_sha256 {
                return Ok(Reservation::Conflict);
            }
            // Bounded wait: the winning submitter publishes response.json
            // right after registration, before it spawns execution.
            for _ in 0..CLAIM_WAIT_MS / 10 {
                if let Ok(bytes) = fs::read(dir.join("response.json"))
                    && let Ok(accepted) = serde_json::from_slice::<Accepted>(&bytes)
                {
                    return Ok(Reservation::Replay(accepted.response));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "command claim has no accepted response yet; retry".to_owned(),
                Some("command_claim_pending"),
            ))
        }
        Err(error) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot open command claim: {error}"),
            None,
        )),
    }
}

#[allow(clippy::too_many_arguments)]
fn persist_accepted(
    bundle_dir: &Path,
    claim_dir: &Path,
    job_id: &str,
    bundle_id: &str,
    claim: &Claim,
    resolved: &ResolvedCommand,
    accepted: &Accepted,
) -> Result<(), Rejection> {
    fs::create_dir_all(bundle_dir).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot create command bundle dir: {error}"),
            None,
        )
    })?;
    let command_doc = json!({
        "schema": "honkbox.command.record.v1",
        "job_id": job_id,
        "bundle": bundle_id,
        "command_sha256": resolved.command_sha256,
        "plan_sha256": resolved.plan_sha256,
        "original_command": claim.request,
        "resolved_plan": resolved,
    });
    let command_bytes = serde_json::to_vec_pretty(&command_doc).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot encode command record: {error}"),
            None,
        )
    })?;
    jobs::write_atomic(bundle_dir, "command.json", &command_bytes).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot persist command plan: {error}"),
            None,
        )
    })?;
    let initial_status = json!({
        "schema": "honkbox.command.status.v1",
        "job_id": job_id,
        "bundle": bundle_id,
        "command_sha256": resolved.command_sha256,
        "plan_sha256": resolved.plan_sha256,
        "status": "accepted",
        "outcome": serde_json::Value::Null,
        "warnings": resolved.warnings,
    });
    let status_bytes = serde_json::to_vec_pretty(&initial_status).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot encode command status: {error}"),
            None,
        )
    })?;
    jobs::write_atomic(bundle_dir, "status.json", &status_bytes).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot persist command status: {error}"),
            None,
        )
    })?;
    let accepted_bytes = serde_json::to_vec(accepted).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot encode command response: {error}"),
            None,
        )
    })?;
    jobs::write_atomic(claim_dir, "response.json", &accepted_bytes).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot persist command response: {error}"),
            None,
        )
    })
}

/// Effective idempotency key: the `Idempotency-Key` header when present,
/// otherwise the request body's `request_id`.
fn request_key(headers: &HeaderMap, req: &CommandRequest) -> Result<String, Rejection> {
    let from_header = headers
        .get("idempotency-key")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let key = from_header.map_or_else(|| req.request_id.as_str(), |value| value);
    if key.is_empty() || key.len() > MAX_KEY_CHARS {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("idempotency key must be 1..={MAX_KEY_CHARS} characters"),
            Some("invalid_command_request"),
        ));
    }
    Ok(key.to_owned())
}

/// `POST /v1/commands`: validate, claim, persist, register, 202. Execution runs
/// in the background and updates the same claim's `response.json` last.
#[utoipa::path(
    post,
    path = "/v1/commands",
    request_body = CommandRequest,
    responses(
        (status = 202, description = "Command accepted as one job", body = CommandResponse),
        (status = 400, description = "Unsupported command shape or invalid request", body = OpenAiError),
        (status = 409, description = "Idempotency key reused with a different command", body = OpenAiError),
    )
)]
#[allow(clippy::too_many_lines)] // one linear validate -> reserve -> admit -> persist flow
pub(crate) async fn post_commands(
    config: &AppConfig,
    headers: &HeaderMap,
    req: CommandRequest,
) -> Response {
    let key = match request_key(headers, &req) {
        Ok(key) => key,
        Err((status, message, code)) => return openai_error_response(status, message, code),
    };
    let resolved = match resolve_request(config, &req) {
        Ok(resolved) => resolved,
        Err((status, message, code)) => return openai_error_response(status, message, code),
    };
    let Some(data_dir) = config.data_dir.clone() else {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "commands need a configured data dir to persist the accepted plan".to_owned(),
            Some("commands_unavailable"),
        );
    };
    let claim = Claim {
        command_sha256: resolved.command_sha256.clone(),
        plan_sha256: resolved.plan_sha256.clone(),
        request: req.clone(),
    };
    let dir = match claim_dir(&data_dir, &consumer_id(headers), &key) {
        Ok(dir) => dir,
        Err((status, message, code)) => return openai_error_response(status, message, code),
    };
    let reservation = match reserve(&dir, &claim) {
        Ok(reservation) => reservation,
        Err((status, message, code)) => return openai_error_response(status, message, code),
    };
    match reservation {
        Reservation::Replay(response) => {
            with_job_id(json_response(response.clone()), &response.job_id)
        }
        Reservation::Conflict => openai_error_response(
            StatusCode::CONFLICT,
            format!(
                "idempotency key {key:?} was already used with a different command; use a fresh key for different work"
            ),
            Some("command_idempotency_conflict"),
        ),
        Reservation::Execute => {
            let (admission_res, admission_outcome) =
                match crate::admission::acquire_with_demand_outcome(
                    resolved.lease_kind,
                    resolved.demand,
                )
                .await
                {
                    Ok((lease, outcome)) => (Ok(lease), outcome),
                    Err(err) => (Err(err), AdmissionOutcome::RejectedNoWait),
                };
            let (lease, job) = match admit_then_register(
                jobs_registry::global(),
                admission_res,
                JobKind::Command,
                config.sd_model.clone(),
                true,
            ) {
                Ok(pair) => pair,
                Err((status, message)) => {
                    let code = if status == StatusCode::SERVICE_UNAVAILABLE {
                        "commands_capacity_exceeded"
                    } else {
                        "commands_busy"
                    };
                    return openai_error_response(status, message, Some(code));
                }
            };
            let job_id = job.id().to_owned();
            let bundle_id = job_id
                .strip_prefix("job_")
                .map_or_else(|| ulid::Ulid::new().to_string(), ToOwned::to_owned);
            let bundle_dir = data_dir.join("jobs").join(&bundle_id);
            let accepted = CommandResponse {
                created: now_secs(),
                job_id: job_id.clone(),
                bundle: Some(bundle_id.clone()),
                request_id: key.clone(),
                command_sha256: resolved.command_sha256.clone(),
                plan_sha256: resolved.plan_sha256.clone(),
                status: "accepted".to_owned(),
                stages: None,
                stage_records: None,
                warnings: resolved.warnings.clone(),
                error: None,
            };
            let durable = Accepted {
                command_sha256: claim.command_sha256.clone(),
                response: accepted.clone(),
            };
            if let Err((status, message, code)) = persist_accepted(
                &bundle_dir,
                &dir,
                &job_id,
                &bundle_id,
                &claim,
                &resolved,
                &durable,
            ) {
                drop(job);
                return openai_error_response(status, message, code);
            }
            let cfg = config.clone();
            let recorded = durable;
            let response_dir = dir.clone();
            tokio::spawn(async move {
                let _lease = lease;
                let deps = CommandExecDeps {
                    registry: jobs_registry::global(),
                    artifacts: &cfg.artifacts,
                    sd: Arc::clone(&cfg.sd),
                    data_dir: cfg.data_dir.as_deref(),
                    sd_model: cfg.sd_model.clone(),
                    catalog: cfg.catalog_snapshot(),
                };
                let exec = execute_command(
                    &deps,
                    &resolved,
                    &job,
                    &bundle_id,
                    &bundle_dir,
                    admission_outcome,
                )
                .await;
                let mut final_response = recorded.response;
                final_response.status = exec.status;
                if !exec.stages.is_empty() {
                    final_response.stages = Some(exec.stages);
                }
                final_response.stage_records = Some(exec.stage_records);
                final_response.warnings = exec.warnings;
                final_response.error = exec.error;
                let settled = Accepted {
                    command_sha256: recorded.command_sha256,
                    response: final_response,
                };
                if let Ok(bytes) = serde_json::to_vec(&settled) {
                    let _ = jobs::write_atomic(&response_dir, "response.json", &bytes);
                }
            });
            with_job_id(json_response(accepted), &job_id)
        }
    }
}

/// Salvo endpoint: parse once, render the handler's response byte-for-byte.
#[salvo::handler]
pub(crate) async fn post_commands_endpoint(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) {
    req.set_secure_max_size(2 * 1024 * 1024);
    let config = config(depot);
    let body = match json::<CommandRequest>(req).await {
        Ok(body) => body,
        Err(error) => {
            let detail = error.detail.unwrap_or_default();
            return respond(
                res,
                openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!("invalid command request: {detail}"),
                    Some("invalid_command_request"),
                ),
            );
        }
    };
    respond(res, post_commands(&config, req.headers(), body).await);
}
