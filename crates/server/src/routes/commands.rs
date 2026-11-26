//! `POST /v1/commands` — first slice of the linear command executor.
//!
//! Accepts exactly two `image.resize@1` stages chained through committed
//! artifact ids. Descriptors come from the server-owned command-block catalog
//! and stage work reuses `run_image_op_units`: no manifest, no generic
//! executor, no new capability claim, no new process-global state. The
//! accepted plan and idempotency claim live under `<data_dir>/commands/…` and
//! the job copy under `<data_dir>/jobs/{job_id}/command.json`, so a retry
//! replays from disk and no 202 precedes durability.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use honkbox_api_types::{
    CommandInput, CommandRequest, CommandResponse, CommandStageResult, ImageOpCommand,
    ImageOpInput, OpenAiError,
};
use salvo::http::{HeaderMap, StatusCode};
use salvo::prelude::{Depot, Json, Request, Response};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use super::command_blocks;
use super::image_ops_dedup::sha256_hex;
use super::image_ops_exec::{ImageOpWorkError, admit_op_inputs, run_image_op_units};
use super::middleware::consumer_id;
use super::openai_constraints::openai_error_response;
use super::{
    AppConfig,
    chat_prep::{admit_then_register, with_job_id},
};
use crate::jobs;
use crate::jobs_registry::{self, ArtifactFrameMeta, JobGuard, JobKind, Registry};
use crate::salvo_support::{config, json, respond};

const MAX_KEY_CHARS: usize = 128;
const STAGES: usize = 2;
const CLAIM_WAIT_MS: u64 = 500;

type Rejection = (StatusCode, String, Option<&'static str>);

/// The durable claim: canonical command hash plus the original request (the
/// resolved plan is the request's stage list). `create_new` on `request.json`
/// makes exactly one submitter the owner of a consumer + key.
#[derive(Debug, Serialize, Deserialize)]
struct Claim {
    command_sha256: String,
    request: CommandRequest,
}

/// The replayable accepted/final response next to the claim.
#[derive(Debug, Serialize, Deserialize)]
struct Accepted {
    command_sha256: String,
    response: CommandResponse,
}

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

/// Reject-not-clamp validation: exactly two registered, executable stages,
/// one input each, with stage 1 consuming stage 0's committed artifact.
fn validate(req: &CommandRequest) -> Result<(), Rejection> {
    if req.request_id.is_empty() || req.request_id.len() > MAX_KEY_CHARS {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("request_id must be 1..={MAX_KEY_CHARS} characters"),
            Some("invalid_command_request"),
        ));
    }
    if req.stages.len() != STAGES {
        return Err((
            StatusCode::BAD_REQUEST,
            "a linear command needs exactly two stages; branching is unsupported until the DAG scheduler lands"
                .to_owned(),
            Some("unsupported_command_shape"),
        ));
    }
    for (index, stage) in req.stages.iter().enumerate() {
        if command_blocks::by_version(&stage.block, &stage.version).is_none() {
            return Err((
                StatusCode::BAD_REQUEST,
                format!(
                    "stage {index} block {:?}@{} is not registered",
                    stage.block, stage.version
                ),
                Some("unknown_command_block"),
            ));
        }
        // ponytail: only the CPU resize unit is wired; generation/edit need a
        // generation seam + command lease and land in a later slice.
        if !matches!(stage.op, ImageOpCommand::Resize(_)) {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("stage {index}: only image.resize is executable in this slice"),
                Some("unsupported_command_stage"),
            ));
        }
        if stage.inputs.len() != 1 {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("stage {index} must have exactly one input"),
                Some("unsupported_command_shape"),
            ));
        }
    }
    if !matches!(
        req.stages[0].inputs[0],
        CommandInput::DataUri(_) | CommandInput::ArtifactId { .. }
    ) {
        return Err((
            StatusCode::BAD_REQUEST,
            "stage 0 must start from a data URI or a stored artifact id".to_owned(),
            Some("unsupported_command_shape"),
        ));
    }
    if !matches!(req.stages[1].inputs[0], CommandInput::Stage { stage: 0 }) {
        return Err((
            StatusCode::BAD_REQUEST,
            "stage 1 must consume stage 0's committed output (inputs[0] = {\"stage\":{\"stage\":0}})"
                .to_owned(),
            Some("unsupported_command_shape"),
        ));
    }
    Ok(())
}

/// Canonical command hash: the plan only. `request_id`, the `Idempotency-Key`
/// header, and the self-declared client label never change the hash, so a
/// retry with a fresh label still replays the first execution.
fn canonical_hash(req: &CommandRequest) -> String {
    let canonical = serde_json::json!({ "stages": &req.stages });
    sha256_hex(&Sha256::digest(
        serde_json::to_vec(&canonical).unwrap_or_default(),
    ))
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

fn persist_accepted(
    data_dir: &Path,
    dir: &Path,
    job_id: &str,
    claim: &Claim,
    accepted: &Accepted,
) -> Result<(), Rejection> {
    let claim_bytes = serde_json::to_vec(claim).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot encode command plan: {error}"),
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
    jobs::write_atomic(dir, "response.json", &accepted_bytes).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot persist command response: {error}"),
            None,
        )
    })?;
    let job_dir = data_dir.join("jobs").join(job_id);
    fs::create_dir_all(&job_dir).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot create command job dir: {error}"),
            None,
        )
    })?;
    jobs::write_atomic(&job_dir, "command.json", &claim_bytes).map_err(|error| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot persist command plan: {error}"),
            None,
        )
    })
}

fn work_error_message(error: ImageOpWorkError) -> String {
    match error {
        ImageOpWorkError::Cancelled { completed } => {
            format!("command cancelled after {completed} unit(s)")
        }
        ImageOpWorkError::Bad { message, .. } | ImageOpWorkError::Failed(message) => message,
    }
}

/// Execute the two stages in plan order, promoting each output before the
/// dependent stage admits it. `registry` is injected so tests use a local
/// registry instead of the process-global one.
#[allow(
    clippy::cast_possible_truncation,
    reason = "validate() fixes two stages with one input each; indices fit u32"
)]
async fn execute_plan(
    registry: &Registry,
    artifacts: &Arc<crate::artifacts::Registry>,
    data_dir: Option<&Path>,
    req: &CommandRequest,
    job: &JobGuard,
) -> Result<Vec<CommandStageResult>, String> {
    let token = job.token().clone();
    let job_id = job.id().to_owned();
    let format = honkbox_sd_core::OutputFormat::Png;
    let mut upstream: Option<String> = None;
    let mut results = Vec::with_capacity(req.stages.len());
    for (index, stage) in req.stages.iter().enumerate() {
        if token.is_cancelled() {
            return Err(format!("job {job_id} cancelled before stage {index}"));
        }
        registry.emit_progress(job.id(), index as u32, req.stages.len() as u32);
        let mut inputs = Vec::with_capacity(stage.inputs.len());
        for input in &stage.inputs {
            inputs.push(match input {
                CommandInput::DataUri(uri) => ImageOpInput::DataUri(uri.clone()),
                CommandInput::ArtifactId { artifact_id } => ImageOpInput::ArtifactId {
                    artifact_id: artifact_id.clone(),
                },
                CommandInput::Stage { stage } => {
                    let id = upstream.as_ref().ok_or_else(|| {
                        format!("stage {index} references missing upstream stage {stage}")
                    })?;
                    ImageOpInput::ArtifactId {
                        artifact_id: id.clone(),
                    }
                }
            });
        }
        let admitted = tokio::task::spawn_blocking({
            let inputs = inputs.clone();
            let artifacts = Arc::clone(artifacts);
            let data_dir = data_dir.map(ToOwned::to_owned);
            move || admit_op_inputs(&inputs, data_dir.as_deref(), &artifacts)
        })
        .await
        .map_err(|error| format!("stage {index} admission worker failed: {error}"))?
        .map_err(work_error_message)?;
        let (units, _) = tokio::task::spawn_blocking({
            let command = stage.op.clone();
            let token = token.clone();
            let artifacts = Arc::clone(artifacts);
            let job_id = job_id.clone();
            move || {
                run_image_op_units(
                    &command, &admitted, format, None, &token, &artifacts, &job_id,
                )
            }
        })
        .await
        .map_err(|error| format!("stage {index} execution worker failed: {error}"))?
        .map_err(work_error_message)?;
        let mut first = None;
        for (output_index, unit) in units.into_iter().enumerate() {
            let info = artifacts
                .put_bytes(&unit.bytes, format.mime())
                .map_err(|error| format!("stage {index} artifact promotion failed: {error}"))?;
            let name = format!("command_{index:02}_{output_index:02}");
            registry.emit_result(
                job.id(),
                &info.id,
                &info.sha256,
                info.size_bytes,
                ArtifactFrameMeta {
                    name: &name,
                    kind: "output",
                    index: (index * 8 + output_index) as u32,
                    primary: output_index == 0,
                },
            );
            if first.is_none() {
                first = Some(CommandStageResult {
                    stage: index as u32,
                    block: stage.block.clone(),
                    version: stage.version.clone(),
                    artifact_id: info.id,
                    sha256: info.sha256,
                    size_bytes: info.size_bytes,
                });
            }
        }
        let result = first.ok_or_else(|| format!("stage {index} produced no output"))?;
        upstream = Some(result.artifact_id.clone());
        results.push(result);
    }
    Ok(results)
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
    if let Err((status, message, code)) = validate(&req) {
        return openai_error_response(status, message, code);
    }
    let key = match request_key(headers, &req) {
        Ok(key) => key,
        Err((status, message, code)) => return openai_error_response(status, message, code),
    };
    let Some(data_dir) = config.data_dir.clone() else {
        return openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "commands need a configured data dir to persist the accepted plan".to_owned(),
            Some("commands_unavailable"),
        );
    };
    let command_sha256 = canonical_hash(&req);
    let claim = Claim {
        command_sha256: command_sha256.clone(),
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
            let (lease, job) = match admit_then_register(
                jobs_registry::global(),
                crate::admission::acquire(honkbox_residency::ResourceKind::Cpu).await,
                JobKind::Command,
                None,
                true,
            ) {
                Ok(pair) => pair,
                Err((status, message)) => {
                    return openai_error_response(status, message, Some("commands_busy"));
                }
            };
            let job_id = job.id().to_owned();
            let accepted = CommandResponse {
                created: now_secs(),
                job_id: job_id.clone(),
                request_id: key.clone(),
                command_sha256: command_sha256.clone(),
                plan_sha256: command_sha256,
                status: "accepted".to_owned(),
                stages: None,
                error: None,
            };
            let durable = Accepted {
                command_sha256: claim.command_sha256.clone(),
                response: accepted.clone(),
            };
            if let Err((status, message, code)) =
                persist_accepted(&data_dir, &dir, &job_id, &claim, &durable)
            {
                drop(job);
                return openai_error_response(status, message, code);
            }
            let cfg = config.clone();
            let cmd = req.clone();
            let recorded = durable;
            let response_dir = dir.clone();
            tokio::spawn(async move {
                let _lease = lease; // hold the CPU admission slot until the plan finishes
                let outcome = execute_plan(
                    jobs_registry::global(),
                    &cfg.artifacts,
                    cfg.data_dir.as_deref(),
                    &cmd,
                    &job,
                )
                .await;
                let mut final_response = recorded.response;
                match outcome {
                    Ok(stages) => {
                        "completed".clone_into(&mut final_response.status);
                        final_response.stages = Some(stages);
                    }
                    Err(message) => {
                        "failed".clone_into(&mut final_response.status);
                        final_response.error = Some(message);
                    }
                }
                if let Ok(bytes) = serde_json::to_vec(&final_response) {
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
