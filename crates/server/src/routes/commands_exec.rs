//! Stage-by-stage executor for validated linear command plans
//! (`image.generate@1`, `image.resize@1`, `image.edit@1`).
//!
//! Runs through existing internal execution seams (`generate_image_bytes_typed`
//! and `run_image_op_units`), commits every stage output atomically before any
//! dependent stage starts, emits stage-tagged job events, and writes the
//! path-free `manifest.json` last on success only.
// size-allow: 900

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use honkbox_api_types::{
    BlockValue, CommandInput, CommandStageRecord, CommandStageResult, ImageOpCommand, ImageOpInput,
    ImageOpResize, ModelCatalog,
};
use honkbox_residency::ResourceKind;
use honkbox_sd_core::{OutputFormat, SD15_RECIPE, SdPipeline, Txt2ImgRequest};
use serde::Serialize;
use serde_json::{Value, json};

use super::image_ops_exec::{ImageOpWorkError, admit_op_inputs, run_image_op_units};
use super::image_ops_meta::OutputSpec;
use super::images_generate::{
    GenerationFailure, generate_image_bytes_typed, new_image_cancel_flag,
};
use super::openai_chat::resolve_model_entry;
use crate::jobs::{self, AdmissionOutcome, parse_size};
use crate::jobs_registry::{ArtifactFrameMeta, JobGuard, Registry};

/// One validated, immutable stage ready for sequential execution.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct ResolvedStage {
    pub(crate) index: u32,
    pub(crate) step_id: String,
    pub(crate) block: String,
    pub(crate) version: String,
    pub(crate) block_sha256: String,
    pub(crate) resource_profile: String,
    pub(crate) profile_sha256: String,
    #[serde(skip)]
    pub(crate) resource_kind: ResourceKind,
    pub(crate) op: Option<ImageOpCommand>,
    pub(crate) params: BTreeMap<String, BlockValue>,
    pub(crate) inputs: Vec<CommandInput>,
}

/// Resolved scenario identity recorded in `command.json` and `manifest.json`.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct ResolvedScenarioRef {
    pub(crate) id: String,
    pub(crate) version: String,
    pub(crate) sha256: String,
}

/// One validated linear command plan ready for durable persistence and execution.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct ResolvedCommand {
    pub(crate) command_sha256: String,
    pub(crate) plan_sha256: String,
    pub(crate) scenario: Option<ResolvedScenarioRef>,
    pub(crate) stages: Vec<ResolvedStage>,
    pub(crate) warnings: Vec<String>,
    #[serde(skip)]
    pub(crate) lease_kind: ResourceKind,
    #[serde(skip)]
    pub(crate) demand: honkbox_residency::Demand,
}

/// Injectable execution dependencies so protocol tests use local `Registry`,
/// local `artifacts::Registry`, and a custom/stub `SdPipeline` without globals.
pub(crate) struct CommandExecDeps<'a> {
    pub(crate) registry: &'a Registry,
    pub(crate) artifacts: &'a Arc<crate::artifacts::Registry>,
    pub(crate) sd: Arc<dyn SdPipeline>,
    pub(crate) data_dir: Option<&'a Path>,
    pub(crate) sd_model: Option<String>,
    pub(crate) catalog: Arc<ModelCatalog>,
}

/// Terminal outcome of one command execution (written to `status.json` and,
/// on success only, `manifest.json`).
#[derive(Debug, Clone)]
pub(crate) struct CommandExecOutcome {
    pub(crate) status: String,
    #[allow(dead_code)] // asserted by protocol tests; also written into status.json
    pub(crate) outcome: String,
    pub(crate) stages: Vec<CommandStageResult>,
    pub(crate) stage_records: Vec<CommandStageRecord>,
    pub(crate) warnings: Vec<String>,
    pub(crate) error: Option<String>,
}

/// Committed artifact entry recorded inside the path-free `manifest.json`.
#[derive(Debug, Clone, Serialize)]
struct ManifestArtifact {
    name: String,
    role: String,
    stage: u32,
    step_id: String,
    artifact_id: String,
    sha256: String,
    size_bytes: u64,
    media_type: String,
}

/// RAII staging file cleanup: deletes private `.staging/*` files on every exit.
struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

struct StageError {
    code: &'static str,
    message: String,
    cancelled: bool,
}

struct StageOutput {
    bytes: Vec<u8>,
    format: OutputFormat,
    backend_id: String,
    model_slug: Option<String>,
    model_sha256: Option<String>,
    input_artifact_ids: Vec<String>,
}

fn param_text<'a>(params: &'a BTreeMap<String, BlockValue>, key: &str) -> Option<&'a str> {
    match params.get(key) {
        Some(BlockValue::Text { value } | BlockValue::Enum { value }) => Some(value.as_str()),
        _ => None,
    }
}

fn param_u64(params: &BTreeMap<String, BlockValue>, key: &str) -> Option<u64> {
    match params.get(key) {
        Some(BlockValue::U64 { value }) => Some(*value),
        _ => None,
    }
}

fn param_f64(params: &BTreeMap<String, BlockValue>, key: &str) -> Option<f64> {
    match params.get(key) {
        Some(BlockValue::Number { value }) => Some(*value),
        _ => None,
    }
}

fn param_model<'a>(params: &'a BTreeMap<String, BlockValue>, key: &str) -> Option<&'a str> {
    match params.get(key) {
        Some(BlockValue::Model { slug }) => Some(slug.as_str()),
        _ => None,
    }
}

fn resolve_output_format(
    params: &BTreeMap<String, BlockValue>,
) -> Result<OutputFormat, StageError> {
    let name = param_text(params, "output_format").unwrap_or("png");
    OutputFormat::from_name(name).ok_or_else(|| StageError {
        code: "unsupported_output_format",
        message: format!("unsupported output_format {name:?}"),
        cancelled: false,
    })
}

fn resolve_model_identity(
    requested: Option<&str>,
    deps: &CommandExecDeps<'_>,
) -> (String, Option<String>) {
    let slug = requested
        .map(ToOwned::to_owned)
        .or_else(|| deps.sd_model.clone())
        .unwrap_or_else(|| "stub".to_owned());
    let sha = resolve_model_entry(&slug, &deps.catalog)
        .and_then(|entry| crate::downloads::artifact_sha256(Path::new(&entry.path)));
    (slug, sha)
}

fn resolve_upstream_id(
    stage: &ResolvedStage,
    upstream: &[String],
) -> Result<Option<String>, StageError> {
    let Some(first) = stage.inputs.first() else {
        return Ok(None);
    };
    match first {
        CommandInput::DataUri(_) => Ok(None),
        CommandInput::ArtifactId { artifact_id } => Ok(Some(artifact_id.clone())),
        CommandInput::Stage { stage: src } => upstream
            .get(*src as usize)
            .cloned()
            .map(Some)
            .ok_or_else(|| StageError {
                code: "missing_upstream_artifact",
                message: format!(
                    "stage {} references uncommitted upstream stage {src}",
                    stage.index
                ),
                cancelled: false,
            }),
    }
}

async fn run_generate_stage(
    deps: &CommandExecDeps<'_>,
    stage: &ResolvedStage,
    job: &JobGuard,
) -> Result<StageOutput, StageError> {
    let prompt = param_text(&stage.params, "prompt")
        .unwrap_or_default()
        .to_owned();
    let size = param_text(&stage.params, "size").unwrap_or("512x512");
    let (width, height) = parse_size(size).map_err(|err| StageError {
        code: "invalid_stage_params",
        message: format!("invalid size {size:?}: {err}"),
        cancelled: false,
    })?;
    let format = resolve_output_format(&stage.params)?;
    let steps =
        u32::try_from(param_u64(&stage.params, "steps").unwrap_or(u64::from(SD15_RECIPE.steps)))
            .unwrap_or(SD15_RECIPE.steps);
    let seed = param_u64(&stage.params, "seed").unwrap_or(0);
    #[allow(clippy::cast_possible_truncation)]
    let cfg_scale = param_f64(&stage.params, "cfg_scale").map(|v| v as f32);
    let (model_slug, model_sha256) =
        resolve_model_identity(param_model(&stage.params, "model"), deps);
    let backend_id = deps.sd.backend_id().to_owned();
    let txt2img = Txt2ImgRequest {
        prompt,
        seed,
        steps,
        width,
        height,
        model_slug: model_slug.clone(),
        clip: None,
        vae: None,
        sampler: Some(SD15_RECIPE.sampler),
        scheduler: Some(SD15_RECIPE.scheduler),
        cfg_scale: cfg_scale.or(Some(SD15_RECIPE.cfg_scale)),
        negative_prompt: None,
        loras: None,
        init_image: None,
        mask_image: None,
        strength: None,
        hires: None,
        control_net: None,
        control_image: None,
        controlnet_strength: None,
        control_type: None,
    };
    let bytes = generate_image_bytes_typed(
        Arc::clone(&deps.sd),
        txt2img,
        format,
        None,
        new_image_cancel_flag(),
        job.token().clone(),
    )
    .await
    .map_err(|failure| match failure {
        GenerationFailure::Cancelled => StageError {
            code: "cancelled_in_stage",
            message: format!("stage {} cancelled during generation", stage.step_id),
            cancelled: true,
        },
        GenerationFailure::UnsupportedConditioning(field) => StageError {
            code: "unsupported_conditioning",
            message: format!("stage {} conditioning {field:?} unsupported", stage.step_id),
            cancelled: false,
        },
        GenerationFailure::Failed(message) => StageError {
            code: "stage_execution_failed",
            message,
            cancelled: false,
        },
    })?;
    Ok(StageOutput {
        bytes,
        format,
        backend_id,
        model_slug: Some(model_slug),
        model_sha256,
        input_artifact_ids: Vec::new(),
    })
}

async fn run_resize_stage(
    deps: &CommandExecDeps<'_>,
    stage: &ResolvedStage,
    upstream: &[String],
    job: &JobGuard,
) -> Result<StageOutput, StageError> {
    let format = resolve_output_format(&stage.params)?;
    let command = if let Some(op) = &stage.op {
        op.clone()
    } else {
        let width = param_u64(&stage.params, "width")
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| StageError {
                code: "invalid_stage_params",
                message: "image.resize requires width".to_owned(),
                cancelled: false,
            })?;
        let height = param_u64(&stage.params, "height")
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| StageError {
                code: "invalid_stage_params",
                message: "image.resize requires height".to_owned(),
                cancelled: false,
            })?;
        ImageOpCommand::Resize(ImageOpResize { width, height })
    };
    let mut op_inputs = Vec::with_capacity(stage.inputs.len());
    let mut input_ids = Vec::new();
    for input in &stage.inputs {
        match input {
            CommandInput::DataUri(uri) => op_inputs.push(ImageOpInput::DataUri(uri.clone())),
            CommandInput::ArtifactId { artifact_id } => {
                input_ids.push(artifact_id.clone());
                op_inputs.push(ImageOpInput::ArtifactId {
                    artifact_id: artifact_id.clone(),
                });
            }
            CommandInput::Stage { stage: src } => {
                let id = upstream.get(*src as usize).ok_or_else(|| StageError {
                    code: "missing_upstream_artifact",
                    message: format!("stage {} missing upstream stage {src}", stage.index),
                    cancelled: false,
                })?;
                input_ids.push(id.clone());
                op_inputs.push(ImageOpInput::ArtifactId {
                    artifact_id: id.clone(),
                });
            }
        }
    }
    let admitted = tokio::task::spawn_blocking({
        let inputs = op_inputs.clone();
        let artifacts = Arc::clone(deps.artifacts);
        let data_dir = deps.data_dir.map(ToOwned::to_owned);
        move || admit_op_inputs(&inputs, data_dir.as_deref(), &artifacts)
    })
    .await
    .map_err(|err| StageError {
        code: "stage_execution_failed",
        message: format!("stage {} admission worker failed: {err}", stage.index),
        cancelled: false,
    })?
    .map_err(map_op_error)?;
    let (units, _) = tokio::task::spawn_blocking({
        let token = job.token().clone();
        let artifacts = Arc::clone(deps.artifacts);
        let job_id = job.id().to_owned();
        move || {
            run_image_op_units(
                &command,
                &admitted,
                &OutputSpec::strip(format, None),
                &token,
                &artifacts,
                &job_id,
            )
        }
    })
    .await
    .map_err(|err| StageError {
        code: "stage_execution_failed",
        message: format!("stage {} resize worker failed: {err}", stage.index),
        cancelled: false,
    })?
    .map_err(map_op_error)?;
    let unit = units.into_iter().next().ok_or_else(|| StageError {
        code: "stage_execution_failed",
        message: format!("stage {} produced no output", stage.index),
        cancelled: false,
    })?;
    Ok(StageOutput {
        bytes: unit.bytes,
        format,
        backend_id: "cpu".to_owned(),
        model_slug: None,
        model_sha256: None,
        input_artifact_ids: input_ids,
    })
}

fn map_op_error(err: ImageOpWorkError) -> StageError {
    match err {
        ImageOpWorkError::Cancelled { completed } => StageError {
            code: "cancelled_in_stage",
            message: format!("command cancelled after {completed} resize unit(s)"),
            cancelled: true,
        },
        ImageOpWorkError::Bad { message, .. } | ImageOpWorkError::Failed(message) => StageError {
            code: "stage_execution_failed",
            message,
            cancelled: false,
        },
    }
}

#[allow(clippy::too_many_lines)]
async fn run_edit_stage(
    deps: &CommandExecDeps<'_>,
    stage: &ResolvedStage,
    upstream: &[String],
    bundle_dir: &Path,
    job: &JobGuard,
) -> Result<StageOutput, StageError> {
    let artifact_id = resolve_upstream_id(stage, upstream)?.ok_or_else(|| StageError {
        code: "missing_upstream_artifact",
        message: "image.edit requires a committed upstream artifact id".to_owned(),
        cancelled: false,
    })?;
    let (blob_path, _) = deps
        .artifacts
        .stored_blob(&artifact_id)
        .ok_or_else(|| StageError {
            code: "artifact_not_found",
            message: format!("committed artifact {artifact_id} not found"),
            cancelled: false,
        })?;
    let source_bytes = fs::read(&blob_path).map_err(|err| StageError {
        code: "stage_execution_failed",
        message: format!("cannot read upstream artifact: {err}"),
        cancelled: false,
    })?;
    let decoded = image::load_from_memory(&source_bytes).map_err(|err| StageError {
        code: "invalid_upstream_image",
        message: format!("upstream artifact is not a decodable image: {err}"),
        cancelled: false,
    })?;
    let (width, height) = if let Some(size) = param_text(&stage.params, "size") {
        parse_size(size).map_err(|err| StageError {
            code: "invalid_stage_params",
            message: format!("invalid edit size {size:?}: {err}"),
            cancelled: false,
        })?
    } else {
        (decoded.width(), decoded.height())
    };
    let staging_dir = bundle_dir.join(".staging");
    fs::create_dir_all(&staging_dir).map_err(|err| StageError {
        code: "stage_execution_failed",
        message: format!("cannot create private staging dir: {err}"),
        cancelled: false,
    })?;
    let init_path = staging_dir.join(format!("edit_stage_{}.png", stage.index));
    fs::write(&init_path, &source_bytes).map_err(|err| StageError {
        code: "stage_execution_failed",
        message: format!("cannot stage edit input: {err}"),
        cancelled: false,
    })?;
    let _cleanup = TempFileGuard(init_path.clone());
    let prompt = param_text(&stage.params, "prompt")
        .unwrap_or_default()
        .to_owned();
    let seed = param_u64(&stage.params, "seed").unwrap_or(0);
    let format = resolve_output_format(&stage.params)?;
    let (model_slug, model_sha256) =
        resolve_model_identity(param_model(&stage.params, "model"), deps);
    let backend_id = deps.sd.backend_id().to_owned();
    let txt2img = Txt2ImgRequest {
        prompt,
        seed,
        steps: SD15_RECIPE.steps,
        width,
        height,
        model_slug: model_slug.clone(),
        clip: None,
        vae: None,
        sampler: Some(SD15_RECIPE.sampler),
        scheduler: Some(SD15_RECIPE.scheduler),
        cfg_scale: Some(SD15_RECIPE.cfg_scale),
        negative_prompt: None,
        loras: None,
        init_image: Some(init_path),
        mask_image: None,
        strength: Some(honkbox_sd_core::IMG2IMG_STRENGTH),
        hires: None,
        control_net: None,
        control_image: None,
        controlnet_strength: None,
        control_type: None,
    };
    let bytes = generate_image_bytes_typed(
        Arc::clone(&deps.sd),
        txt2img,
        format,
        None,
        new_image_cancel_flag(),
        job.token().clone(),
    )
    .await
    .map_err(|failure| match failure {
        GenerationFailure::Cancelled => StageError {
            code: "cancelled_in_stage",
            message: format!("stage {} cancelled during edit", stage.step_id),
            cancelled: true,
        },
        GenerationFailure::UnsupportedConditioning(field) => StageError {
            code: "unsupported_conditioning",
            message: format!("stage {} conditioning {field:?} unsupported", stage.step_id),
            cancelled: false,
        },
        GenerationFailure::Failed(message) => StageError {
            code: "stage_execution_failed",
            message,
            cancelled: false,
        },
    })?;
    Ok(StageOutput {
        bytes,
        format,
        backend_id,
        model_slug: Some(model_slug),
        model_sha256,
        input_artifact_ids: vec![artifact_id],
    })
}

fn cancel_boundary(block: &str) -> &'static str {
    match block {
        "image.resize" => "between_units",
        _ => "mid_stage_cooperative",
    }
}

/// Execute all stages of a validated linear command in plan order, committing
/// each stage output atomically before dependent execution and writing the
/// path-free `manifest.json` last on success only.
#[allow(clippy::too_many_lines)]
pub(crate) async fn execute_command(
    deps: &CommandExecDeps<'_>,
    resolved: &ResolvedCommand,
    job: &JobGuard,
    bundle_id: &str,
    bundle_dir: &Path,
    admission_outcome: AdmissionOutcome,
) -> CommandExecOutcome {
    let total = u32::try_from(resolved.stages.len()).unwrap_or(u32::MAX);
    let mut upstream_ids: Vec<String> = Vec::with_capacity(resolved.stages.len());
    let mut stage_results: Vec<CommandStageResult> = Vec::with_capacity(resolved.stages.len());
    let mut stage_records: Vec<CommandStageRecord> = Vec::with_capacity(resolved.stages.len());
    let mut manifest_artifacts: Vec<ManifestArtifact> = Vec::with_capacity(resolved.stages.len());

    for (idx, stage) in resolved.stages.iter().enumerate() {
        let stage_index = u32::try_from(idx).unwrap_or(u32::MAX);
        if job.token().is_cancelled() {
            let outcome = if idx == 0 {
                "cancelled_before_start"
            } else {
                "cancelled_between_stages"
            };
            let message = format!("job {} {outcome} at stage {}", job.id(), stage.step_id);
            stage_records.push(cancelled_record(
                stage,
                admission_outcome,
                outcome,
                &message,
            ));
            return settle_failure(
                bundle_dir,
                resolved,
                job.id(),
                bundle_id,
                "cancelled",
                outcome,
                stage_records,
                message,
            );
        }
        deps.registry.emit_stage_progress(
            job.id(),
            &stage.step_id,
            stage_index,
            stage_index,
            total,
        );
        let started = Instant::now();
        let stage_res = match stage.block.as_str() {
            "image.generate" => run_generate_stage(deps, stage, job).await,
            "image.resize" => run_resize_stage(deps, stage, &upstream_ids, job).await,
            "image.edit" => run_edit_stage(deps, stage, &upstream_ids, bundle_dir, job).await,
            other => Err(StageError {
                code: "unsupported_command_stage",
                message: format!("block {other:?} is not executable by the linear command runner"),
                cancelled: false,
            }),
        };
        let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        match stage_res {
            Ok(output) => {
                let promoted = match deps
                    .artifacts
                    .put_bytes(&output.bytes, output.format.mime())
                {
                    Ok(info) => info,
                    Err(err) => {
                        let message =
                            format!("stage {} artifact commit failed: {err}", stage.step_id);
                        stage_records.push(failed_record(
                            stage,
                            admission_outcome,
                            &output.backend_id,
                            duration_ms,
                            "artifact_commit_failed",
                            &message,
                        ));
                        return settle_failure(
                            bundle_dir,
                            resolved,
                            job.id(),
                            bundle_id,
                            "failed",
                            "failed",
                            stage_records,
                            message,
                        );
                    }
                };
                let file_name =
                    format!("command_{stage_index:02}_00.{}", output.format.extension());
                if let Err(err) = jobs::write_atomic(bundle_dir, &file_name, &output.bytes) {
                    let message = format!("stage {} bundle write failed: {err}", stage.step_id);
                    stage_records.push(failed_record(
                        stage,
                        admission_outcome,
                        &output.backend_id,
                        duration_ms,
                        "bundle_write_failed",
                        &message,
                    ));
                    return settle_failure(
                        bundle_dir,
                        resolved,
                        job.id(),
                        bundle_id,
                        "failed",
                        "failed",
                        stage_records,
                        message,
                    );
                }
                let is_final = idx + 1 == resolved.stages.len();
                deps.registry.emit_stage_result(
                    job.id(),
                    &stage.step_id,
                    stage_index,
                    &promoted.id,
                    &promoted.sha256,
                    promoted.size_bytes,
                    ArtifactFrameMeta {
                        name: &file_name,
                        kind: "image",
                        index: stage_index,
                        primary: is_final,
                    },
                );
                let role = if is_final { "final" } else { "intermediate" };
                manifest_artifacts.push(ManifestArtifact {
                    name: file_name,
                    role: role.to_owned(),
                    stage: stage_index,
                    step_id: stage.step_id.clone(),
                    artifact_id: promoted.id.clone(),
                    sha256: promoted.sha256.clone(),
                    size_bytes: promoted.size_bytes,
                    media_type: output.format.mime().to_owned(),
                });
                stage_records.push(CommandStageRecord {
                    stage: stage_index,
                    step_id: stage.step_id.clone(),
                    block: stage.block.clone(),
                    version: stage.version.clone(),
                    block_sha256: stage.block_sha256.clone(),
                    attempt: 1,
                    phase: "completed".to_owned(),
                    interruptible: true,
                    cancel_boundary: cancel_boundary(&stage.block).to_owned(),
                    resource_kind: stage.resource_kind.label().to_owned(),
                    resource_profile: stage.resource_profile.clone(),
                    profile_sha256: Some(stage.profile_sha256.clone()),
                    admission_outcome: Some(admission_outcome.reason().to_owned()),
                    release_reason: Some("completed".to_owned()),
                    backend_id: output.backend_id,
                    model_slug: output.model_slug,
                    model_sha256: output.model_sha256,
                    cache_status: "bypass".to_owned(),
                    rewrite_status: "exact_unmodified".to_owned(),
                    input_artifact_ids: output.input_artifact_ids,
                    output_artifact_ids: vec![promoted.id.clone()],
                    duration_ms,
                    error_code: None,
                    error: None,
                });
                upstream_ids.push(promoted.id.clone());
                stage_results.push(CommandStageResult {
                    stage: stage_index,
                    block: stage.block.clone(),
                    version: stage.version.clone(),
                    artifact_id: promoted.id,
                    sha256: promoted.sha256,
                    size_bytes: promoted.size_bytes,
                });
            }
            Err(err) => {
                let (status, outcome) = if err.cancelled {
                    ("cancelled", "cancelled_in_stage")
                } else {
                    ("failed", "failed")
                };
                let backend = if stage.resource_kind == ResourceKind::Sd {
                    deps.sd.backend_id()
                } else {
                    "cpu"
                };
                let mut record = failed_record(
                    stage,
                    admission_outcome,
                    backend,
                    duration_ms,
                    err.code,
                    &err.message,
                );
                if err.cancelled {
                    "cancelled".clone_into(&mut record.phase);
                    record.release_reason = Some("cancelled".to_owned());
                }
                stage_records.push(record);
                return settle_failure(
                    bundle_dir,
                    resolved,
                    job.id(),
                    bundle_id,
                    status,
                    outcome,
                    stage_records,
                    err.message,
                );
            }
        }
    }
    deps.registry.emit_progress(job.id(), total, total);
    let status_doc = json!({
        "schema": "honkbox.command.status.v1",
        "job_id": job.id(),
        "bundle": bundle_id,
        "command_sha256": resolved.command_sha256,
        "plan_sha256": resolved.plan_sha256,
        "status": "completed",
        "outcome": "completed",
        "stages": stage_records,
        "warnings": resolved.warnings,
    });
    if let Ok(bytes) = serde_json::to_vec_pretty(&status_doc) {
        let _ = jobs::write_atomic(bundle_dir, "status.json", &bytes);
    }
    let blocks: Vec<Value> = resolved
        .stages
        .iter()
        .map(|s| json!({ "id": s.block, "version": s.version, "sha256": s.block_sha256 }))
        .collect();
    let manifest_doc = json!({
        "schema": "honkbox.command.manifest.v1",
        "job_id": job.id(),
        "bundle": bundle_id,
        "command_sha256": resolved.command_sha256,
        "plan_sha256": resolved.plan_sha256,
        "scenario": resolved.scenario,
        "blocks": blocks,
        "stages": stage_records,
        "artifacts": manifest_artifacts,
        "outcome": "completed",
        "warnings": resolved.warnings,
    });
    if let Ok(bytes) = serde_json::to_vec_pretty(&manifest_doc) {
        let _ = jobs::write_atomic(bundle_dir, "manifest.json", &bytes);
    }
    CommandExecOutcome {
        status: "completed".to_owned(),
        outcome: "completed".to_owned(),
        stages: stage_results,
        stage_records,
        warnings: resolved.warnings.clone(),
        error: None,
    }
}

fn cancelled_record(
    stage: &ResolvedStage,
    admission_outcome: AdmissionOutcome,
    code: &str,
    message: &str,
) -> CommandStageRecord {
    CommandStageRecord {
        stage: stage.index,
        step_id: stage.step_id.clone(),
        block: stage.block.clone(),
        version: stage.version.clone(),
        block_sha256: stage.block_sha256.clone(),
        attempt: 0,
        phase: "cancelled".to_owned(),
        interruptible: true,
        cancel_boundary: cancel_boundary(&stage.block).to_owned(),
        resource_kind: stage.resource_kind.label().to_owned(),
        resource_profile: stage.resource_profile.clone(),
        profile_sha256: Some(stage.profile_sha256.clone()),
        admission_outcome: Some(admission_outcome.reason().to_owned()),
        release_reason: Some("cancelled".to_owned()),
        backend_id: "none".to_owned(),
        model_slug: None,
        model_sha256: None,
        cache_status: "bypass".to_owned(),
        rewrite_status: "exact_unmodified".to_owned(),
        input_artifact_ids: Vec::new(),
        output_artifact_ids: Vec::new(),
        duration_ms: 0,
        error_code: Some(code.to_owned()),
        error: Some(message.to_owned()),
    }
}

fn failed_record(
    stage: &ResolvedStage,
    admission_outcome: AdmissionOutcome,
    backend_id: &str,
    duration_ms: u64,
    code: &str,
    message: &str,
) -> CommandStageRecord {
    CommandStageRecord {
        stage: stage.index,
        step_id: stage.step_id.clone(),
        block: stage.block.clone(),
        version: stage.version.clone(),
        block_sha256: stage.block_sha256.clone(),
        attempt: 1,
        phase: "failed".to_owned(),
        interruptible: true,
        cancel_boundary: cancel_boundary(&stage.block).to_owned(),
        resource_kind: stage.resource_kind.label().to_owned(),
        resource_profile: stage.resource_profile.clone(),
        profile_sha256: Some(stage.profile_sha256.clone()),
        admission_outcome: Some(admission_outcome.reason().to_owned()),
        release_reason: Some("failed".to_owned()),
        backend_id: backend_id.to_owned(),
        model_slug: None,
        model_sha256: None,
        cache_status: "bypass".to_owned(),
        rewrite_status: "exact_unmodified".to_owned(),
        input_artifact_ids: Vec::new(),
        output_artifact_ids: Vec::new(),
        duration_ms,
        error_code: Some(code.to_owned()),
        error: Some(message.to_owned()),
    }
}

#[allow(clippy::too_many_arguments)]
fn settle_failure(
    bundle_dir: &Path,
    resolved: &ResolvedCommand,
    job_id: &str,
    bundle_id: &str,
    status: &str,
    outcome: &str,
    stage_records: Vec<CommandStageRecord>,
    error: String,
) -> CommandExecOutcome {
    // Write terminal status.json only — NEVER write manifest.json on failure
    // or cancel so content delivery reports `publication_incomplete`.
    let status_doc = json!({
        "schema": "honkbox.command.status.v1",
        "job_id": job_id,
        "bundle": bundle_id,
        "command_sha256": resolved.command_sha256,
        "plan_sha256": resolved.plan_sha256,
        "status": status,
        "outcome": outcome,
        "stages": stage_records,
        "warnings": resolved.warnings,
        "error": error,
    });
    if let Ok(bytes) = serde_json::to_vec_pretty(&status_doc) {
        let _ = jobs::write_atomic(bundle_dir, "status.json", &bytes);
    }
    CommandExecOutcome {
        status: status.to_owned(),
        outcome: outcome.to_owned(),
        stages: Vec::new(),
        stage_records,
        warnings: resolved.warnings.clone(),
        error: Some(error),
    }
}
