//! `POST /v1/jobs/{id}/replay` (`TASK-generation-replay-endpoint`):
//! re-execute a recorded generation bundle with optional bounded overrides,
//! minting a fresh job id and bundle without overwriting the original or
//! hitting the inline response cache.

use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use honkbox_api_types::{
    ImagesGenerationRequest, JobReplayRequest, JobReplayResponse, OpenAiError,
};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::AppConfig;
use super::chat_prep::admit_then_register;
use super::images_generate::{
    GenerationFailure, generate_image_bytes_typed, image_cancel_mid_generation,
    image_scheduler_name, new_image_cancel_flag, reject_unhonored_conditioning,
    write_generation_bundle_strict_with_media,
};
use super::images_inputs::validate_images_request;
use super::images_recipe::{base_model_of, resolve_sd_model};
use super::job_content;
use super::openai_constraints::{json_response, openai_error_response};
use crate::catalog::license_gate::LicenseRefusal;

const SIDECAR: &str = "final_00.json";
const MAX_SIDECAR_BYTES: u64 = 256 * 1024;
const MAX_OUTPUT_BYTES: u64 = 64 * 1024 * 1024;

/// Everything extracted from the original bundle directory before admission.
struct SourceBundle {
    prompt: String,
    seed: u64,
    steps: u32,
    size: String,
    model_slug: String,
    format: String,
    sampler: String,
    scheduler: String,
    cfg_scale: f32,
    negative_prompt: Option<String>,
    recipe: Option<String>,
    backend_id: Option<String>,
    inputs_sha256: String,
    output_sha256: Option<String>,
}

fn read_bounded(path: &Path, cap: u64) -> Option<Vec<u8>> {
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.is_file() || meta.len() > cap {
        return None;
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .ok()?
        .take(cap + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    (bytes.len() as u64 <= cap).then_some(bytes)
}

/// Read the same `final_00.json` sidecar `GET /v1/jobs/records/{id}` uses,
/// plus the digest of its `final_00.<ext>` output file if present.
fn load_source_bundle(dir: &Path) -> Option<SourceBundle> {
    let raw = read_bounded(&dir.join(SIDECAR), MAX_SIDECAR_BYTES)?;
    let sidecar: serde_json::Value = serde_json::from_slice(&raw).ok()?;
    let prompt = sidecar.get("prompt")?.as_str()?.to_owned();
    let seed = sidecar.get("seed")?.as_u64()?;
    let model_slug = sidecar.get("model_slug")?.as_str()?.to_owned();
    let inputs_sha256 = sidecar.get("inputs_sha256")?.as_str()?.to_owned();
    let steps = sidecar
        .get("steps")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(20);
    let size = sidecar
        .get("size")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("1024x1024")
        .to_owned();
    let format = sidecar
        .get("format")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("png")
        .to_owned();
    let sampler = sidecar
        .get("sampler")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("euler")
        .to_owned();
    let scheduler = sidecar
        .get("scheduler")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("discrete")
        .to_owned();
    #[allow(clippy::cast_possible_truncation)]
    let cfg_scale = sidecar
        .get("cfg_scale")
        .and_then(serde_json::Value::as_f64)
        .map_or(7.0, |v| v as f32);
    let negative_prompt = sidecar
        .get("negative_prompt")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let recipe = sidecar
        .get("recipe")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let backend_id = sidecar
        .get("backend_id")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    let ext = honkbox_sd_core::OutputFormat::from_name(&format)
        .map_or("png", honkbox_sd_core::OutputFormat::extension);
    let output_sha256 = read_bounded(&dir.join(format!("final_00.{ext}")), MAX_OUTPUT_BYTES)
        .map(|bytes| crate::jobs::determinism::sha256_hex(&bytes));
    Some(SourceBundle {
        prompt,
        seed,
        steps,
        size,
        model_slug,
        format,
        sampler,
        scheduler,
        cfg_scale,
        negative_prompt,
        recipe,
        backend_id,
        inputs_sha256,
        output_sha256,
    })
}

/// Map the historical `"normal"` scheduler spelling written to sidecars back
/// to the wire `"discrete"` name expected by `validate_recipe`.
fn normalize_scheduler(raw: &str) -> String {
    if raw == honkbox_sd_core::SCHEDULER {
        honkbox_sd_core::Scheduler::Discrete.name().to_owned()
    } else {
        raw.to_owned()
    }
}

/// Build an `ImagesGenerationRequest` by applying any bounded overrides over
/// the recorded source bundle so validation goes through the exact existing
/// generation contract.
fn merge_request(source: &SourceBundle, overrides: &JobReplayRequest) -> ImagesGenerationRequest {
    let model = overrides
        .model
        .clone()
        .or_else(|| (!source.model_slug.is_empty()).then(|| source.model_slug.clone()));
    let scheduler = overrides
        .scheduler
        .clone()
        .unwrap_or_else(|| normalize_scheduler(&source.scheduler));
    ImagesGenerationRequest {
        model,
        prompt: overrides
            .prompt
            .clone()
            .unwrap_or_else(|| source.prompt.clone()),
        size: Some(
            overrides
                .size
                .clone()
                .unwrap_or_else(|| source.size.clone()),
        ),
        n: Some(1),
        batch: None,
        grid_axes: None,
        response_format: Some("b64_json".to_owned()),
        output_format: Some(
            overrides
                .output_format
                .clone()
                .unwrap_or_else(|| source.format.clone()),
        ),
        output_compression: None,
        sampler: Some(
            overrides
                .sampler
                .clone()
                .unwrap_or_else(|| source.sampler.clone()),
        ),
        scheduler: Some(scheduler),
        cfg_scale: Some(overrides.cfg_scale.unwrap_or(source.cfg_scale)),
        negative_prompt: overrides
            .negative_prompt
            .clone()
            .or_else(|| source.negative_prompt.clone()),
        seed: Some(overrides.seed.unwrap_or(source.seed)),
        loras: None,
        recipe: overrides.recipe.clone().or_else(|| source.recipe.clone()),
        steps: Some(overrides.steps.unwrap_or(source.steps)),
        hires_fix: None,
        // Replay does not reconstruct backend-only knobs (hires too): the
        // backend default applies. The source bundle still records them.
        vae_tiling: None,
        controlnet: None,
        control_image: None,
        controlnet_strength: None,
        control_type: None,
        vae: None,
        clip: None,
    }
}

fn with_job_id(mut response: Response, job_id: &str) -> Response {
    if let Ok(value) = salvo::http::HeaderValue::from_str(job_id) {
        response.headers_mut().insert("X-Job-Id", value);
    }
    response
}

fn bundle_id_from_dir(dir: &str) -> String {
    PathBuf::from(dir)
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or(dir)
        .to_owned()
}

/// `POST /v1/jobs/{id}/replay`: re-run a recorded generation bundle with
/// optional bounded overrides, without cache lookup and without mutating the
/// original bundle.
#[allow(clippy::too_many_lines)]
#[utoipa::path(
    post,
    path = "/v1/jobs/{id}/replay",
    params(("id" = String, Path, description = "Recorded bundle ULID directory name")),
    request_body = JobReplayRequest,
    responses(
        (status = 200, description = "Fresh replay completed with old/new hashes", body = JobReplayResponse),
        (status = 400, description = "Invalid bundle id or generation override", body = OpenAiError),
        (status = 404, description = "Recorded bundle or model not found", body = OpenAiError),
        (status = 409, description = "Replay job cancelled before completion", body = OpenAiError),
        (status = 429, description = "GPU slot busy", body = OpenAiError),
        (status = 500, description = "Replay generation or bundle write failed", body = OpenAiError)
    )
)]
pub(crate) async fn post_job_replay(
    config: AppConfig,
    id: String,
    overrides: JobReplayRequest,
) -> Response {
    if job_content::validate_id(&id).is_err() {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "job id must be a 26-character Crockford ULID".to_owned(),
            Some("invalid_job_id"),
        );
    }
    let Some(data_dir) = config.data_dir.clone() else {
        return openai_error_response(
            StatusCode::NOT_FOUND,
            "generation record not found".to_owned(),
            Some("generation_record_not_found"),
        );
    };
    let source_dir = data_dir.join("jobs").join(&id);
    let Ok(Some(source)) =
        tokio::task::spawn_blocking(move || load_source_bundle(&source_dir)).await
    else {
        return openai_error_response(
            StatusCode::NOT_FOUND,
            "generation record not found".to_owned(),
            Some("generation_record_not_found"),
        );
    };

    // Validate overrides through the exact existing generation contract
    // before touching the GPU slot.
    let merged = merge_request(&source, &overrides);
    let (width, height, _n, recipe, _hires, format, compression, _delivery) =
        match validate_images_request(&merged, Some("inline")) {
            Ok(valid) => valid,
            Err((message, code)) => {
                if code == "minors_facing_prompt_refused" {
                    return super::safety::minors_refusal(&config, &merged.prompt);
                }
                return openai_error_response(StatusCode::BAD_REQUEST, message, Some(code));
            }
        };
    // Replay renders through `generate_image_bytes_typed`, which applies the
    // backend default tiling; record that same effective policy. The
    // generation route always records it, so without this the replayed
    // inputs hash can never match the source bundle's.
    let vae_tiling = recipe
        .vae_tiling
        .unwrap_or_else(honkbox_sd_core::VaeTiling::vendor_default);
    if let Some(response) =
        reject_unhonored_conditioning(config.sd.backend_id(), false, false, false)
    {
        return response;
    }

    let catalog = config.catalog_snapshot();
    let slug = match overrides
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
    {
        Some(model) => match resolve_sd_model(model, &catalog) {
            Some(slug) => slug.to_owned(),
            None => {
                return openai_error_response(
                    StatusCode::NOT_FOUND,
                    format!(
                        "unknown model {model:?}: not an SD catalog slug or alias (see GET /v1/models)"
                    ),
                    Some("model_not_found"),
                );
            }
        },
        None => {
            if source.model_slug.is_empty() {
                config.sd_model.clone().unwrap_or_default()
            } else {
                source.model_slug.clone()
            }
        }
    };
    if let Err(refusal) =
        crate::catalog::license_gate::gate(&slug, &catalog, crate::config::licenses())
    {
        return openai_error_response(
            LicenseRefusal::status(),
            refusal.message(),
            Some(refusal.code()),
        );
    }

    // No cache lookup on replay: always acquire a fresh GPU lease and mint a
    // fresh registry job id.
    let (lease, job) = match admit_then_register(
        crate::jobs_registry::global(),
        crate::admission::acquire(honkbox_residency::ResourceKind::Sd).await,
        crate::jobs_registry::JobKind::Images,
        Some(slug.clone()),
        true,
    ) {
        Ok(pair) => pair,
        Err((status, message)) => return openai_error_response(status, message, None),
    };

    let mut policy = crate::jobs::policy_decisions::PolicyDecisionLog::new(job.id().to_owned());
    let _ = super::safety::minors_decision(&mut policy, &merged.prompt);

    let pipeline = Arc::clone(&config.sd);
    let backend_id = pipeline.backend_id();
    let engine_version = honkbox_sd_core::engine_version_for(backend_id);
    let model_sha256 = resolve_sd_model(&slug, &catalog)
        .and_then(|s| super::resolve_model_entry(s, &catalog))
        .map(|entry| PathBuf::from(&entry.path))
        .as_deref()
        .and_then(crate::downloads::artifact_sha256);
    let checkpoint_base = resolve_sd_model(&slug, &catalog)
        .or(config.sd_model.as_deref())
        .and_then(|s| base_model_of(s, &catalog));
    let started = Instant::now();
    let txt2img = honkbox_sd_core::Txt2ImgRequest {
        seed: recipe.seed_base,
        steps: recipe.steps,
        prompt: merged.prompt.clone(),
        width,
        height,
        model_slug: slug.clone(),
        clip: None,
        vae: None,
        sampler: Some(recipe.sampler),
        scheduler: Some(recipe.scheduler),
        cfg_scale: Some(recipe.cfg_scale),
        negative_prompt: recipe.negative_prompt.clone(),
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
    let executed_kernel = pipeline.executed_kernel_for(&txt2img).map(str::to_owned);
    let cancel = new_image_cancel_flag();
    let bytes = match generate_image_bytes_typed(
        pipeline,
        txt2img,
        format,
        compression,
        cancel,
        job.token().clone(),
    )
    .await
    {
        Ok(bytes) => bytes,
        Err(GenerationFailure::Cancelled) => {
            return with_job_id(
                openai_error_response(
                    StatusCode::CONFLICT,
                    image_cancel_mid_generation(job.id(), 1, 1, 0),
                    Some("job_cancelled"),
                ),
                job.id(),
            );
        }
        Err(GenerationFailure::UnsupportedConditioning(field)) => {
            return with_job_id(
                openai_error_response(
                    StatusCode::NOT_IMPLEMENTED,
                    format!("{field} is not supported by the configured {backend_id:?} pipeline"),
                    Some("conditioning_unsupported"),
                ),
                job.id(),
            );
        }
        Err(GenerationFailure::Failed(message)) => {
            return with_job_id(
                openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    message,
                    Some("generation_failed"),
                ),
                job.id(),
            );
        }
    };

    let annotations =
        match super::safety::nsfw_decision(&config, &mut policy, &bytes, format.extension()) {
            Ok(annotations) => annotations,
            Err((status, message, code)) => {
                return with_job_id(openai_error_response(status, message, Some(code)), job.id());
            }
        };
    let mut bundle_annotations: Vec<_> = annotations
        .iter()
        .map(super::nsfw::bundle_annotation)
        .collect();
    bundle_annotations.push(super::images_recipe::vae_tiling_annotation(vae_tiling));
    let bundle_inputs = crate::jobs::BundleInputs {
        model_slug: slug,
        prompt: merged.prompt,
        seed: recipe.seed_base,
        steps: recipe.steps,
        width,
        height,
        format,
        backend_id,
        model_sha256,
        engine_version,
        sampler: recipe.sampler.name().to_owned(),
        executed_kernel,
        scheduler: image_scheduler_name(recipe.scheduler),
        cfg_scale: recipe.cfg_scale,
        negative_prompt: recipe.negative_prompt,
        loras: Vec::new(),
        strength: None,
        mask_mode: None,
        mask_sha256: None,
        checkpoint_base_model: checkpoint_base.map(str::to_owned),
        recipe: recipe.name.map(str::to_owned),
        hires: None,
        annotations: bundle_annotations,
        provenance: None,
    };
    let record = crate::jobs::image_metadata::generation_record(&bundle_inputs);
    let bytes = match crate::jobs::image_metadata::embed_record(&bytes, format, &record) {
        Ok(bytes) => bytes,
        Err(message) => {
            return with_job_id(
                openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    message,
                    Some("metadata_write_failed"),
                ),
                job.id(),
            );
        }
    };
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let new_dir = match write_generation_bundle_strict_with_media(
        &config,
        &bundle_inputs,
        &bytes,
        elapsed_ms,
        &crate::jobs::BundleMediaMeta::default(),
        &mut policy,
    ) {
        Ok(dir) => dir,
        Err(message) => {
            return with_job_id(
                openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    message,
                    Some("bundle_write_failed"),
                ),
                job.id(),
            );
        }
    };
    let replayed_inputs_sha256 = crate::jobs::determinism::bundle_record_hash(&bundle_inputs);
    let replayed_output_sha256 = crate::jobs::determinism::sha256_hex(&bytes);
    let output_hash_match = source
        .output_sha256
        .as_deref()
        .is_some_and(|old| old == replayed_output_sha256);
    let job_id = job.id().to_owned();
    drop(lease);

    let reply = JobReplayResponse {
        original_bundle_id: id,
        job_id: job_id.clone(),
        bundle_id: bundle_id_from_dir(&new_dir),
        original_inputs_sha256: source.inputs_sha256,
        replayed_inputs_sha256,
        original_output_sha256: source.output_sha256,
        replayed_output_sha256,
        output_hash_match,
        original_backend_id: source.backend_id,
        replayed_backend_id: backend_id.to_owned(),
        determinism_profile: crate::jobs::determinism::profile_for_sd_backend(backend_id)
            .label()
            .to_owned(),
        cache_hit: false,
    };
    with_job_id(json_response(StatusCode::OK, reply), &job_id)
}
