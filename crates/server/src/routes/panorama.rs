//! `POST /v1/jobs/location-panorama`: text → 2:1 equirect sky as a
//! supervised job (`kind=location_panorama`), the cheapest location value
//! for loop-lore (FEAT-location-panorama).
//!
//! Pipeline: one SD generation at `1024x512` under the `sd` admission
//! bucket, then the CPU-side [`projection`] (wrap-around seam blend +
//! preview). No PanoDiT-class model is bundled — the bundle manifest names
//! the method `sd_wrap_blend` and `panorama_model: "none"`, so a consumer
//! never mistakes it for a Tencent-community panorama model. The bundle is
//! manifest-last: `final_00.png` (equirect), `panorama_preview.png`, then
//! `panorama.json` with the source → equirect → preview sha chain.

#[path = "panorama/job.rs"]
mod job;
#[path = "panorama/projection.rs"]
pub(crate) mod projection;

use honkbox_api_types::{LocationPanoramaAccepted, LocationPanoramaRequest};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::AppConfig;
use super::chat_prep::{admit_then_register, with_job_id};
use projection::PROJECTION_ID;

/// Equirect output size: 2:1, within every SD checkpoint's trained range.
pub(crate) const PANORAMA_WIDTH: u32 = 1024;
/// Equirect output height.
pub(crate) const PANORAMA_HEIGHT: u32 = 512;
/// Largest accepted blend band (a quarter of the width).
pub(crate) const PANORAMA_MAX_BLEND_PX: u32 = 256;
/// Largest accepted step count.
pub(crate) const PANORAMA_MAX_STEPS: u32 = 50;
/// Longest accepted prompt or negative prompt, in bytes.
pub(crate) const PANORAMA_MAX_PROMPT_BYTES: usize = 4000;
/// Default blend band in pixels.
const DEFAULT_BLEND_PX: u32 = 64;
/// Default step count.
const DEFAULT_STEPS: u32 = 20;
/// Default seed (a fixed value, so an omitted seed replays the same sky).
const DEFAULT_SEED: u64 = 0;

/// `POST /v1/jobs/location-panorama`: admit one panorama job and answer
/// `202` with its id. The equirect, its preview and the manifest land in the
/// job bundle under `<data_dir>/jobs/<ulid>/`.
#[utoipa::path(
    post,
    path = "/v1/jobs/location-panorama",
    request_body = LocationPanoramaRequest,
    responses(
        (status = 202, description = "Job accepted; equirect + preview + manifest land in the job bundle", body = LocationPanoramaAccepted),
        (status = 400, description = "Empty/oversized prompt, out-of-range `steps` or `seam_blend_px` (`invalid_panorama_request`)", body = honkbox_api_types::OpenAiError),
        (status = 412, description = "SD model license gate refused the request", body = honkbox_api_types::OpenAiError),
        (status = 429, description = "Admission queue full or wait exceeded", body = honkbox_api_types::OpenAiError),
        (status = 503, description = "No data dir for the job bundle (`panorama_storage_unavailable`)", body = honkbox_api_types::OpenAiError)
    )
)]
// ponytail: single route handler; splitting would add wiring for no behavior change.
#[allow(clippy::too_many_lines)]
pub(crate) async fn post_location_panorama(
    config: AppConfig,
    body: Result<LocationPanoramaRequest, String>,
) -> Response {
    let req = match body {
        Ok(req) => req,
        Err(detail) => {
            return super::openai_error_response(
                StatusCode::BAD_REQUEST,
                format!("invalid location-panorama request: {detail}"),
                Some("invalid_panorama_request"),
            );
        }
    };
    let seed = req.seed.unwrap_or(DEFAULT_SEED);
    let steps = req.steps.unwrap_or(DEFAULT_STEPS);
    let seam_blend_px = req.seam_blend_px.unwrap_or(DEFAULT_BLEND_PX);
    let negative_prompt = req
        .negative_prompt
        .filter(|negative| !negative.trim().is_empty());
    if let Some(message) = validate_panorama(
        &req.prompt,
        negative_prompt.as_deref(),
        steps,
        seam_blend_px,
    ) {
        return super::openai_error_response(
            StatusCode::BAD_REQUEST,
            message,
            Some("invalid_panorama_request"),
        );
    }
    if let Err((message, code)) = super::images_inputs::validate_prompt_safety(&req.prompt) {
        if code == "minors_facing_prompt_refused" {
            return super::safety::minors_refusal(&config, &req.prompt);
        }
        return super::openai_error_response(StatusCode::BAD_REQUEST, message, Some(code));
    }
    let Some(data_dir) = config.data_dir.clone() else {
        return super::openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "no data dir: location-panorama job bundles are disabled".to_owned(),
            Some("panorama_storage_unavailable"),
        );
    };
    let slug = config.sd_model.clone().unwrap_or_default();
    // License gate before GPU admission / bundle writes (same gate as
    // `/v1/images/generations`).
    let catalog = config.catalog_snapshot();
    if let Err(refusal) =
        crate::catalog::license_gate::gate(&slug, &catalog, crate::config::licenses())
    {
        return super::openai_error_response(
            crate::catalog::license_gate::LicenseRefusal::status(),
            refusal.message(),
            Some(refusal.code()),
        );
    }
    let backend_id = config.sd.backend_id();
    let txt2img = honkbox_sd_core::Txt2ImgRequest {
        prompt: req.prompt,
        seed,
        steps,
        width: PANORAMA_WIDTH,
        height: PANORAMA_HEIGHT,
        model_slug: slug.clone(),
        clip: None,
        vae: None,
        sampler: None,
        scheduler: None,
        cfg_scale: None,
        negative_prompt: negative_prompt.clone(),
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
    let executed_kernel = config.sd.executed_kernel_for(&txt2img);
    let inputs = crate::jobs::BundleInputs {
        model_slug: slug.clone(),
        prompt: txt2img.prompt.clone(),
        seed,
        steps,
        width: PANORAMA_WIDTH,
        height: PANORAMA_HEIGHT,
        format: honkbox_sd_core::OutputFormat::Png,
        backend_id,
        model_sha256: None,
        engine_version: honkbox_sd_core::engine_version_for(backend_id),
        sampler: honkbox_sd_core::SAMPLER.to_owned(),
        executed_kernel: executed_kernel.map(str::to_owned),
        scheduler: honkbox_sd_core::SCHEDULER.to_owned(),
        cfg_scale: honkbox_sd_core::SD15_RECIPE.cfg_scale,
        negative_prompt,
        loras: Vec::new(),
        strength: None,
        mask_mode: None,
        mask_sha256: None,
        checkpoint_base_model: None,
        recipe: Some("location-panorama".to_owned()),
        hires: None,
        annotations: Vec::new(),
        provenance: None,
    };
    let plan = job::Plan {
        txt2img,
        inputs,
        seam_blend_px,
    };
    // Admission first, registration second (a 429 has no registered job).
    // Interruptible: the token is bridged into the pipeline's cancel flag —
    // sd-cpp aborts mid-sampling, the stub stops between rows.
    let (lease, guard) = match admit_then_register(
        crate::jobs_registry::global(),
        crate::admission::acquire(honkbox_residency::ResourceKind::Sd).await,
        crate::jobs_registry::JobKind::LocationPanorama,
        Some(slug),
        true,
    ) {
        Ok(pair) => pair,
        Err((status, message)) => return super::openai_error_response(status, message, None),
    };
    let job_id = guard.id().to_owned();
    let token = guard.token().clone();
    let pipeline = std::sync::Arc::clone(&config.sd);
    tokio::task::spawn_blocking(move || {
        let _lease = lease;
        let _guard = guard;
        job::run_job(&pipeline, &plan, &token, &data_dir);
    });
    with_job_id(
        super::openai_constraints::json_response(
            StatusCode::ACCEPTED,
            LocationPanoramaAccepted {
                job_id: job_id.clone(),
                status: "queued".to_owned(),
                width: PANORAMA_WIDTH,
                height: PANORAMA_HEIGHT,
                projection: PROJECTION_ID.to_owned(),
            },
        ),
        &job_id,
    )
}

/// The one validation gate for every named `invalid_panorama_request`.
fn validate_panorama(
    prompt: &str,
    negative: Option<&str>,
    steps: u32,
    seam_blend_px: u32,
) -> Option<String> {
    if prompt.trim().is_empty() {
        return Some("prompt must not be empty".to_owned());
    }
    if prompt.len() > PANORAMA_MAX_PROMPT_BYTES {
        return Some(format!("prompt exceeds {PANORAMA_MAX_PROMPT_BYTES} bytes"));
    }
    if negative.is_some_and(|text| text.len() > PANORAMA_MAX_PROMPT_BYTES) {
        return Some(format!(
            "negative_prompt exceeds {PANORAMA_MAX_PROMPT_BYTES} bytes"
        ));
    }
    if steps == 0 || steps > PANORAMA_MAX_STEPS {
        return Some(format!("steps must be within 1..={PANORAMA_MAX_STEPS}"));
    }
    if seam_blend_px > PANORAMA_MAX_BLEND_PX {
        return Some(format!(
            "seam_blend_px must be within 0..={PANORAMA_MAX_BLEND_PX}"
        ));
    }
    None
}
