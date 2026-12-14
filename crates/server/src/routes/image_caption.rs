//! `POST /v1/images/caption` — image-ops-style caption operation writing an
//! additive alt-text `caption.json` sidecar (`TASK-caption-alt-text-sidecar`).

use base64::Engine as _;
use honkbox_api_types::{ImageCaptionRequest, ImageCaptionResponse, OpenAiError};
use salvo::http::StatusCode;
use salvo::prelude::{Depot, Json, Request, Response};

use super::caption_sidecar::{
    CAPTION_SCHEMA_VERSION, CaptionRequest, Captioner, StubCaptioner, bound_description,
    write_caption_sidecar,
};
use crate::salvo_support::{config, json, respond};

use super::AppConfig;
use super::openai_constraints::openai_error_response;

fn decode_image_b64(raw: &str) -> Result<Vec<u8>, String> {
    let trimmed = raw.trim();
    let payload = if let Some(rest) = trimmed.strip_prefix("data:") {
        rest.split_once(";base64,")
            .map(|(_, b64)| b64)
            .ok_or_else(|| "data URI must use ;base64, encoding".to_owned())?
    } else {
        trimmed
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|err| format!("invalid base64 image payload: {err}"))?;
    if bytes.is_empty() {
        return Err("image_b64 decoded to empty bytes".to_owned());
    }
    Ok(bytes)
}

fn validate_job_id(raw: Option<String>) -> Result<String, String> {
    match raw {
        None => Ok(ulid::Ulid::new().to_string()),
        Some(id) => {
            let trimmed = id.trim();
            if trimmed.is_empty()
                || trimmed.len() > 64
                || !trimmed
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
            {
                return Err(
                    "job_id must be 1..=64 ASCII alphanumeric, `-`, or `_` characters".to_owned(),
                );
            }
            Ok(trimmed.to_owned())
        }
    }
}

/// `POST /v1/images/caption`: describe an image via the captioner seam and
/// write a bounded `description` into `data_dir/jobs/job_id/caption.json`.
#[utoipa::path(
    post,
    path = "/v1/images/caption",
    request_body = ImageCaptionRequest,
    responses(
        (status = 200, description = "Bounded alt-text caption and sidecar status", body = ImageCaptionResponse),
        (status = 400, description = "Invalid image payload or job_id", body = OpenAiError),
    )
)]
pub(crate) async fn post_image_caption(config: &AppConfig, req: ImageCaptionRequest) -> Response {
    let image_bytes = match decode_image_b64(&req.image_b64) {
        Ok(bytes) => bytes,
        Err(msg) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                msg,
                Some("invalid_caption_request"),
            );
        }
    };
    let job_id = match validate_job_id(req.job_id) {
        Ok(id) => id,
        Err(msg) => {
            return openai_error_response(StatusCode::BAD_REQUEST, msg, Some("invalid_job_id"));
        }
    };

    let captioner = StubCaptioner;
    let prompt_hint = req.prompt_hint;

    if let Some(data_dir) = config.data_dir.as_deref() {
        let bundle_dir = data_dir.join("jobs").join(&job_id);
        let written = tokio::task::spawn_blocking(move || {
            let cap_req = CaptionRequest {
                image_bytes: &image_bytes,
                prompt_hint: prompt_hint.as_deref(),
            };
            write_caption_sidecar(&bundle_dir, &StubCaptioner, &cap_req)
        })
        .await;
        let body = match written {
            Ok(Ok((_path, sidecar))) => ImageCaptionResponse {
                job_id,
                schema_version: sidecar.schema_version,
                description: sidecar.description,
                backend_id: sidecar.backend_id,
                truncated: sidecar.truncated,
                image_sha256: sidecar.image_sha256,
                sidecar_written: true,
            },
            Ok(Err(err)) => {
                return openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    err.to_string(),
                    Some("caption_sidecar_error"),
                );
            }
            Err(err) => {
                return openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("caption worker failed: {err}"),
                    Some("caption_sidecar_error"),
                );
            }
        };
        let mut response = Response::new();
        response.status_code(StatusCode::OK);
        response.render(Json(body));
        return response;
    }

    let cap_req = CaptionRequest {
        image_bytes: &image_bytes,
        prompt_hint: prompt_hint.as_deref(),
    };
    let raw = match captioner.describe(&cap_req) {
        Ok(text) => text,
        Err(err) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                err.to_string(),
                Some("caption_backend_error"),
            );
        }
    };
    let (description, truncated) = match bound_description(&raw) {
        Ok(bounded) => bounded,
        Err(err) => {
            return openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                err.to_string(),
                Some("caption_empty_description"),
            );
        }
    };
    let body = ImageCaptionResponse {
        job_id,
        schema_version: CAPTION_SCHEMA_VERSION,
        description,
        backend_id: captioner.backend_id().to_owned(),
        truncated,
        image_sha256: String::new(),
        sidecar_written: false,
    };

    let mut response = Response::new();
    response.status_code(StatusCode::OK);
    response.render(Json(body));
    response
}

/// Salvo endpoint for `POST /v1/images/caption`.
#[salvo::handler]
pub(crate) async fn post_image_caption_endpoint(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) {
    req.set_secure_max_size(8 * 1024 * 1024);
    let cfg = config(depot);
    let body = match json::<ImageCaptionRequest>(req).await {
        Ok(body) => body,
        Err(error) => {
            let detail = error.detail.unwrap_or_default();
            return respond(
                res,
                openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!("invalid image caption request: {detail}"),
                    Some("invalid_caption_request"),
                ),
            );
        }
    };
    respond(res, post_image_caption(&cfg, body).await);
}
