//! `POST /v1/image-ops` — the bounded CPU image-op route, extracted from
//! `routes.rs`.
//!
//! The router registration stays in `routes.rs`: the `OpenAPI` coverage
//! gate scans that file for `.route()` calls. Only the handler and its
//! request validation live here.

use honkbox_api_types::{
    ImageOpCommand, ImageOpIdempotencyConflict, ImageOpRequest, ImageOpResponse, OpenAiError,
    OpenAiErrorDetail,
};
use salvo::http::{HeaderMap, StatusCode};
use salvo::prelude::{Depot, Json, Request, Response};
use sha2::{Digest as _, Sha256};

use super::image_ops_dedup::{IMAGE_OP_DEDUP, ImageOpKey, ImageOpReservation, sha256_hex};
use super::image_ops_limits::{IMAGE_OP_ID_MAX_CHARS, IMAGE_OP_MAX_INPUTS};
use super::image_ops_params::validate_image_op_params;
use super::image_ops_settle::execute_image_op;
use super::images_inputs::{parse_output_compression, parse_output_format};
use super::middleware::image_op_identity;
use super::openai_constraints::{json_response as envelope_response, openai_error_response};
use super::runtime_config;
use super::{AppConfig, chat_prep::with_job_id};
use crate::salvo_support::{config, json, respond};

/// A JSON response with compact JSON body and `application/json` content type.
fn json_response<T: serde::Serialize + Send>(value: T) -> Response {
    let mut response = Response::default();
    response.headers.insert(
        salvo::http::header::CONTENT_TYPE,
        salvo::http::HeaderValue::from_static("application/json"),
    );
    response.render(Json(value));
    response
}

/// A named image-op rejection: status + message + error code — the shape
/// the validators return and the handler turns into the envelope response
/// (the same pattern as `validate_images_request`).
pub(super) type ImageOpRejection = (StatusCode, String, Option<&'static str>);

/// Validate an image-op request (reject-not-clamp, named 400s): id/client
/// string caps, batch cap, output container, JPEG quality, and the per-op
/// param bounds. `Err(ImageOpRejection)` is the named 400.
pub(super) fn validate_image_op_request(
    req: &ImageOpRequest,
) -> Result<(honkbox_sd_core::OutputFormat, Option<u8>), ImageOpRejection> {
    // The attempt is opaque — never parsed — and bounded to URL-safe ASCII
    // so it is safe to log and to carry in sidecars verbatim.
    if !(1..=IMAGE_OP_ID_MAX_CHARS).contains(&req.request_id.len())
        || !req
            .request_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "request_id must be 1..={IMAGE_OP_ID_MAX_CHARS} characters of [A-Za-z0-9_-]; got {} characters",
                req.request_id.chars().count()
            ),
            Some("invalid_image_op_request_id"),
        ));
    }
    // Matting returns the sidecar's own PNG: honkbox never re-encodes the
    // cutout, so it cannot carry a colour profile. Rejected, never ignored.
    if req.preserve_color_profile && matches!(req.command, ImageOpCommand::Matting) {
        return Err((
            StatusCode::BAD_REQUEST,
            "preserve_color_profile is not available for matting: the cutout is the sidecar's own PNG, never re-encoded here — resubmit without the flag".to_owned(),
            Some("invalid_image_op_matting_profile"),
        ));
    }
    if let Some(client) = req.client.as_deref()
        && (client.is_empty() || client.chars().count() > IMAGE_OP_ID_MAX_CHARS)
    {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "client must be 1..={IMAGE_OP_ID_MAX_CHARS} characters; got {}",
                client.chars().count()
            ),
            Some("invalid_image_op_request"),
        ));
    }
    if req.inputs.is_empty() || req.inputs.len() > IMAGE_OP_MAX_INPUTS {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "inputs must contain 1..={IMAGE_OP_MAX_INPUTS} images; got {}",
                req.inputs.len()
            ),
            Some("invalid_image_op_inputs"),
        ));
    }
    // Output container: the registry is the source of truth (omitted =
    // PNG); unknown names are a named 400 listing the registry-derived
    // accepted values.
    let format = match req.output_format.as_deref().map(str::trim) {
        None => honkbox_sd_core::OutputFormat::Png,
        Some(raw) => parse_output_format(raw)
            .map_err(|(message, code)| (StatusCode::BAD_REQUEST, message, Some(code)))?,
    };
    let jpeg_quality = parse_output_compression(req.output_compression.as_ref())
        .map_err(|(message, code)| (StatusCode::BAD_REQUEST, message, Some(code)))?;
    // Matting is PNG-in/PNG-out (RGBA cutout): any other output container
    // is a named 400, never a silent re-encode of the cutout.
    if matches!(req.command, ImageOpCommand::Matting)
        && !matches!(format, honkbox_sd_core::OutputFormat::Png)
    {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "matting output must be png (the RGBA cutout); got {} — rejected, not converted",
                format.name()
            ),
            Some("invalid_image_op_matting_output"),
        ));
    }
    validate_image_op_params(&req.command)
        .map_err(|(message, code)| (StatusCode::BAD_REQUEST, message, Some(code)))?;
    Ok((format, jpeg_quality))
}

/// `POST /v1/image-ops` (epic-editor-integration): one bounded CPU op over
/// `1..=8` inputs — resize/crop/rotate/grayscale/format/matting — deterministic by
/// construction (Lanczos3, fixed encoders), with idempotency keyed on the
/// `(consumer, grant, request_id)` triple (same triple + same canonical
/// command replays the first job's response byte-identically, no double
/// execution; same triple + different command is a named 409 carrying both
/// command digests; an unknown credential or a missing grant is refused
/// before the ledger). The job is registry-visible while live (kind
/// `image_ops`, cancel honored BETWEEN inputs), its lifecycle streams on
/// `GET /v1/events`, and the result bundle lands under
/// `<data_dir>/jobs/{bundle}/` via the existing jobs path (sidecar: command
/// hash, input/output hashes, tool version, attempts, outcome). Inputs are
/// data URIs or this server's own bundle artifacts only — no paths, no
/// `file://`, no remote URLs (nothing is fetched, so there is no SSRF
/// surface). The Tier 0 ops are exactly what the in-process image crate
/// covers (TASK-cheap-ops-spike), so they have no 501 path — unknown
/// op tags are a 400 from parsing. Metadata policy
/// (TASK-img-meta-preserve-forward) is strip-by-default for every op: the
/// encoder receives pixels only, so EXIF, XMP and IPTC never travel, and
/// `preserve_color_profile` opts in to carrying an input's RGB ICC profile
/// alone (the `ops.json` sidecar records the policy and each input's
/// outcome). Matting is the one sidecar op:
/// PNG-in/PNG-out through `HONKBOX_MATTING_URL`, an honest 501
/// (`matting_unavailable`) while unconfigured. The capabilities
/// advertisement lists the vocabulary plus the sidecar liveness flag.
#[utoipa::path(
    post,
    path = "/v1/image-ops",
    request_body = ImageOpRequest,
    responses(
        (status = 200, description = "One output per input, in order", body = ImageOpResponse),
        (status = 400, description = "Unknown field, unknown op, out-of-range params, oversized batch, bad input container/data URI/ artifact, unknown output_format or output_compression, or a request_id outside [A-Za-z0-9_-]{1,128}, or preserve_color_profile with matting (invalid_image_op_matting_profile)", body = OpenAiError),
        (status = 401, description = "Unknown bearer credential (invalid_api_key): refused before the idempotency ledger", body = OpenAiError),
        (status = 403, description = "Credential without the write grant (insufficient_scope): refused before the idempotency ledger", body = OpenAiError),
        (status = 409, description = "Idempotency conflict (idempotency-conflict): the same consumer, grant and request_id already answered a different canonical command; expected_hash and got_hash sit beside the error envelope. A job cancelled between inputs answers the error envelope alone with job_cancelled", body = ImageOpIdempotencyConflict),
        (status = 429, description = "CPU admission busy (ledger)", body = OpenAiError),
        (status = 501, description = "Matting sidecar unconfigured (matting_unavailable)", body = OpenAiError),
        (status = 500, description = "Decode/transform/encode failed", body = OpenAiError)
    )
)]
pub(crate) async fn post_image_ops(
    config: &AppConfig,
    headers: &HeaderMap,
    req: ImageOpRequest,
) -> Response {
    let (format, jpeg_quality) = match validate_image_op_request(&req) {
        Ok(validated) => validated,
        Err((status, message, code)) => {
            return openai_error_response(status, message, code);
        }
    };
    // Canonical command hash: command + inputs + output container/quality +
    // the colour-profile opt-in only. Self-declared `client` and
    // `request_id` are deliberately excluded so changing a label on a retry
    // still replays the first execution.
    let canonical = serde_json::json!({
        "command": &req.command,
        "inputs": &req.inputs,
        "output_format": &req.output_format,
        "output_compression": &req.output_compression,
        "preserve_color_profile": req.preserve_color_profile,
    });
    let command_sha256: [u8; 32] =
        Sha256::digest(serde_json::to_vec(&canonical).unwrap_or_default()).into();
    // The identity is resolved BEFORE the ledger is touched: an unknown
    // credential or a missing grant is the named 401/403 and never an
    // entry. The ledger key is the whole (consumer, grant, attempt) triple.
    let identity = match image_op_identity(config, &runtime_config::scope_facts().1, headers).await
    {
        Ok(identity) => identity,
        Err(refusal) => return refusal.response(),
    };
    let key = ImageOpKey {
        consumer: identity.consumer,
        grant: identity.grant,
        attempt: req.request_id.clone(),
    };
    let reserved = {
        // std mutex, no await inside: reserve-or-conflict is decided here.
        let mut dedup = IMAGE_OP_DEDUP
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match dedup.reserve(key.clone(), command_sha256) {
            ImageOpReservation::Conflict { expected, got } => {
                return conflict_response(&req.request_id, expected, got);
            }
            ImageOpReservation::Execute(entry) => (entry, false),
            ImageOpReservation::Replay(entry) => (entry, true),
        }
    };
    let (entry, is_replay) = reserved;
    // Single flight: whether this caller is the executor or a waiting
    // retry, `get_or_init` runs the execution exactly once per entry —
    // concurrent same-key retries all await the same settled outcome.
    let cmd = req.clone();
    let cfg = config.clone();
    let settled = entry
        .outcome
        .get_or_init(|| async move {
            execute_image_op(&cfg, &cmd, command_sha256, format, jpeg_quality).await
        })
        .await
        .clone();
    if !is_replay {
        // Exactly one caller owns the entry: a success stays remembered
        // (bounded), a failure is forgotten so a genuine retry re-executes.
        let retained = match &settled.response {
            Ok(response) => {
                256 + response
                    .outputs
                    .iter()
                    .map(|out| out.b64_json.len())
                    .sum::<usize>()
            }
            Err((_, message, _)) => 128 + message.len(),
        };
        let mut dedup = IMAGE_OP_DEDUP
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if settled.response.is_ok() {
            dedup.remember(&key, retained);
        } else {
            dedup.forget(&key);
        }
    }
    let response = match &settled.response {
        Ok(body) => json_response(body.clone()),
        Err((status, message, code)) => {
            openai_error_response(*status, message.clone(), code.as_deref())
        }
    };
    match settled.job_id.as_deref() {
        Some(job_id) => with_job_id(response, job_id),
        None => response,
    }
}

/// `409 idempotency-conflict`: the key already answered a different
/// canonical command. Both digests travel beside the error envelope.
fn conflict_response(request_id: &str, expected: [u8; 32], got: [u8; 32]) -> Response {
    envelope_response(
        StatusCode::CONFLICT,
        ImageOpIdempotencyConflict {
            error: OpenAiErrorDetail {
                message: format!(
                    "request_id {request_id:?} was already used with a different command — retries must resend the identical request; use a fresh request_id for different work"
                ),
                error_type: "invalid_request_error".to_owned(),
                param: Some("request_id".to_owned()),
                code: Some("idempotency-conflict".to_owned()),
            },
            expected_hash: sha256_hex(&expected),
            got_hash: sha256_hex(&got),
        },
    )
}

/// Salvo endpoint: parse once, then render the handler's Salvo response byte-for-byte.
#[salvo::handler]
pub(crate) async fn post_image_ops_endpoint(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) {
    req.set_secure_max_size(2 * 1024 * 1024);
    let config = config(depot);
    let body = match json::<ImageOpRequest>(req).await {
        Ok(body) => body,
        Err(error) => {
            // deny_unknown_fields / malformed JSON / wrong types all land
            // here as one named 400 carrying serde's specific message.
            let detail = error.detail.unwrap_or_default();
            return respond(
                res,
                openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!("invalid image-op request: {detail}"),
                    Some("invalid_image_op_request"),
                ),
            );
        }
    };
    respond(res, post_image_ops(&config, req.headers(), body).await);
}
