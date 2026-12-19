//! Managed-download routes, extracted from `routes.rs`.
//!
//! Only the handlers and their private helpers live here: production routes
//! are mounted in `salvo_routes/*.rs`, and the `OpenAPI` coverage gate reads
//! those `Router::with_path(...)` builders.

use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::openai_constraints::json_response;
use honkbox_api_types::{
    DownloadAccepted, DownloadCapability, DownloadIntegrity, DownloadList, DownloadProfileAccepted,
    DownloadProvider, DownloadProviderCapability, DownloadRequest, DownloadState,
    DownloadVerifyRequest, DownloadVerifyResult,
};

use super::AppConfig;

/// Map an enqueue error onto the HTTP contract: caller payload problems are
/// 400, server-side root/IO problems are 500 (same split as
/// `swap_rejection`'s unknown-vs-failed).
pub(super) fn enqueue_rejection(err: &crate::downloads::EnqueueError) -> (StatusCode, String) {
    let message = err.to_string();
    let status = match err {
        crate::downloads::EnqueueError::NoModelsRoot
        | crate::downloads::EnqueueError::CreateDir(_)
        | crate::downloads::EnqueueError::Metadata(_) => StatusCode::INTERNAL_SERVER_ERROR,
        crate::downloads::EnqueueError::TargetBusy(_) => StatusCode::CONFLICT,
        _ => StatusCode::BAD_REQUEST,
    };
    (status, message)
}

/// Error body in the documented `OpenAI` envelope (status codes unchanged).
fn text_response(status: StatusCode, message: String) -> Response {
    super::openai_constraints::openai_error_response(status, message, None)
}

/// Map a bootstrap planning/enqueue failure onto the HTTP contract with the
/// named machine-readable error code preserved in the message.
fn bootstrap_rejection(err: &crate::downloads::bootstrap::BootstrapError) -> Response {
    use crate::downloads::bootstrap::BootstrapError;
    let message = format!("{}: {err}", err.code());
    let status = match err {
        BootstrapError::UnknownProfile(_) | BootstrapError::UnpinnedArtifact { .. } => {
            StatusCode::BAD_REQUEST
        }
        BootstrapError::DestinationConflict { .. } => StatusCode::CONFLICT,
        BootstrapError::Plan { source, .. } | BootstrapError::Enqueue { source, .. } => {
            enqueue_rejection(source).0
        }
    };
    text_response(status, message)
}

/// Partial-enqueue: some downloads were already accepted before an enqueue
/// failure. Return the error status with an `OpenAI` error envelope plus the
/// accepted downloads so the caller can track/cancel them (no silent loss).
fn bootstrap_partial_enqueue_response(
    profile: &str,
    err: &crate::downloads::bootstrap::BootstrapError,
) -> Option<Response> {
    let crate::downloads::bootstrap::BootstrapError::Enqueue {
        role: _,
        source,
        accepted,
    } = err
    else {
        return None;
    };
    if accepted.is_empty() {
        return None;
    }
    let (status, _) = enqueue_rejection(source);
    let message = format!("{}: {err}", err.code());
    let error_type = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    let downloads: Vec<DownloadProfileAccepted> = accepted
        .iter()
        .map(|item| DownloadProfileAccepted {
            role: item.role.clone(),
            id: item.accepted.id.clone(),
            state: item.accepted.state,
        })
        .collect();
    Some(json_response(
        status,
        serde_json::json!({
            "error": {
                "message": message,
                "type": error_type,
                "param": serde_json::Value::Null,
                "code": err.code(),
            },
            "profile": profile,
            "downloads": downloads,
        }),
    ))
}

/// `POST /v1/downloads`: start one managed download into the configured
/// models root. `{repo, file, kind}` derives the `HuggingFace` resolve URL
/// (and enforces the LFS sha256 when the repo API publishes one); `url` is
/// the direct-source alternative. A second pull of the same target file
/// joins the in-flight download (same id); a target that already exists
/// resolves immediately as `done` + `already_present`.
#[utoipa::path(
    post,
    path = "/v1/downloads",
    request_body = DownloadRequest,
    responses(
        (status = 202, description = "Download accepted", body = DownloadAccepted),
        (status = 400, description = "Missing/ambiguous source, bad repo id, or unusable file name"),
        (status = 500, description = "No managed models root or target directory create failed")
    )
)]
pub(crate) async fn post_download(config: AppConfig, body: Vec<u8>) -> Response {
    let mut value: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(value) => value,
        Err(err) => {
            return text_response(StatusCode::BAD_REQUEST, format!("invalid JSON body: {err}"));
        }
    };
    // Additive optional `profile` field on the existing route: named curated
    // profiles expand to exact download requests. Dry-run aggregates per-item
    // plans; submit loops the existing manager enqueue path. A profile request
    // may carry only `profile` and optional `dry_run`; combining it with any
    // ordinary artifact field is refused rather than silently ignoring a side.
    if value.get("profile").is_some() {
        if let Some(object) = value.as_object() {
            let mut extras: Vec<&str> = object
                .keys()
                .map(String::as_str)
                .filter(|key| !matches!(*key, "profile" | "dry_run"))
                .collect();
            if !extras.is_empty() {
                extras.sort_unstable();
                return text_response(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "{}: profile cannot be combined with download fields ({})",
                        crate::downloads::bootstrap::ERROR_CODE_MIXED_REQUEST,
                        extras.join(", ")
                    ),
                );
            }
        }
        // Profile bodies omit `kind`; inject a placeholder so the shared
        // `DownloadRequest` deserializer still validates the wire shape.
        if let Some(object) = value.as_object_mut() {
            object
                .entry("kind")
                .or_insert_with(|| serde_json::Value::String("llm".to_owned()));
        }
    }
    let request: DownloadRequest = match serde_json::from_value(value) {
        Ok(request) => request,
        Err(err) => {
            return text_response(StatusCode::BAD_REQUEST, format!("invalid JSON body: {err}"));
        }
    };
    if let Some(profile) = request.profile.clone() {
        return post_bootstrap(&config, &profile, request.dry_run).await;
    }
    // Dry-run plans never touch disk and never create a download id: the
    // resolved plan rides a plain 200, not the 202 acceptance shape.
    if request.dry_run == Some(true) {
        return match config.downloads.dry_run(request).await {
            Ok(plan) => json_response(StatusCode::OK, plan),
            Err(err) => {
                let (status, message) = enqueue_rejection(&err);
                text_response(status, message)
            }
        };
    }
    match enqueue_download(&config, request).await {
        Ok(accepted) => json_response(StatusCode::ACCEPTED, accepted),
        Err(err) => {
            let (status, message) = enqueue_rejection(&err);
            text_response(status, message)
        }
    }
}

async fn post_bootstrap(config: &AppConfig, profile: &str, dry_run: Option<bool>) -> Response {
    if dry_run == Some(true) {
        return match crate::downloads::bootstrap::dry_run_profile(&config.downloads, profile).await
        {
            Ok(report) => json_response(StatusCode::OK, report.to_download_plan()),
            Err(err) => bootstrap_rejection(&err),
        };
    }
    match crate::downloads::bootstrap::submit_profile(&config.downloads, profile).await {
        Ok(submission) => json_response(StatusCode::ACCEPTED, submission.to_download_accepted()),
        Err(err) => {
            if let Some(response) = bootstrap_partial_enqueue_response(profile, &err) {
                return response;
            }
            bootstrap_rejection(&err)
        }
    }
}

async fn enqueue_download(
    config: &AppConfig,
    request: DownloadRequest,
) -> Result<DownloadAccepted, crate::downloads::EnqueueError> {
    config.downloads.enqueue(request).await
}

/// `GET /v1/downloads`: every known download with its progress (poll
/// contract; no SSE).
#[utoipa::path(
    get,
    path = "/v1/downloads",
    responses(
        (status = 200, description = "Known downloads", body = DownloadList),
    )
)]
pub(crate) async fn list_downloads(config: AppConfig) -> Response {
    json_response(
        StatusCode::OK,
        DownloadList {
            downloads: config.downloads.states(),
        },
    )
}

/// `GET /v1/downloads/{id}`: one download's progress; 404 for an unknown id.
#[utoipa::path(
    get,
    path = "/v1/downloads/{id}",
    params(("id" = String, Path, description = "Download id from the POST acceptance body")),
    responses(
        (status = 200, description = "Download state", body = DownloadState),
        (status = 404, description = "Unknown download id")
    )
)]
pub(crate) async fn get_download(config: AppConfig, id: String) -> Response {
    match config.downloads.state(&id) {
        Some(state) => json_response(StatusCode::OK, state),
        None => text_response(StatusCode::NOT_FOUND, format!("unknown download id {id:?}")),
    }
}

/// `DELETE /v1/downloads/{id}`: cancel a download (204). The task stops at
/// the next chunk boundary, deletes the `.part` + meta sidecar, and lands
/// in `cancelled`; a queued download never starts. 409 once terminal.
#[utoipa::path(
    delete,
    path = "/v1/downloads/{id}",
    params(("id" = String, Path, description = "Download id from the POST acceptance body")),
    responses(
        (status = 204, description = "Cancellation triggered"),
        (status = 404, description = "Unknown download id"),
        (status = 409, description = "Download already finished")
    )
)]
pub(crate) async fn delete_download(config: AppConfig, id: String) -> Response {
    match config.downloads.cancel(&id) {
        Ok(()) => {
            let mut response = Response::new();
            response.status_code(StatusCode::NO_CONTENT);
            response
        }
        Err(crate::downloads::CancelError::Unknown(_)) => {
            text_response(StatusCode::NOT_FOUND, format!("unknown download id {id:?}"))
        }
        Err(crate::downloads::CancelError::Terminal) => {
            text_response(StatusCode::CONFLICT, "download already finished".to_owned())
        }
    }
}

/// Per-provider download capability rows (FEAT-downloads-provider-
/// capability-surface): what the download routes actually do per provider —
/// implemented vs reserved, enforced integrity, resume support, and the
/// rate-limit policy honkbox itself applies. Reserved providers are listed
/// as NOT implemented so a client can distinguish "not yet" from "hidden";
/// the block rides `GET /v1/capabilities` and never sits under the
/// all-admin `/v1/downloads*` prefix.
#[must_use]
pub(crate) fn download_capability() -> DownloadCapability {
    let row = |provider: DownloadProvider,
               implemented: bool,
               integrity: DownloadIntegrity,
               resume: bool| {
        DownloadProviderCapability {
            provider,
            implemented,
            integrity,
            resume,
            rate_limit_policy: "none".to_owned(),
        }
    };
    DownloadCapability {
        providers: vec![
            // `hf`: the repo API's published LFS sha256 is enforced on
            // commit when present; interrupted pulls resume from the
            // sidecar + `If-Range`.
            row(DownloadProvider::Hf, true, DownloadIntegrity::Digest, true),
            // `direct`: no source-published checksum exists; the only
            // automatic validator is the response `ETag` (a caller-supplied
            // `expected_sha256` is enforced, but that is a caller claim).
            row(
                DownloadProvider::Direct,
                true,
                DownloadIntegrity::EtagOnly,
                true,
            ),
            row(
                DownloadProvider::ComfyuiNode,
                false,
                DownloadIntegrity::None,
                false,
            ),
            // `polyhaven`: listing publishes md5 only, below the sha256
            // verification vocabulary, so integrity is `none` unless the
            // caller supplies `expected_sha256`; the generic fetcher
            // still resumes via Range like `direct`.
            row(
                DownloadProvider::Polyhaven,
                true,
                DownloadIntegrity::None,
                true,
            ),
            // `github_release`: the asset `digest` sha256 (assets
            // uploaded since 2025-03-10) is enforced when published,
            // like `hf`; resume rides the same `.part` + `If-Range` path.
            row(
                DownloadProvider::GithubRelease,
                true,
                DownloadIntegrity::Digest,
                true,
            ),
            // `model_scope`: the listing's per-file `Sha256` is enforced
            // when published, like `hf`/`github_release`.
            row(
                DownloadProvider::ModelScope,
                true,
                DownloadIntegrity::Digest,
                true,
            ),
            // `zenodo`: record files publish md5 checksums only, below
            // the sha256 verification vocabulary, so integrity is
            // `none` unless the caller supplies `expected_sha256` (the
            // listing `size` is enforced either way); resume rides the
            // same `.part` + `If-Range` path as `polyhaven`.
            row(
                DownloadProvider::Zenodo,
                true,
                DownloadIntegrity::None,
                true,
            ),
            // `ambient_cg`: the API publishes no digest, so integrity
            // is `none` unless the caller supplies `expected_sha256`
            // (over the ZIP bytes, enforced before extraction); the
            // listing size is enforced either way. Resume rides the
            // staged `.part` path like `polyhaven`.
            row(
                DownloadProvider::AmbientCg,
                true,
                DownloadIntegrity::None,
                true,
            ),
            row(
                DownloadProvider::LlamaServer,
                false,
                DownloadIntegrity::None,
                false,
            ),
        ],
    }
}

/// `POST /v1/downloads/verify`: re-hash one managed file and record the
/// verdict (FEAT-downloads-verify-verb). The bytes are streamed fresh in
/// 1 MiB chunks — a sidecar whose fingerprint no longer describes the
/// file is re-hashed, never trusted — a mismatch lands in `failed` with
/// the file and its sidecar untouched, and any tracked download entry
/// for the same target gets the same verdict. No registry row is mutated
/// on a rejected request.
#[utoipa::path(
    post,
    path = "/v1/downloads/verify",
    request_body = DownloadVerifyRequest,
    responses(
        (status = 200, description = "Re-hash verdict (verified or failed)", body = DownloadVerifyResult),
        (status = 400, description = "Unusable path (not confined) or invalid JSON body"),
        (status = 404, description = "No managed file at the named path"),
        (status = 500, description = "No managed models root or re-hash IO failure")
    )
)]
pub(crate) async fn post_download_verify(config: AppConfig, body: Vec<u8>) -> Response {
    let request: DownloadVerifyRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(err) => {
            return text_response(StatusCode::BAD_REQUEST, format!("invalid JSON body: {err}"));
        }
    };
    let target = match config.downloads.managed_file(request.kind, &request.path) {
        Ok(target) => target,
        Err(err) => {
            let (status, message) = enqueue_rejection(&err);
            return text_response(status, message);
        }
    };
    let hash_target = target.clone();
    let verdict =
        tokio::task::spawn_blocking(move || crate::downloads::verify_managed_file(&hash_target))
            .await
            .unwrap_or_else(|err| Err(crate::downloads::VerifyError::Io(err.to_string())));
    match verdict {
        Err(crate::downloads::VerifyError::Missing) => {
            text_response(StatusCode::NOT_FOUND, "managed file not found".to_owned())
        }
        Err(crate::downloads::VerifyError::Io(msg)) => {
            tracing::warn!(%msg, "download verify re-hash failed");
            text_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "verify re-hash failed".to_owned(),
            )
        }
        Ok(verdict) => {
            config
                .downloads
                .set_verification_state(&target, verdict.state);
            json_response(
                StatusCode::OK,
                &DownloadVerifyResult {
                    kind: request.kind,
                    path: request.path,
                    state: verdict.state,
                    sha256: verdict.sha256,
                    expected_sha256: verdict.expected_sha256,
                    bytes: verdict.bytes,
                },
            )
        }
    }
}
