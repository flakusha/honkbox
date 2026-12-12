//! Managed-download routes, extracted from `routes.rs`.
//!
//! Only the handlers and their private helpers live here: production routes
//! are mounted in `salvo_routes/*.rs`, and the `OpenAPI` coverage gate reads
//! those `Router::with_path(...)` builders.

use salvo::http::StatusCode;
use salvo::prelude::{Response, Text};

use super::openai_constraints::json_response;
use honkbox_api_types::{DownloadAccepted, DownloadList, DownloadRequest, DownloadState};

use super::AppConfig;

/// Map an enqueue error onto the HTTP contract: caller payload problems are
/// 400, server-side root/IO problems are 500 (same split as
/// `swap_rejection`'s unknown-vs-failed).
fn enqueue_rejection(err: &crate::downloads::EnqueueError) -> (StatusCode, String) {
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

/// Plain-text error body with the legacy status/message shape.
fn text_response(status: StatusCode, message: String) -> Response {
    let mut response = Response::new();
    response.status_code(status);
    response.render(Text::Plain(message));
    response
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
    let request: DownloadRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(err) => {
            return text_response(StatusCode::BAD_REQUEST, format!("invalid JSON body: {err}"));
        }
    };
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
    match config.downloads.enqueue(request).await {
        Ok(accepted) => json_response(StatusCode::ACCEPTED, accepted),
        Err(err) => {
            let (status, message) = enqueue_rejection(&err);
            text_response(status, message)
        }
    }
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
