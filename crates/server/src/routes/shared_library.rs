//! Admin-authorized shared-library exporter (`FEAT-shared-asset-export`).
//!
//! `POST /v1/shared-library/export` turns the registry's read-only export
//! planner into a mandatory-dry-run surface over symlink, hardlink, verified
//! copy and config-pointer methods. The source file is only read; every write
//! lands under `<data_dir>/Models/<category>/` and never in a Hugging Face
//! cache layout. Failures keep the registry's named error codes.

use std::path::PathBuf;

use honkbox_api_types::{
    SharedLibraryConflictAction, SharedLibraryExportMethod, SharedLibraryExportRequest,
    SharedLibraryExportResult, SharedLibraryRoot,
};
use honkbox_registry::{LibraryError, LibraryMethod, LibraryPlan, RootKind};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::AppConfig;
use super::openai_constraints::{json_response, openai_error_response};

/// Request bodies are tiny (a few hundred bytes); 1 MiB bounds a hostile one.
pub(crate) const EXPORT_BODY_CAP: usize = 1024 * 1024;

fn root_kind(root: SharedLibraryRoot) -> RootKind {
    match root {
        SharedLibraryRoot::Llm => RootKind::Llm,
        SharedLibraryRoot::Comfy => RootKind::Comfy,
        SharedLibraryRoot::Stt => RootKind::Stt,
        SharedLibraryRoot::Tts => RootKind::Tts,
        SharedLibraryRoot::Ocr => RootKind::Ocr,
    }
}

fn library_method(method: SharedLibraryExportMethod) -> LibraryMethod {
    match method {
        SharedLibraryExportMethod::Symlink => LibraryMethod::Symlink,
        SharedLibraryExportMethod::Hardlink => LibraryMethod::Hardlink,
        SharedLibraryExportMethod::VerifiedCopy => LibraryMethod::VerifiedCopy,
        SharedLibraryExportMethod::ConfigPointer => LibraryMethod::ConfigPointer,
    }
}

fn conflict_action(action: &str) -> SharedLibraryConflictAction {
    match action {
        "skip" => SharedLibraryConflictAction::Skip,
        "refuse" => SharedLibraryConflictAction::Refuse,
        _ => SharedLibraryConflictAction::Create,
    }
}

fn library_error_response(err: &LibraryError) -> Response {
    let status = StatusCode::from_u16(err.status()).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    openai_error_response(status, err.to_string(), Some(err.code()))
}

fn result_dto(
    request: &SharedLibraryExportRequest,
    plan: LibraryPlan,
    dry_run: bool,
) -> SharedLibraryExportResult {
    SharedLibraryExportResult {
        slug: plan.slug,
        dry_run,
        method: request.method,
        source_path: plan.source.map_or_else(
            || request.source_path.clone(),
            |path| path.display().to_string(),
        ),
        source_digest: plan.source_digest.unwrap_or_default(),
        source_bytes: plan.source_bytes.unwrap_or_default(),
        destination: plan.path.display().to_string(),
        conflict_action: conflict_action(plan.conflict_action),
        dangling: plan.dangling,
        wrote: plan.wrote,
        sidecar_path: plan
            .sidecar_path
            .map_or_else(String::new, |path| path.display().to_string()),
    }
}

/// `POST /v1/shared-library/export`: admin-gated shared-library export.
#[utoipa::path(
    post,
    path = "/v1/shared-library/export",
    request_body = SharedLibraryExportRequest,
    responses(
        (status = 200, description = "Export plan (dry-run) or executed export", body = SharedLibraryExportResult),
        (status = 400, description = "Malformed body, traversal, symlink escape or invalid source"),
        (status = 403, description = "Admin scope required"),
        (status = 404, description = "Source file missing"),
        (status = 409, description = "Digest conflict, cross-device hardlink or no-replace race"),
        (status = 410, description = "Dangling export reported")
    )
)]
pub(crate) async fn post_shared_library_export(config: AppConfig, body: Vec<u8>) -> Response {
    let request: SharedLibraryExportRequest = match serde_json::from_slice(&body) {
        Ok(request) => request,
        Err(err) => {
            return openai_error_response(
                StatusCode::BAD_REQUEST,
                format!("invalid JSON body: {err}"),
                Some("invalid_request"),
            );
        }
    };
    let Some(data_dir) = config.data_dir.clone() else {
        return openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "shared-library export requires a data dir".to_owned(),
            Some("no_data_dir"),
        );
    };
    let source_path = PathBuf::from(&request.source_path);
    if !source_path.is_absolute() {
        return openai_error_response(
            StatusCode::BAD_REQUEST,
            "source_path: absolute host path required".to_owned(),
            Some("invalid_request"),
        );
    }
    let slug = request.slug.clone();
    let dry_run = request.dry_run;
    let root = root_kind(request.root);
    let method = library_method(request.method);
    let outcome = tokio::task::spawn_blocking(move || {
        let plan = LibraryPlan::plan_export(&data_dir, root, &slug, &source_path, method)?;
        if dry_run { Ok(plan) } else { plan.execute() }
    })
    .await;
    match outcome {
        Ok(Ok(plan)) => json_response(StatusCode::OK, result_dto(&request, plan, dry_run)),
        Ok(Err(err)) => library_error_response(&err),
        Err(err) => openai_error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("export task failed: {err}"),
            Some("internal_error"),
        ),
    }
}
