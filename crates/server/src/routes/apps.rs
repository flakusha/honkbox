//! Admin routes for declared CLI apps plus the authenticated `ComfyUI`
//! surface (`/comfyui/*`: typed reads and the managed-start alias).
//!
//! No raw `ComfyUI` wire proxy exists here: `POST /prompt`, node-graph bodies,
//! `/ws`, `/interrupt` and `/queue` writes are deliberately absent. The typed
//! routes below sit behind the router's bearer hoops, and their
//! upstream is validated loopback-only. A ComfyUI-shaped compatibility subset
//! cannot satisfy honkbox's auth and validation rules (see the serve-compat
//! spike), so the wire surface is not exposed.
// size-allow: 540

use std::sync::OnceLock;

use salvo::http::{HeaderMap, HeaderValue, ResBody, header};
use salvo::prelude::{Depot, Request, Response, Text};

use super::openai_constraints::json_response;
use honkbox_api_types::{
    ComfyUiArtifact, ComfyUiHistory, ComfyUiProgress, ComfyUiQueue, ComfyUiStatus, ManagedApp,
    ManagedAppList,
};
use serde::Deserialize;

include!("../apps.rs");

#[path = "apps/history.rs"]
mod history;
#[path = "apps/state.rs"]
mod state;
#[path = "apps/support.rs"]
mod support;
#[path = "apps/workflow_map_set.rs"]
mod workflow_map_set;
#[path = "apps/workflow_run.rs"]
mod workflow_run;
#[path = "apps/workflow_templates.rs"]
mod workflow_templates;
#[path = "apps/workflow_video.rs"]
mod workflow_video;
#[path = "apps/workflow_weights.rs"]
mod workflow_weights;

pub(crate) use self::history::*;
pub(crate) use self::state::*;
pub(crate) use self::support::*;
pub(crate) use self::workflow_run::*;
pub(crate) use self::workflow_templates::*;
#[allow(unused_imports)] // re-exported for the server test harness only
pub(crate) use self::workflow_video::{container_ok as output_container_ok, mp4_audio_streams};

/// List declared apps and their live state.
#[utoipa::path(
    get,
    path = "/v1/apps",
    responses((status = 200, description = "Declared managed apps", body = ManagedAppList))
)]
pub(crate) async fn get_apps() -> Response {
    let apps = manager().map_or_else(Vec::new, |manager| manager.list());
    json_response(
        StatusCode::OK,
        ManagedAppList {
            apps: apps.into_iter().map(app_dto).collect(),
        },
    )
}

/// One declared app's live state.
#[utoipa::path(
    get,
    path = "/v1/apps/{id}",
    params(("id" = String, Path, description = "Stable app id")),
    responses(
        (status = 200, description = "One managed app", body = ManagedApp),
        (status = 404, description = "Unknown app id")
    )
)]
pub(crate) async fn get_app(id: String) -> Response {
    let Some(status) = manager().and_then(|manager| manager.status(&id)) else {
        return text_response(StatusCode::NOT_FOUND, format!("unknown app {id}"));
    };
    json_response(StatusCode::OK, app_dto(status))
}

/// Explicitly start one declared app (never automatic).
#[utoipa::path(
    post,
    path = "/v1/apps/{id}/start",
    params(("id" = String, Path, description = "Stable app id")),
    responses(
        (status = 200, description = "Start accepted", body = ManagedApp),
        (status = 404, description = "Unknown app id"),
        (status = 409, description = "App already running"),
        (status = 501, description = "App not enabled or unsupported platform")
    )
)]
pub(crate) async fn post_app_start(headers: HeaderMap, id: String) -> Response {
    start_managed_app(&headers, &id, "managed apps").await
}

/// Calling `/comfyui` starts `ComfyUI`, llama-swap style: convenience alias for
/// `POST /v1/apps/comfyui/start`. Same branches, same DTO, `/comfyui` voice.
#[utoipa::path(
    post,
    path = "/comfyui/start",
    responses(
        (status = 200, description = "Start accepted", body = ManagedApp),
        (status = 409, description = "App already running"),
        (status = 501, description = "App not enabled or unsupported platform")
    )
)]
pub(crate) async fn post_comfyui_start(headers: HeaderMap) -> Response {
    start_managed_app(&headers, "comfyui", "comfyui").await
}

/// Shared start core: admin scope, then manager start, then status DTO.
/// `what` names the surface in the honest-501 voice (`managed apps` on the
/// admin route, `comfyui` on the alias).
async fn start_managed_app(headers: &HeaderMap, id: &str, what: &str) -> Response {
    if let Some(forbidden) = require_admin(headers) {
        return forbidden;
    }
    let Some(manager) = manager() else {
        return named_501(what, "no manager installed");
    };
    if let Err(error) = manager.start(id).await {
        return app_error(error);
    }
    manager.status(id).map_or_else(
        || named_501(what, "status lost after start"),
        |status| json_response(StatusCode::OK, app_dto(status)),
    )
}

/// Explicitly stop one app; kills the whole process group.
#[utoipa::path(
    post,
    path = "/v1/apps/{id}/stop",
    params(("id" = String, Path, description = "Stable app id")),
    responses(
        (status = 200, description = "Stop accepted", body = ManagedApp),
        (status = 404, description = "Unknown app id"),
        (status = 500, description = "Teardown timed out")
    )
)]
pub(crate) async fn post_app_stop(headers: HeaderMap, id: String) -> Response {
    if let Some(forbidden) = require_admin(&headers) {
        return forbidden;
    }
    let Some(manager) = manager() else {
        return named_501("managed apps", "no manager installed");
    };
    if let Err(error) = manager.stop(&id).await {
        return app_error(error);
    }
    manager.status(&id).map_or_else(
        || text_response(StatusCode::NOT_FOUND, format!("unknown app {id}")),
        |status| json_response(StatusCode::OK, app_dto(status)),
    )
}
/// Honest `ComfyUI` readiness, derived from the probe that proved it.
#[utoipa::path(
    get,
    path = "/comfyui/status",
    responses((status = 200, description = "ComfyUI readiness", body = ComfyUiStatus))
)]
pub(crate) async fn get_comfyui_status() -> Response {
    let Some((source, state, capabilities, version, available)) = comfy_probe() else {
        return comfy_unavailable();
    };
    json_response(
        StatusCode::OK,
        ComfyUiStatus {
            available,
            state,
            source,
            version,
            capabilities,
            loopback_only: true,
        },
    )
}

/// Bounded read of the `ComfyUI` queue: counts only, no node graph.
#[utoipa::path(
    get,
    path = "/comfyui/queue",
    responses(
        (status = 200, description = "Queue counts", body = ComfyUiQueue),
        (status = 501, description = "No probed ready ComfyUI")
    )
)]
pub(crate) async fn get_comfyui_queue() -> Response {
    let Some(manager) = comfy_ready_upstream() else {
        return comfy_unavailable();
    };
    match read_json(&manager, "/queue").await {
        Ok(value) => json_response(
            StatusCode::OK,
            ComfyUiQueue {
                running: value
                    .get("queue_running")
                    .and_then(|v| v.as_array())
                    .map_or(0, Vec::len),
                pending: value
                    .get("queue_pending")
                    .and_then(|v| v.as_array())
                    .map_or(0, Vec::len),
            },
        ),
        Err(response) => response,
    }
}

/// Bounded read of one typed history summary (no raw workflow JSON).
#[utoipa::path(
    get,
    path = "/comfyui/history/{id}",
    params(("id" = String, Path, description = "Validated prompt id")),
    responses(
        (status = 200, description = "Typed history summary", body = ComfyUiHistory),
        (status = 400, description = "Invalid prompt id"),
        (status = 501, description = "No probed ready ComfyUI")
    )
)]
pub(crate) async fn get_comfyui_history(id: String) -> Response {
    if !safe_component(&id) {
        return text_response(StatusCode::BAD_REQUEST, "invalid prompt id".to_owned());
    }
    let Some(manager) = comfy_ready_upstream() else {
        return comfy_unavailable();
    };
    let path = format!("/history/{id}");
    let value = match read_json(&manager, &path).await {
        Ok(value) => value,
        Err(response) => return response,
    };
    let Some(entry) = value.get(&id) else {
        return text_response(StatusCode::NOT_FOUND, format!("unknown prompt {id}"));
    };
    json_response(
        StatusCode::OK,
        ComfyUiHistory {
            prompt_id: id,
            status: history_status(entry),
            outputs: history_artifacts(entry),
            progress: history_progress(entry),
        },
    )
}
#[derive(Debug, Deserialize)]
pub(crate) struct ViewQuery {
    filename: String,
    #[serde(default)]
    subfolder: Option<String>,
    #[serde(default)]
    kind: Option<String>,
}

/// Validated output/input/temp byte view. Path separators and traversal are
/// rejected here; the upstream URL is built with query encoding, never string
/// interpolation of an arbitrary path.
#[utoipa::path(
    get,
    path = "/comfyui/view",
    params(
        ("filename" = String, Query, description = "Single safe filename"),
        ("subfolder" = Option<String>, Query, description = "Safe subfolder component"),
        ("kind" = Option<String>, Query, description = "output, input or temp")
    ),
    responses(
        (status = 200, description = "Output bytes"),
        (status = 400, description = "Invalid filename or kind"),
        (status = 501, description = "No probed ready ComfyUI")
    )
)]
pub(crate) async fn get_comfyui_view(query: ViewQuery) -> Response {
    let subfolder = query.subfolder.as_deref().unwrap_or_default();
    if !safe_component(&query.filename)
        || (!subfolder.is_empty() && !safe_component(subfolder))
        || query
            .kind
            .as_deref()
            .is_some_and(|kind| !matches!(kind, "output" | "input" | "temp"))
    {
        return text_response(
            StatusCode::BAD_REQUEST,
            "invalid view parameters".to_owned(),
        );
    }
    let Some(manager) = comfy_ready_upstream() else {
        return comfy_unavailable();
    };
    let Ok(mut url) = reqwest::Url::parse(&format!("{}/view", manager.comfyui_url())) else {
        return comfy_unavailable();
    };
    {
        let mut pairs = url.query_pairs_mut();
        pairs.append_pair("filename", &query.filename);
        if !subfolder.is_empty() {
            pairs.append_pair("subfolder", subfolder);
        }
        if let Some(kind) = &query.kind {
            pairs.append_pair("type", kind);
        }
    }
    let Ok(response) = manager.client().get(url).send().await else {
        return upstream_unreachable();
    };
    match response.status() {
        reqwest::StatusCode::OK => {}
        reqwest::StatusCode::NOT_FOUND => {
            return text_response(StatusCode::NOT_FOUND, "comfyui output not found".to_owned());
        }
        reqwest::StatusCode::SERVICE_UNAVAILABLE => return upstream_reloading(),
        _ => return upstream_error(),
    }
    let Ok(bytes) = response.bytes().await else {
        return upstream_unreachable();
    };
    if bytes.len() > 16 * 1024 * 1024 {
        return text_response(
            StatusCode::BAD_GATEWAY,
            "comfyui output too large".to_owned(),
        );
    }
    let mut response = Response::new();
    response.status_code(StatusCode::OK);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/octet-stream"),
    );
    response.body = ResBody::Once(bytes);
    response
}
/// Salvo adapter for `POST /v1/jobs/comfyui`. Router mounting lives with
/// the other specialized job routes; this handler owns the wire mapping.
#[utoipa::path(
    post,
    path = "/v1/jobs/comfyui",
    request_body = serde_json::Value,
    responses(
        (
            status = 202,
            description = "Accepted ComfyUI workflow job",
            body = honkbox_api_types::BlenderJobAccepted
        ),
        (
            status = 400,
            description = "Invalid workflow request",
            body = honkbox_api_types::OpenAiError
        ),
        (
            status = 501,
            description = "ComfyUI unavailable",
            body = honkbox_api_types::OpenAiError
        )
    )
)]
#[allow(dead_code)]
#[salvo::handler]
pub(crate) async fn post_comfyui_job(req: &mut Request, depot: &mut Depot, res: &mut Response) {
    let config = crate::salvo_support::config(depot);
    let Ok(payload) = req.payload_with_max_size(COMFY_REQUEST_MAX_BYTES + 1).await else {
        *res = text_response(
            StatusCode::PAYLOAD_TOO_LARGE,
            "comfyui request too large".to_owned(),
        );
        return;
    };
    let bytes = payload.to_vec();
    let Some(upstream) = comfy_job_upstream() else {
        *res = comfy_unavailable();
        return;
    };
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    let deps = ComfyWorkflowDeps {
        config: &config,
        registry: crate::jobs_registry::global(),
        artifacts: &config.artifacts,
        client: &client,
        upstream,
    };
    *res = run_comfy_workflow(&deps, &bytes).await;
}
#[cfg(test)]
#[path = "apps/tests.rs"]
mod tests;
