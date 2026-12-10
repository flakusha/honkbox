//! Shared response, auth and validation helpers for the apps surface.
#[allow(clippy::wildcard_imports)] // split facade shares the parent route imports
use super::*;
use honkbox_api_types::{LlamaCacheStatus, ManagedApp};

/// Label-only DTO of one launch's prompt-cache outcome (shared by the app
/// status and the capabilities document).
pub(crate) fn cache_status_dto(
    report: Option<llama_cache::CacheReport>,
) -> Option<LlamaCacheStatus> {
    report.map(|report| LlamaCacheStatus {
        state: report.state.to_owned(),
        flag: report.flag.map(str::to_owned),
        reason: report.reason.map(str::to_owned),
    })
}

pub(crate) fn app_dto(status: AppStatus) -> ManagedApp {
    ManagedApp {
        id: status.id,
        state: status.state.as_str().to_owned(),
        launch: status.launch.as_str().to_owned(),
        resource_kind: status.resource_kind.as_str().to_owned(),
        endpoint: status.endpoint,
        version: status.version,
        error: status.error,
        prompt_cache: cache_status_dto(status.prompt_cache),
    }
}

/// Plain-text response, matching the `(StatusCode, String)` wire shape.
pub(crate) fn text_response(status: StatusCode, message: String) -> Response {
    let mut response = Response::new();
    response.status_code(status);
    response.render(Text::Plain(message));
    response
}

pub(crate) fn named_501(what: &str, reason: &str) -> Response {
    text_response(
        StatusCode::NOT_IMPLEMENTED,
        format!("{what} unavailable: {reason}"),
    )
}

/// Admin scope check, layered on top of the router's bearer gate. Scoped keys
/// need `admin` for every app verb; the legacy single-key mode is unchanged.
pub(crate) fn app_error(error: AppError) -> Response {
    text_response(error.status, error.message)
}

pub(crate) fn require_admin(headers: &HeaderMap) -> Option<Response> {
    let (enabled, scopes) = super::super::runtime_config::scope_facts();
    require_admin_with_scopes(headers, enabled, &scopes)
}

/// Pure scope check behind `require_admin`: the legacy single-key mode
/// (disabled or empty scopes) skips the admin requirement. Takes facts as
/// args so tests never read the process-global snapshot.
pub(crate) fn require_admin_with_scopes(
    headers: &HeaderMap,
    enabled: bool,
    scopes: &[(String, Vec<String>)],
) -> Option<Response> {
    if !enabled || scopes.is_empty() {
        return None;
    }
    let presented = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| {
            value
                .strip_prefix("Bearer ")
                .or_else(|| value.strip_prefix("bearer "))
        })
        .map(str::trim);
    let allowed = scopes.iter().any(|(name, granted)| {
        granted.iter().any(|scope| scope == "admin")
            && std::env::var(name)
                .ok()
                .filter(|key| !key.is_empty())
                .is_some_and(|key| {
                    presented.is_some_and(|value| {
                        super::super::middleware::constant_time_eq(value.as_bytes(), key.as_bytes())
                    })
                })
    });
    (!allowed).then(|| {
        text_response(
            StatusCode::FORBIDDEN,
            "Missing required scope: admin".to_owned(),
        )
    })
}
pub(crate) fn comfy_unavailable() -> Response {
    named_501("comfyui", "no probed ready app")
}

/// A live upstream failed: distinguish dead/reloading from a bad reply without
/// forwarding paths or error chains.
pub(crate) fn upstream_unreachable() -> Response {
    text_response(
        StatusCode::BAD_GATEWAY,
        "comfyui upstream unreachable".to_owned(),
    )
}

pub(crate) fn upstream_reloading() -> Response {
    text_response(
        StatusCode::SERVICE_UNAVAILABLE,
        "comfyui upstream reloading".to_owned(),
    )
}

pub(crate) fn upstream_error() -> Response {
    text_response(StatusCode::BAD_GATEWAY, "comfyui upstream error".to_owned())
}
/// Single path component, no traversal, bounded length (never a raw path).
pub(crate) fn safe_component(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 255
        && !value.starts_with('.')
        && !value.chars().any(|ch| matches!(ch, '/' | '\\' | '\0'))
        && value
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | '.'))
}
/// Read a bounded JSON body from the validated loopback upstream.
#[allow(clippy::result_large_err)] // a Salvo response is forwarded verbatim
pub(crate) async fn read_json(
    manager: &Arc<Manager>,
    path: &str,
) -> Result<serde_json::Value, Response> {
    let url = format!("{}{path}", manager.comfyui_url());
    let response = manager
        .client()
        .get(url)
        .send()
        .await
        .map_err(|_| upstream_unreachable())?;
    match response.status() {
        reqwest::StatusCode::OK => {}
        reqwest::StatusCode::SERVICE_UNAVAILABLE => return Err(upstream_reloading()),
        _ => return Err(upstream_error()),
    }
    let bytes = response.bytes().await.map_err(|_| upstream_unreachable())?;
    if bytes.len() > 1024 * 1024 {
        return Err(text_response(
            StatusCode::BAD_GATEWAY,
            "comfyui reply too large".to_owned(),
        ));
    }
    serde_json::from_slice(&bytes)
        .map_err(|_| text_response(StatusCode::BAD_GATEWAY, "invalid comfyui reply".to_owned()))
}
