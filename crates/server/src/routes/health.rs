//! Health, version and observability routes, extracted from `routes.rs`.
//!
//! The router registrations stay in `routes.rs`: the `OpenAPI` coverage gate
//! scans that file for `.route()` calls. Only the handlers and their private
//! helpers live here.

use salvo::http::{HeaderMap, HeaderValue, StatusCode, header};
use salvo::prelude::{Response, Text};

use super::openai_constraints::json_response;
use honkbox_api_types::{Health, Version};
use utoipa::OpenApi;

/// Liveness probe. Content-negotiated: the JSON `Health` body by default
/// (and for `Accept: application/json`), a literal `OK` text/plain body for
/// probes that prefer `text/plain` (uptime monitors, `docker --health-cmd`
/// equivalents).
#[utoipa::path(get, path = "/health", responses((status = 200, description = "Server is alive", body = Health)))]
pub(crate) async fn health(headers: HeaderMap) -> Response {
    if prefers_text_plain(&headers) {
        let mut response = Response::new();
        response.status_code(StatusCode::OK);
        response.render(Text::Plain("OK"));
        return response;
    }
    json_response(
        StatusCode::OK,
        Health {
            status: "ok".to_owned(),
        },
    )
}

/// True when the request's `Accept` header ranks `text/plain` strictly above
/// `application/json` (per-entry q-values, highest wins). No header,
/// wildcards (`*/*`, `text/*`), other media types, or a tie all keep the
/// JSON default — only an explicit text/plain preference flips the body.
fn prefers_text_plain(headers: &HeaderMap) -> bool {
    let Some(value) = headers.get(header::ACCEPT).and_then(|v| v.to_str().ok()) else {
        return false;
    };
    let mut plain_q = None::<f32>;
    let mut json_q = None::<f32>;
    for media in value.split(',') {
        let Some((media_type, params)) = media.split_once(';') else {
            note_media_type(media.trim(), &mut plain_q, &mut json_q, 1.0);
            continue;
        };
        let q = params
            .split(';')
            .find_map(|param| param.trim().strip_prefix("q="))
            .and_then(|q| q.trim().parse::<f32>().ok())
            .unwrap_or(1.0);
        note_media_type(media_type.trim(), &mut plain_q, &mut json_q, q);
    }
    plain_q.is_some() && plain_q > json_q
}

/// Track the best q-value seen for the two media types `/health` picks
/// between; everything else is ignored (wildcards keep the JSON default).
fn note_media_type(media_type: &str, plain_q: &mut Option<f32>, json_q: &mut Option<f32>, q: f32) {
    match media_type.to_ascii_lowercase().as_str() {
        "text/plain" => *plain_q = Some(plain_q.map_or(q, |best| best.max(q))),
        "application/json" => *json_q = Some(json_q.map_or(q, |best| best.max(q))),
        _ => {}
    }
}

/// Discovery links from the legacy version probe to the canonical contract.
/// The body stays byte-compatible; clients get one place to follow for the
/// machine-readable capabilities document, the `OpenAPI` schema, and the
/// generated HTML API reference.
#[allow(dead_code)] // legacy helper; salvo serves its own version route
const DISCOVERY_LINKS: &str = concat!(
    "</v1/openapi.json>; rel=\"service-desc\"; type=\"application/json\", ",
    "</v1/capabilities>; rel=\"service-meta\"; type=\"application/json\", ",
    "</api-docs/index.html>; rel=\"help\"; type=\"text/html\"",
);

/// Binary name + version.
#[utoipa::path(get, path = "/api/version", responses((status = 200, description = "Binary name and version", body = Version)))]
#[allow(dead_code)] // legacy fixture; salvo serves /api/version from salvo_version.rs
pub(crate) async fn get_version() -> Response {
    let mut response = json_response(
        StatusCode::OK,
        Version {
            name: "honkbox".to_owned(),
            version: env!("CARGO_PKG_VERSION").to_owned(),
        },
    );
    response
        .headers_mut()
        .insert(header::LINK, HeaderValue::from_static(DISCOVERY_LINKS));
    response
}

/// `OpenAPI` 3.1 document as JSON.
#[utoipa::path(get, path = "/v1/openapi.json", responses((status = 200, description = "OpenAPI document")))]
pub(crate) async fn openapi_json() -> Response {
    json_response(StatusCode::OK, super::ApiDoc::openapi())
}

/// Permanent redirect for the advertised `/api-docs/index.html` discovery
/// link (Link headers, UI shell, docs guide) while the typedoc HTML build
/// (`bun run docs:api`) is absent — the mount in `salvo_routes/` serves
/// the artifact itself when it exists, so this only fires for the missing-
/// build case, resolving the advertised URL to the machine-readable
/// contract instead of the SPA fallback page.
#[utoipa::path(get, path = "/api-docs/index.html", responses((status = 301, description = "Redirect to the OpenAPI document")))]
pub(crate) fn api_docs_redirect() -> Response {
    let mut response = Response::new();
    response.status_code(StatusCode::MOVED_PERMANENTLY);
    response.headers_mut().insert(
        header::LOCATION,
        HeaderValue::from_static("/v1/openapi.json"),
    );
    response
}

/// Bare `/api-docs` spelling of [`api_docs_redirect`]: same permanent
/// redirect, documented under its own mounted path.
#[utoipa::path(get, path = "/api-docs", responses((status = 301, description = "Redirect to the OpenAPI document")))]
pub(crate) fn api_docs_bare_redirect() -> Response {
    api_docs_redirect()
}

/// `GET /metrics`: minimal Prometheus text exposition (vLLM-vocabulary
/// subset; see `metrics`).
#[utoipa::path(
    get,
    path = "/metrics",
    responses((status = 200, description = "Prometheus text exposition", content_type = "text/plain"))
)]
pub(crate) async fn metrics_endpoint() -> Response {
    // The download metric families live in `downloads.rs` (its own
    // AtomicU64 grids); their exposition fragment is appended here, and the
    // residency ledger's fixed-kind admission grids append after those.
    let mut response = Response::new();
    response.status_code(StatusCode::OK);
    response.render(Text::Plain(
        crate::metrics::exposition()
            + &crate::downloads::exposition()
            + &honkbox_residency::global().exposition(),
    ));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    response
}
