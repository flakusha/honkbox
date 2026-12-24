//! Salvo API middleware stack.
//!
//! `api_hoops` returns the hoops in outside-in order: metrics outermost,
//! compression inside it, bearer auth innermost. Attach them to API routers
//! only; the UI/static fallback must stay outside the hooped router.
//!
//! All decision logic (probe/signed exemptions, scopes, key comparison, env
//! reads, error envelopes, compression constants) is reused from
//! `routes::middleware` / the `routes` re-exports — this module only adapts
//! it to the Salvo handler signature.

use std::sync::Arc;
use std::time::Instant;

use salvo::compression::{Compression, CompressionLevel};
use salvo::http::{Mime, StatusCode, header};
use salvo::prelude::*;

use crate::routes::AppConfig;
use crate::routes::COMPRESSION_MIN_BYTES;
use crate::routes::middleware::{
    BearerVerdict, bearer_verdict, insufficient_scope_response, is_probe_exempt,
    is_signed_content_request, presented_key, unauthorized_response,
};

/// Default slow-request threshold in milliseconds, used when
/// `HONKBOX_SLOW_REQUEST_MS` is unset or unparseable.
const DEFAULT_SLOW_REQUEST_MS: u64 = 30_000;

/// Hoops wrapping API routes, outermost first.
///
/// The caller attaches these to the API router rather than the root router so
/// the UI/static fallback (and its assets) stays bearer-free.
#[must_use]
pub fn api_hoops(config: Arc<AppConfig>) -> Vec<handler::ArcHandler> {
    vec![
        TrackMetrics.arc(),
        compression().arc(),
        RequireBearer { config }.arc(),
    ]
}

/// Bearer auth hoop. Rejections set the OpenAI-shaped response and stop the
/// rest of the chain; allows simply return so the flow proceeds.
struct RequireBearer {
    config: Arc<AppConfig>,
}

#[async_trait]
impl Handler for RequireBearer {
    async fn handle(
        &self,
        req: &mut Request,
        _depot: &mut Depot,
        res: &mut Response,
        ctrl: &mut FlowCtrl,
    ) {
        let method = req.method();
        let path = req.uri().path();
        if self.config.auth.mode != crate::config::AuthMode::Bearer
            || is_probe_exempt(method, path)
            || is_signed_content_request(req)
        {
            return;
        }

        // One decision function for the whole bearer layer: the image-ops
        // idempotency identity resolves through the same one.
        let refusal =
            match bearer_verdict(&self.config, method, path, presented_key(req.headers())).await {
                BearerVerdict::Open | BearerVerdict::Trusted => return,
                BearerVerdict::Forbidden(required) => insufficient_scope_response(required),
                BearerVerdict::Unknown => unauthorized_response(),
            };
        let status = refusal
            .status_code
            .unwrap_or(StatusCode::UNAUTHORIZED)
            .as_u16();
        let route = crate::metrics::route_label(path);
        crate::salvo_support::respond(res, refusal);
        ctrl.skip_rest();
        tracing::warn!(
            event = "auth_rejected",
            route,
            status,
            "bearer auth rejected the request"
        );
    }
}

// Error envelopes are rendered by `crate::salvo_support::respond`.
/// Metrics hoop: one route/code counter and one duration observation, plus
/// the 429 `Retry-After` default. Runs outermost so the recorded response is
/// the final (compressed) one.
struct TrackMetrics;

#[async_trait]
impl Handler for TrackMetrics {
    async fn handle(
        &self,
        req: &mut Request,
        depot: &mut Depot,
        res: &mut Response,
        ctrl: &mut FlowCtrl,
    ) {
        let route = crate::metrics::route_label(req.uri().path());
        let method = req.method().as_str().to_owned();
        let request_id = request_id_for(req);
        let started = Instant::now();
        ctrl.call_next(req, depot, res).await;
        if res.status_code == Some(StatusCode::TOO_MANY_REQUESTS)
            && !res.headers().contains_key(header::RETRY_AFTER)
        {
            res.headers_mut().insert(
                header::RETRY_AFTER,
                crate::admission::retry_after_header_value(),
            );
        }
        let code = res.status_code.unwrap_or(StatusCode::OK).as_u16();
        let streaming = crate::metrics::STREAM_ROUTE_LABELS.contains(&route);
        let elapsed = started.elapsed();
        let dur_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
        {
            // Test builds serialize this grid write with the metrics-grid
            // unit tests before/after windows; release builds stay lock-free.
            #[cfg(test)]
            let _metrics_guard = crate::metrics::METRICS_GRID_LOCK.lock().await;
            if streaming {
                // Streaming bodies outlive the hoop: elapsed is TTFB only, so
                // skip the duration histogram (see `STREAM_ROUTE_LABELS`).
                crate::metrics::record_request_count(route, code);
            } else {
                crate::metrics::record_request(route, code, elapsed);
            }
        }
        // Always answer with the resolved request id.
        if let Ok(value) = header::HeaderValue::from_str(&request_id) {
            res.headers_mut().insert("x-request-id", value);
        }
        emit_access_log(
            route,
            &method,
            code,
            dur_ms,
            &request_id,
            slow_request_ms_from(std::env::var("HONKBOX_SLOW_REQUEST_MS").ok().as_deref()),
        );
    }
}

/// Resolve the request id for one API request: reuse an inbound
/// `x-request-id` only when it is a valid ULID, else generate a fresh one
/// (pattern precedent: `mesh.rs` fresh-ULID-per-hop). PURE.
fn request_id_for(req: &Request) -> String {
    req.headers()
        .get("x-request-id")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| ulid::Ulid::from_string(value).ok())
        .map_or_else(|| ulid::Ulid::new().to_string(), |ulid| ulid.to_string())
}

/// Parse the slow-request threshold. PURE. `None` (unset), non-numeric,
/// zero and negative values all fall back to [`DEFAULT_SLOW_REQUEST_MS`].
fn slow_request_ms_from(env: Option<&str>) -> u64 {
    env.and_then(|raw| raw.trim().parse::<i64>().ok())
        .filter(|ms| *ms > 0)
        .map_or(DEFAULT_SLOW_REQUEST_MS, |ms| {
            u64::try_from(ms).unwrap_or(u64::MAX)
        })
}

/// Emit the one access-log line per API request, plus the slow warn.
/// PURE. Streaming routes already carry TTFB-only `dur_ms` because
/// [`TrackMetrics`] measures before the body completes, and the log is
/// emitted here, never awaited on the streaming body.
fn emit_access_log(
    route: &'static str,
    method: &str,
    status: u16,
    dur_ms: u64,
    request_id: &str,
    slow_ms: u64,
) {
    tracing::info!(
        event = "http_request",
        route,
        method,
        status,
        dur_ms,
        request_id,
        "api request served"
    );
    if dur_ms > slow_ms {
        tracing::warn!(
            event = "http_request_slow",
            route,
            method,
            status,
            dur_ms,
            request_id,
            "api request exceeded the slow-request threshold"
        );
    }
}

/// Compression hoop: gzip/brotli only, 1 KiB floor, and an explicit MIME
/// allow-list that excludes gRPC, `image/*` (except SVG, matching
/// `DefaultPredicate`'s exception), and `text/event-stream`. `Content-Range`
/// and 206 are skipped by `Compression` itself.
fn compression() -> Compression {
    // ponytail: explicit MIME list; exotic text/* and +json subtypes stay plain.
    let compressible = [
        "text/plain",
        "text/html",
        "text/css",
        "text/javascript",
        "text/xml",
        "text/csv",
        "application/json",
        "application/javascript",
        "application/xml",
        "application/rss+xml",
        "application/wasm",
        "application/octet-stream",
        "image/svg+xml",
    ];
    let types: Vec<Mime> = compressible
        .iter()
        .map(|mime| mime.parse().expect("static MIME type"))
        .collect();
    Compression::new()
        .disable_all()
        .enable_gzip(CompressionLevel::Default)
        .enable_brotli(CompressionLevel::Default)
        .min_length(usize::from(COMPRESSION_MIN_BYTES))
        .content_types(&types)
}

#[cfg(test)]
mod tests {
    use salvo::Request;
    use salvo::http::HeaderValue;

    use super::{DEFAULT_SLOW_REQUEST_MS, request_id_for, slow_request_ms_from};

    /// A valid inbound ULID id is reused verbatim.
    #[test]
    fn request_id_reuses_valid_ulid() {
        let mut req = Request::new();
        let id = "01ARZ3NDEKTSV4RRFFQ69G5FAV";
        req.headers_mut()
            .insert("x-request-id", HeaderValue::from_static(id));
        assert_eq!(request_id_for(&req), id);
    }

    /// Absent or non-ULID inbound ids never echo: a fresh valid ULID is
    /// generated, and generation differs per call.
    #[test]
    fn request_id_generates_fresh_for_absent_or_invalid() {
        let inbound: [Option<&str>; 4] = [
            None,
            Some("not-a-ulid"),
            Some(""),
            Some("01ARZ3NDEKTSV4RRFFQ69G5FA"),
        ];
        for value in inbound {
            let mut req = Request::new();
            if let Some(value) = value {
                req.headers_mut()
                    .insert("x-request-id", HeaderValue::from_static(value));
            }
            let first = request_id_for(&req);
            let second = request_id_for(&req);
            assert_ne!(first, second, "fresh ids must differ per call");
            assert!(
                ulid::Ulid::from_string(&first).is_ok(),
                "generated id {first} must parse as a ULID"
            );
        }
    }

    /// Unset env falls back to the 30 s default.
    #[test]
    fn slow_threshold_defaults_when_unset() {
        assert_eq!(slow_request_ms_from(None), 30_000);
        assert_eq!(DEFAULT_SLOW_REQUEST_MS, 30_000);
    }

    /// Invalid, zero and negative values silently fall back to the default.
    #[test]
    fn slow_threshold_defaults_on_invalid_values() {
        assert_eq!(slow_request_ms_from(Some("abc")), 30_000);
        assert_eq!(slow_request_ms_from(Some("0")), 30_000);
        assert_eq!(slow_request_ms_from(Some("-5")), 30_000);
        assert_eq!(slow_request_ms_from(Some("")), 30_000);
    }

    /// A positive parse overrides the default, whitespace tolerated, huge
    /// values saturate instead of panicking.
    #[test]
    fn slow_threshold_honors_positive_override() {
        assert_eq!(slow_request_ms_from(Some("1500")), 1_500);
        assert_eq!(slow_request_ms_from(Some(" 42 ")), 42);
        assert_eq!(
            slow_request_ms_from(Some("9223372036854775807")),
            9_223_372_036_854_775_807
        );
    }
}
