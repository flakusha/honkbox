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
        crate::salvo_support::respond(res, refusal);
        ctrl.skip_rest();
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
        if crate::metrics::STREAM_ROUTE_LABELS.contains(&route) {
            // Streaming bodies outlive the hoop: elapsed is TTFB only, so
            // skip the duration histogram (see `STREAM_ROUTE_LABELS`).
            crate::metrics::record_request_count(route, code);
        } else {
            crate::metrics::record_request(route, code, started.elapsed());
        }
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
