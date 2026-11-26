use std::time::Duration;

use bytes::Bytes;
use salvo::http::{HeaderMap, Method, ResBody, StatusCode, header};
use tokio_stream::StreamExt as _;

use super::{
    CONNECT_TIMEOUT, MeshConfig, MeshError, MeshUpstream, READ_TIMEOUT, USER_AGENT,
    build_request_headers, filter_response_headers, new_request_id, parse_retry_after,
    stream::CappedStream,
};
// Intra-doc link target for `UpstreamResponse::headers`.
#[allow(unused_imports)]
use super::FORWARDED_RESPONSE_HEADERS;

/// The mesh proxy client: one shared `reqwest::Client` (bounded timeouts, no
/// redirects, no connection reuse) plus the validated upstream list.
#[derive(Clone)]
pub struct MeshProxy {
    client: reqwest::Client,
    upstreams: Vec<MeshUpstream>,
    /// Per-response body cap.
    max_response_bytes: u64,
}

impl MeshProxy {
    /// Build a client for a resolved config.
    ///
    /// # Errors
    /// Only if `reqwest` cannot build its client (TLS backend failure).
    pub fn new(config: &MeshConfig) -> Result<Self, reqwest::Error> {
        let client = reqwest::Client::builder()
            .connect_timeout(CONNECT_TIMEOUT)
            .read_timeout(READ_TIMEOUT)
            // TASK-proxy-stream-safety: no shared upstream multiplexing in
            // v1 — every request owns one framed connection (`Connection:
            // close` is also set per request) and nothing sits idle in a pool.
            .redirect(reqwest::redirect::Policy::none())
            .pool_max_idle_per_host(0)
            .user_agent(USER_AGENT)
            .build()?;
        Ok(Self {
            client,
            upstreams: config.upstreams.clone(),
            max_response_bytes: config.max_response_bytes,
        })
    }

    /// Resolve an upstream by config label.
    pub(crate) fn upstream(&self, name: &str) -> Option<&MeshUpstream> {
        self.upstreams.iter().find(|u| u.name == name)
    }

    /// The configured list, for the reroute policy's pure selector. The
    /// list is immutable after construction and ordered by config.
    pub(crate) fn upstreams(&self) -> &[MeshUpstream] {
        &self.upstreams
    }

    /// Forward ONE framed request to the named upstream and return the
    /// relayed response. The body streams through under the byte cap;
    /// dropping the returned body aborts the upstream connection (cancel
    /// propagation). Headers follow the module trust boundary exactly.
    ///
    /// # Errors
    /// [`MeshError::UpstreamUnreachable`] for a non-path target, an origin
    /// mismatch, or a transport failure; body-read failures and the size cap
    /// surface as stream items, not here.
    pub(crate) async fn forward(
        &self,
        upstream: &MeshUpstream,
        method: Method,
        target: &str,
        inbound_headers: &HeaderMap,
        body: Bytes,
    ) -> Result<UpstreamResponse, MeshError> {
        let request_id = new_request_id();
        // Trust boundary: `target` must be a plain absolute-path reference.
        // An absolute URL, a network-path reference (`//host`), or a
        // backslash variant can replace the configured authority — and this
        // is exactly where the per-upstream bearer gets attached. Reject
        // every non-path form before the URL is even parsed.
        if !target.starts_with('/')
            || target.starts_with("//")
            || target.as_bytes().get(1).is_some_and(|b| *b == b'\\')
        {
            return Err(MeshError::UpstreamUnreachable {
                name: upstream.name.clone(),
                message: format!("target {target:?} is not a path-only reference"),
            });
        }
        let url = upstream
            .base_url
            .join(target)
            .map_err(|_| MeshError::UpstreamUnreachable {
                name: upstream.name.clone(),
                message: format!("target path {target:?} does not join the configured base_url"),
            })?;
        // Belt and suspenders: URL normalization (e.g. a stripped newline
        // before a backslash) can still turn a path into a foreign authority.
        // Assert the origin here, before the bearer is attached, and fail
        // closed with the named unreachable error.
        if url.scheme() != upstream.base_url.scheme()
            || url.host_str() != upstream.base_url.host_str()
            || url.port_or_known_default() != upstream.base_url.port_or_known_default()
        {
            return Err(MeshError::UpstreamUnreachable {
                name: upstream.name.clone(),
                message: format!("target {target:?} resolves outside the configured origin"),
            });
        }
        let mut request = self
            .client
            .request(method, url)
            .headers(build_request_headers(inbound_headers, &request_id))
            .header(header::CONNECTION, "close");
        // The ONLY credential that ever travels upstream: the operator's
        // per-upstream bearer, applied here at the client layer. Never
        // logged, never echoed.
        if let Some(token) = upstream.bearer_token.as_deref().filter(|t| !t.is_empty()) {
            request = request.bearer_auth(token);
        }
        if !body.is_empty() {
            request = request.body(body);
        }
        let response = request.send().await.map_err(|e| {
            MeshError::UpstreamUnreachable {
                name: upstream.name.clone(),
                // reqwest error text covers the transport cause; it does
                // not include request headers (and the bearer was applied
                // by value, never stored on the client).
                message: e.to_string(),
            }
        })?;
        let status = response.status();
        let headers = filter_response_headers(response.headers());
        let retry_after = parse_retry_after(response.headers());
        let stream = CappedStream::new(
            response
                .bytes_stream()
                .map(|item| item.map_err(|e| MeshError::UpstreamRead(e.to_string()))),
            self.max_response_bytes,
        );
        Ok(UpstreamResponse {
            status,
            headers,
            retry_after,
            body: ResBody::stream(stream),
        })
    }
}

/// A relayed upstream response: status, the allowlisted header set,
/// `retry-after` mapped out of the raw headers, and the streaming body.
pub(crate) struct UpstreamResponse {
    /// Upstream status, relayed as-is (route layers map error classes).
    pub status: StatusCode,
    /// [`FORWARDED_RESPONSE_HEADERS`] only; everything else stripped.
    pub headers: HeaderMap,
    /// Parsed `retry-after` (delta-seconds), for honkbox's own envelopes.
    pub retry_after: Option<Duration>,
    /// Streaming body (SSE frames included) under the byte cap.
    pub body: ResBody,
}
