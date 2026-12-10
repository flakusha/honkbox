//! Mesh upstream proxy client (TASK-mesh-client-spike + TASK-proxy-stream-safety).
//!
//! The foundation the reroute/discovery tickets build on: an opt-in,
//! config-bounded list of mesh-compatible upstreams and one HTTP client that
//! forwards a framed request per turn, relays responses (SSE included)
//! without buffering, and enforces the header trust boundary below.
//!
//! # The upstream hop is an explicit trust boundary
//!
//! - The ONLY credential ever sent upstream is the per-upstream bearer token
//!   read from honkbox config (`[[mesh.upstreams]] bearer_token`), applied at
//!   this client layer. Caller-supplied credentials (`authorization`, `cookie`,
//!   `x-api-key`) and any `x-honkbox-*` header are NEVER forwarded — the
//!   outbound request is built fresh from [`FORWARDED_REQUEST_HEADERS`], never
//!   by copying the inbound map; the pin tests in `tests/mesh_proxy.rs` prove
//!   the stripped set against a mock upstream.
//! - `x-request-id` is always regenerated locally; client values never travel.
//! - The documented trust assumption: the configured upstream is a trusted
//!   peer over the network path the operator chose. If a deployment's
//!   upstreams are not on a trusted path, isolating that path is operator
//!   configuration (this module performs no transport-level isolation).
//! - Unpredictable job/prompt/request ids are NOT authorization here: this
//!   client makes no identity decisions, and the bearer token is the only
//!   secret material it ever emits.
//! - Bearer tokens are never logged, never in metrics, never in error
//!   strings, and the config `Debug` output redacts them.
//!
//! # Stream rules (TASK-proxy-stream-safety)
//!
//! One framed upstream connection per forwarded request (`Connection: close`
//! per request plus an idle-pool-free client — no v1 multiplexing), redirects
//! disabled (a redirect is an upstream-controlled trust-boundary escape
//! hatch), response bodies streamed through under a byte cap, and cancel
//! propagation: the caller dropping the relayed body aborts the upstream
//! request (dropping the `reqwest` response body closes the connection, and
//! the empty idle pool means nothing lingers).

#![allow(dead_code)] // TASK-reroute-policy mounts the routes that consume this client; the spike ships the foundation + tests only.

use std::time::Duration;

use reqwest::Url;
use salvo::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};

#[cfg(test)]
use std::time::Instant;

// Split seams: the proxy client, reroute policy and response stream live in
// child modules; the original `crate::config::mesh` paths stay intact.
#[path = "mesh/policy.rs"]
mod policy;
#[path = "mesh/proxy.rs"]
mod proxy;
#[path = "mesh/stream.rs"]
mod stream;

// Paths kept for parity; several are consumed only by test harnesses.
#[allow(unused_imports)]
pub(crate) use policy::{
    Cooldowns, MESH_METRIC_KINDS, MeshMetricKind, MeshScope, RerouteHints, mesh_metric_count,
    model_group, model_is_private, parse_name_list, parse_scope, record_mesh_metric,
    select_upstreams, upstream_group, upstream_is_private,
};
// Used by routes/mesh.rs in the server binary and tests/mesh_proxy.rs;
// other path-included test targets have no consumer.
#[allow(unused_imports)]
pub use proxy::MeshProxy;
#[allow(unused_imports)]
pub(crate) use proxy::UpstreamResponse;

/// Routing hints the reroute layer reads BEFORE forwarding. They are absent
/// from [`FORWARDED_REQUEST_HEADERS`], so the client strips them on every hop.
pub(crate) const MESH_SCOPE_HEADER: &str = "x-mesh-scope";
pub(crate) const MESH_TARGET_HEADER: &str = "x-mesh-target";
pub(crate) const MESH_EXCLUDE_HEADER: &str = "x-mesh-exclude";

/// Scope markers (`@private` in a model/upstream name, `x-mesh-scope:
/// private`, `/private/v1` in a path). Any one of them makes the request
/// private; private requests never fall back to public providers.
pub(crate) const PRIVATE_SCOPE_MARKER: &str = "private";
pub(crate) const PRIVATE_PATH_PREFIX: &str = "/private/v1";

/// "Retry budget" is the TOTAL number of forwards one request may make,
/// including the first try. The cap keeps a routing loop from multiplying
/// traffic even if an operator tunes the policy upward.
pub(crate) const DEFAULT_ATTEMPT_BUDGET: usize = 3;
pub(crate) const MAX_ATTEMPT_BUDGET: usize = 4;
pub(crate) const DEFAULT_COOLDOWN: Duration = Duration::from_secs(30);

/// Request headers forwarded to an upstream, by exact (lowercase) name — the
/// whole allowlist. Values are copied from the inbound request; everything
/// else, including every credential header and every `x-honkbox-*` header, is
/// stripped by construction (the outbound request is built fresh from this
/// table, never by copying the inbound map). `user-agent` and `x-request-id`
/// are NOT taken from here: they are always rewritten locally.
///
/// `accept-encoding` is deliberately excluded: this client is built without
/// reqwest's decompression features, so a compressed upstream body would
/// arrive undecodable with `content-encoding` stripped by the response
/// allowlist.
pub(crate) const FORWARDED_REQUEST_HEADERS: &[&str] = &["accept"];

/// Response headers relayed to the honkbox caller, by exact name. Everything
/// else — response `authorization`/`set-cookie`, upstream `x-request-id`
/// echoes, and every hop-by-hop header — is stripped. `retry-after` is not in
/// this table because it is not relayed raw: it is parsed into
/// [`UpstreamResponse::retry_after`] so honkbox's own error envelopes can map
/// it.
pub(crate) const FORWARDED_RESPONSE_HEADERS: &[&str] = &["content-type"];

/// Hop-by-hop headers (RFC 7230 §6.1 plus the `proxy-*` family), stripped in
/// BOTH directions per the ticket. Stripping is by construction on each side
/// (fresh allowlist-built request; allowlist-filtered response); this table
/// exists so the pin tests can prove no allowlist entry ever collides with it
/// and so a future route layer has the named set to assert against.
pub(crate) const HOP_BY_HOP_HEADERS: &[&str] = &[
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

/// Credential headers the ticket names explicitly. They are stripped by the
/// allowlist construction above (they are not in
/// [`FORWARDED_REQUEST_HEADERS`]); the set is named so the injection
/// regression test and any future reviewer can pin exactly what must never
/// appear on an upstream-bound request.
pub(crate) const STRIPPED_CREDENTIAL_HEADERS: &[&str] =
    &["authorization", "cookie", "x-api-key", "x-forwarded-for"];

/// `User-Agent` sent upstream: identifies honkbox + version, never the
/// caller's value.
const USER_AGENT: &str = concat!("honkbox/", env!("CARGO_PKG_VERSION"));

/// Upstream connect timeout. Separate from the read timeout so a hung peer
/// fails fast while a slow SSE stream stays alive.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Upstream read timeout between body chunks (a chat/SSE stream may pause;
/// a dead one must not).
const READ_TIMEOUT: Duration = Duration::from_secs(300);

/// Default cap on ONE relayed response body (64 MiB, the router's own body
/// ceiling): a runaway upstream cannot balloon memory. `[mesh]` may override.
pub const DEFAULT_MAX_RESPONSE_BYTES: u64 = 64 * 1024 * 1024;

/// Default `[mesh] discovery_ttl_secs`: how long a discovery fact stays fresh.
pub const DEFAULT_DISCOVERY_TTL_SECS: u64 = 300;
/// Default `[mesh] discovery_cap`: bounded number of discovered peers.
pub const DEFAULT_DISCOVERY_CAP: usize = 256;

/// Why a mesh forward failed; named codes follow the house envelope
/// conventions (`error.code`). Route-layer rendering (into the OpenAI-style
/// envelope) lands with the reroute ticket; `Display`/`std::error::Error` are
/// implemented so the stream items and that future `IntoResponse` share this
/// enum.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MeshError {
    /// The upstream connection/request itself failed.
    UpstreamUnreachable {
        /// Upstream name (config label, no secrets).
        name: String,
        /// Underlying transport message (reqwest never embeds the bearer).
        message: String,
    },
    /// Reading the response body failed mid-stream.
    UpstreamRead(String),
    /// The relayed body crossed the configured byte cap mid-stream —
    /// rejected, never silently truncated.
    StreamLimitExceeded(u64),
    /// A routing/scope header failed syntax validation (400). Named header,
    /// never the raw value: no URL/token is echoed.
    InvalidHeader(&'static str),
    /// The request body could not be read for routing (400).
    InvalidBody,
    /// Targets conflict with the configured set or with each other (409).
    TargetConflict(String),
    /// A pinned provider exists but is cooling down (502): never reroute.
    TargetUnavailable,
    /// No provider is available for this request (502).
    NoUpstream,
    /// Private scope has no private provider (502): fail closed.
    PrivateScopeBlocked,
    /// The explicit attempt budget was consumed without success (502).
    RetryBudgetExhausted {
        /// Number of forwards actually made.
        attempts: usize,
    },
    /// Mesh is disabled in config (502): no silent local fallback.
    Disabled,
}

impl std::fmt::Display for MeshError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UpstreamUnreachable { name, message } => {
                write!(f, "mesh upstream {name:?} unreachable: {message}")
            }
            Self::UpstreamRead(message) => write!(f, "mesh upstream body read failed: {message}"),
            Self::StreamLimitExceeded(limit) => {
                write!(f, "mesh upstream body exceeded the {limit} byte cap")
            }
            Self::InvalidHeader(name) => write!(f, "invalid {name} header"),
            Self::InvalidBody => write!(f, "mesh request body is unreadable"),
            Self::TargetConflict(name) => write!(f, "mesh target {name:?} conflicts"),
            Self::TargetUnavailable => write!(f, "pinned mesh target is unavailable"),
            Self::NoUpstream => write!(f, "no mesh upstream is available"),
            Self::PrivateScopeBlocked => {
                write!(f, "private scope has no private mesh upstream")
            }
            Self::RetryBudgetExhausted { attempts } => {
                write!(f, "mesh retry budget exhausted after {attempts} attempts")
            }
            Self::Disabled => write!(f, "mesh is disabled"),
        }
    }
}

impl std::error::Error for MeshError {}

impl MeshError {
    /// Named envelope code for the `error.code` field.
    pub(crate) fn code(&self) -> &'static str {
        match self {
            Self::UpstreamUnreachable { .. } | Self::UpstreamRead(_) => "upstream_unavailable",
            Self::StreamLimitExceeded(_) => "upstream_stream_limit",
            Self::InvalidHeader(MESH_TARGET_HEADER) => "mesh_invalid_target",
            Self::InvalidHeader(MESH_EXCLUDE_HEADER) => "mesh_invalid_exclude",
            Self::InvalidHeader(MESH_SCOPE_HEADER) => "mesh_invalid_scope",
            Self::InvalidHeader(_) => "mesh_invalid_header",
            Self::InvalidBody => "mesh_invalid_body",
            Self::TargetConflict(_) => "mesh_target_conflict",
            Self::TargetUnavailable => "mesh_target_unavailable",
            Self::NoUpstream => "mesh_no_upstream",
            Self::PrivateScopeBlocked => "mesh_private_scope_blocked",
            Self::RetryBudgetExhausted { .. } => "mesh_retry_budget_exhausted",
            Self::Disabled => "mesh_disabled",
        }
    }

    /// HTTP status for transport failures (keeps the client's 502 pin).
    pub(crate) fn status() -> StatusCode {
        StatusCode::BAD_GATEWAY
    }

    /// Status for the house envelope: bad routing hints are 400, conflicting
    /// targets 409, everything else is an upstream-class 502.
    pub(crate) fn response_status(&self) -> StatusCode {
        match self {
            Self::InvalidHeader(_) | Self::InvalidBody => StatusCode::BAD_REQUEST,
            Self::TargetConflict(_) => StatusCode::CONFLICT,
            _ => Self::status(),
        }
    }
}

/// One `[[mesh.upstreams]]` entry. `Debug` is HAND-WRITTEN: `LoadedConfig`
/// derives `Debug` and the bearer token must never appear in it (or in any
/// log/panic dump that prints config).
#[derive(Clone)]
pub struct MeshUpstream {
    /// Config label (`name`); used to select an upstream and in error text.
    pub name: String,
    /// Upstream origin (`base_url`); paths are joined onto it per request.
    pub base_url: Url,
    /// Optional bearer token applied at this client layer. Stored, redacted
    /// in `Debug`, never logged or echoed.
    pub bearer_token: Option<String>,
}

impl std::fmt::Debug for MeshUpstream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MeshUpstream")
            .field("name", &self.name)
            .field("base_url", &redacted_userinfo(&self.base_url))
            .field(
                "bearer_token",
                &self.bearer_token.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

/// `[mesh]` config (TASK-mesh-client-spike): opt-in (`enabled` defaults to
/// false) and bounded to the operator's static list — there is no discovery
/// in this ticket. Resolved from [`FileMesh`] via [`MeshConfig::resolve`].
#[derive(Debug, Clone, Default)]
pub struct MeshConfig {
    /// Mesh forwarding off unless the operator flips this on.
    pub enabled: bool,
    /// The bounded upstream list; empty by default.
    pub upstreams: Vec<MeshUpstream>,
    /// Per-response body cap in bytes (`max_response_bytes`), default
    /// [`DEFAULT_MAX_RESPONSE_BYTES`]; enforced mid-stream.
    pub max_response_bytes: u64,
    /// `[mesh] discovery_ttl_secs`: discovery freshness window, default 300.
    pub discovery_ttl_secs: u64,
    /// `[mesh] discovery_cap`: bounded discovered peers, default 256 (min 1).
    pub discovery_cap: usize,
}

/// `[[mesh.upstreams]]` as written: raw strings; [`MeshConfig::resolve`]
/// validates and parses. `Debug` is HAND-WRITTEN for the same reason as
/// [`MeshUpstream`]: derived `Debug` on `FileMesh`/`FileStages`/`LoadedConfig`
/// must never print the raw bearer token.
#[derive(Default, serde::Deserialize)]
pub(crate) struct FileMeshUpstream {
    /// Config label; trimmed, must be non-empty and unique.
    #[serde(default)]
    name: Option<String>,
    /// Upstream origin URL; must parse as absolute http(s).
    #[serde(default)]
    base_url: Option<String>,
    /// Optional bearer token (config secret; redacted everywhere).
    #[serde(default)]
    bearer_token: Option<String>,
}

impl std::fmt::Debug for FileMeshUpstream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileMeshUpstream")
            .field("name", &self.name)
            .field(
                "base_url",
                &self.base_url.as_ref().map(|u| redacted_url_text(u)),
            )
            .field(
                "bearer_token",
                &self.bearer_token.as_ref().map(|_| "<redacted>"),
            )
            .finish()
    }
}

/// `[mesh]` table as written.
#[derive(Debug, Default, serde::Deserialize)]
pub(crate) struct FileMesh {
    /// `enabled`; absent = off.
    #[serde(default)]
    enabled: Option<bool>,
    /// `[[mesh.upstreams]]` entries; absent = none.
    #[serde(default)]
    upstreams: Option<Vec<FileMeshUpstream>>,
    /// `max_response_bytes`; absent = the default cap.
    #[serde(default)]
    max_response_bytes: Option<u64>,
    /// `discovery_ttl_secs`; absent = [`DEFAULT_DISCOVERY_TTL_SECS`].
    #[serde(default)]
    discovery_ttl_secs: Option<u64>,
    /// `discovery_cap`; absent = [`DEFAULT_DISCOVERY_CAP`], min 1.
    #[serde(default)]
    discovery_cap: Option<usize>,
}

/// A rendered URL with userinfo credentials (`user:pass@host`) masked, for
/// `Debug`/error text: config can carry them inside `base_url`, and they are
/// secrets under the same rule as the bearer token.
fn redacted_userinfo(url: &Url) -> String {
    if url.username().is_empty() && url.password().is_none() {
        return url.to_string();
    }
    let mut scrubbed = url.clone();
    let _ = scrubbed.set_username("");
    let _ = scrubbed.set_password(None);
    scrubbed.to_string()
}

/// Echo a raw `base_url` string in a config error without its userinfo:
/// parse what we can and mask, or drop the whole text when it both fails to
/// parse and contains an `@` (credentials may sit anywhere in it).
fn redacted_url_text(raw: &str) -> String {
    match Url::parse(raw) {
        Ok(url) => redacted_userinfo(&url),
        Err(_) if raw.contains('@') => "<redacted>".to_owned(),
        Err(_) => raw.to_owned(),
    }
}

/// Resolve `[mesh] discovery_cap`: default 256; `0` is a named config error
/// (a zero cap would silently drop every discovery hit). Pure.
fn resolve_discovery_cap(raw: Option<usize>) -> Result<usize, String> {
    match raw.unwrap_or(DEFAULT_DISCOVERY_CAP) {
        0 => Err("[mesh] discovery_cap must be at least 1".to_owned()),
        cap => Ok(cap),
    }
}

impl MeshConfig {
    /// Resolve the `[mesh]` file stage: validate the upstream list (labels,
    /// URL parse, uniqueness) — a typo must be a loud config error, never a
    /// silently skipped upstream. `enabled = true` with zero upstreams is an
    /// error; upstreams configured while disabled are allowed (the operator
    /// can flip `enabled` without rewriting the list) and warn once.
    ///
    /// # Errors
    /// Named config-stage strings per the house `load` convention (bad label,
    /// unparseable/non-http `base_url`, duplicate name, enabled-but-empty).
    pub(crate) fn resolve(file: &FileMesh) -> Result<Self, String> {
        let enabled = file.enabled.unwrap_or(false);
        let discovery_cap = resolve_discovery_cap(file.discovery_cap)?;
        let discovery_ttl_secs = file
            .discovery_ttl_secs
            .unwrap_or(DEFAULT_DISCOVERY_TTL_SECS);
        let mut upstreams = Vec::new();
        for (index, entry) in file.upstreams.iter().flatten().enumerate() {
            let name = entry
                .name
                .as_deref()
                .map(str::trim)
                .filter(|n| !n.is_empty())
                .ok_or_else(|| format!("[[mesh.upstreams]] #{index} is missing `name`"))?;
            if upstreams
                .iter()
                .any(|upstream: &MeshUpstream| upstream.name == name)
            {
                return Err(format!("[[mesh.upstreams]] declares {name:?} twice"));
            }
            let raw = entry.base_url.as_deref().map_or_default(str::trim);
            let base_url = Url::parse(raw).map_err(|e| {
                format!(
                    "[[mesh.upstreams]] {name:?} base_url {:?}: {e}",
                    redacted_url_text(raw)
                )
            })?;
            if base_url.scheme() != "http" && base_url.scheme() != "https" {
                return Err(format!(
                    "[[mesh.upstreams]] {name:?} base_url must be http(s), got {:?}",
                    base_url.scheme()
                ));
            }
            upstreams.push(MeshUpstream {
                name: name.to_owned(),
                base_url,
                bearer_token: entry.bearer_token.clone(),
            });
        }
        if enabled && upstreams.is_empty() {
            return Err(
                "[mesh] enabled = true but no [[mesh.upstreams]] are configured".to_owned(),
            );
        }
        if !enabled && !upstreams.is_empty() {
            tracing::warn!("[mesh] upstreams are configured but enabled = false; mesh stays off");
        }
        Ok(Self {
            enabled,
            upstreams,
            max_response_bytes: file
                .max_response_bytes
                .filter(|cap| *cap > 0)
                .unwrap_or(DEFAULT_MAX_RESPONSE_BYTES),
            discovery_ttl_secs,
            discovery_cap,
        })
    }
}

/// Regenerate the `x-request-id` for an upstream hop: a fresh ULID, never a
/// client-supplied value.
fn new_request_id() -> String {
    ulid::Ulid::new().to_string()
}

/// Build the outbound header set from the static allowlist. PURE — the pin
/// tests call this directly. Copies `accept` VALUE from the inbound request,
/// rewrites `user-agent` and `x-request-id`, and lets
/// the caller set `connection: close` (one framed connection per request).
/// Every other inbound header — `accept-encoding`, credentials,
/// `x-honkbox-*`, `x-forwarded-for`, hop-by-hop — never reaches the returned
/// map because the map is built fresh from [`FORWARDED_REQUEST_HEADERS`],
/// not copied.
pub(crate) fn build_request_headers(inbound: &HeaderMap, request_id: &str) -> HeaderMap {
    let mut out = HeaderMap::new();
    for name in FORWARDED_REQUEST_HEADERS {
        let Ok(name) = HeaderName::from_bytes(name.as_bytes()) else {
            continue;
        };
        if let Some(value) = inbound.get(&name) {
            out.insert(name, value.clone());
        }
    }
    out.insert(header::USER_AGENT, HeaderValue::from_static(USER_AGENT));
    if let Ok(value) = HeaderValue::from_str(request_id) {
        out.insert("x-request-id", value);
    }
    out
}

/// Filter an upstream response down to [`FORWARDED_RESPONSE_HEADERS`]. PURE.
/// Hop-by-hop headers and `x-request-id` echoes are stripped by construction
/// (not in the table).
pub(crate) fn filter_response_headers(upstream: &HeaderMap) -> HeaderMap {
    let mut out = HeaderMap::new();
    for name in FORWARDED_RESPONSE_HEADERS {
        let Ok(name) = HeaderName::from_bytes(name.as_bytes()) else {
            continue;
        };
        if let Some(value) = upstream.get(&name) {
            out.insert(name, value.clone());
        }
    }
    out
}

/// Parse `retry-after` (delta-seconds form) from an upstream response for
/// mapping into honkbox's own error envelopes. `None` when absent, invalid,
/// or an HTTP-date form (only seconds are mapped).
fn parse_retry_after(headers: &HeaderMap) -> Option<Duration> {
    headers
        .get(header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
}

#[cfg(test)]
#[path = "mesh/tests.rs"]
mod tests;
