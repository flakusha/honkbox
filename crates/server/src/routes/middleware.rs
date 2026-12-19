use std::{collections::HashMap, time::Instant};

use salvo::http::{HeaderMap, StatusCode};
use salvo::prelude::*;

use jsonwebtoken::{Algorithm, DecodingKey, Validation};

use super::image_ops_dedup::sha256_hex;
use super::runtime_config;

/// JWT arm outcome: `Pass` runs the request, `Forbidden` answers the named
/// 403, `Reject` falls through to the 401 (arm off or token untrusted).
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum JwtVerdict {
    Pass,
    Forbidden(&'static str),
    Reject,
}

/// JWT bearer attempt (see [`verify_jwt`]). `None` token or unconfigured
/// material is `Reject`, not an error — the env-key path already ran.
pub(crate) async fn jwt_verdict(
    provided: Option<&str>,
    jwt: &crate::config::JwtConfig,
    method: &salvo::http::Method,
    path: &str,
) -> JwtVerdict {
    if !jwt.enabled() {
        return JwtVerdict::Reject;
    }
    let claims = match provided {
        Some(token) => match verify_jwt(token, jwt).await {
            Some(claims) => claims,
            None => return JwtVerdict::Reject,
        },
        None => return JwtVerdict::Reject,
    };
    let required = required_scope(method, path);
    if !jwt_scope_grants(&claims, required) {
        return JwtVerdict::Forbidden(required);
    }
    // Minting a signed content URL hands back a READ credential (same rule
    // as the scoped env-key path above).
    if mints_read_credential(method, path) && !jwt_scope_grants(&claims, "read") {
        return JwtVerdict::Forbidden("read");
    }
    JwtVerdict::Pass
}

/// Keyless routes: the liveness/metrics probes, GET only (so a scraper
/// cannot write anything and probes stay cheap).
pub(crate) fn is_probe_exempt(method: &salvo::http::Method, path: &str) -> bool {
    method == salvo::http::Method::GET && (path == "/health" || path == "/metrics")
}

/// One path segment that can only be a literal id or file name: non-empty, no
/// percent-encoding (nothing may decode into another shape) and no `.`/`..`
/// traversal. Segment COUNT is matched by [`is_content_route_path`], so extra
/// or missing segments never reach here.
fn is_plain_segment(segment: &str) -> bool {
    !segment.is_empty() && !segment.contains('%') && segment != "." && !segment.contains("..")
}

/// Exactly the two mounted content routes (`salvo_routes::specials::router`):
/// `GET /v1/jobs/{id}/bundle.zip` and `GET /v1/jobs/{id}/content/{name}`, each
/// with its precise segment count. Every other path stays on the bearer path —
/// including the `/v1/docs/{**path}` catch-all, which a substring test would
/// wrongly qualify.
fn is_content_route_path(path: &str) -> bool {
    let Some(rest) = path.strip_prefix("/v1/jobs/") else {
        return false;
    };
    let mut segments = rest.split('/');
    match (
        segments.next(),
        segments.next(),
        segments.next(),
        segments.next(),
    ) {
        (Some(id), Some("bundle.zip"), None, None) => is_plain_segment(id),
        (Some(id), Some("content"), Some(name), None) => {
            is_plain_segment(id) && is_plain_segment(name)
        }
        _ => false,
    }
}
/// Signed content requests carry their credential in additive query params.
/// Both mandatory params (`expires`, `sig`) must be present for this layer to
/// step aside: `job_content` then verifies the HMAC and expiry before any file
/// read, so a forged pair still gets the named `invalid_signed_url` 401. A
/// partial set stays on the bearer path, never a silent bypass. Only the two
/// mounted content routes qualify, matched by exact shape (see
/// [`is_content_route_path`]) — never by substring.
pub(crate) fn is_signed_content_request(req: &Request) -> bool {
    if req.method() != salvo::http::Method::GET {
        return false;
    }
    if !is_content_route_path(req.uri().path()) {
        return false;
    }
    // `scope` is optional in the signature (it defaults to `read`), so only
    // the two non-optional params gate this exemption. Parse pairs rather
    // than searching raw substrings: `junk=expires=0` has no `expires` key,
    // and a substring check would skip bearer for a default (unsigned) query.
    req.uri().query().is_some_and(|query| {
        let value = |key: &str| {
            query.split('&').find_map(|pair| {
                let (name, value) = pair.split_once('=')?;
                (name == key && !value.is_empty()).then_some(value)
            })
        };
        super::signed_urls::signature_present(value("expires"), value("sig"))
    })
}

/// One lookup in the scope layer: `(env NAME, allowed)` for a matching key.
/// The name is safe to hand out; the key value never leaves this function.
fn scoped_key_match<'a>(
    key: Option<&str>,
    scope_map: &'a [(String, Vec<String>)],
    required: &str,
) -> Option<(&'a str, bool)> {
    let key = key?;
    for (env_name, scopes) in scope_map {
        let expected = env_var(env_name).filter(|value| !value.is_empty());
        if matches!((expected, key), (Some(e), p) if constant_time_eq(e.as_bytes(), p.as_bytes())) {
            return Some((
                env_name,
                scopes.iter().any(|scope| scope.as_str() == required),
            ));
        }
    }
    None
}

/// `Some(allowed)` when the presented key belongs to a configured scoped env
/// name; `None` when it is not a scoped consumer (legacy or unknown key).
pub(crate) fn scoped_key_verdict(
    key: Option<&str>,
    scope_map: &[(String, Vec<String>)],
    required: &str,
) -> Option<bool> {
    scoped_key_match(key, scope_map, required).map(|(_, allowed)| allowed)
}

/// Stable idempotency consumer for `POST /v1/image-ops`: the matched scope's
/// env NAME when scopes are configured (never a credential), otherwise the
/// sha256 of the presented bearer key. All Salvo routes call this one
/// handler, so the namespace is shared. No header at all (auth-off dev/test)
/// shares a single anonymous consumer.
pub(crate) fn consumer_id(headers: &HeaderMap) -> String {
    let (_, scope_map) = runtime_config::scope_facts();
    consumer_id_for(presented_key(headers), &scope_map)
}

/// [`consumer_id`] for a presented credential and an explicit scope
/// registry: the matched scope env NAME, else the sha256 of the credential
/// (of `anonymous` when none was presented).
fn consumer_id_for(presented: Option<&str>, scope_map: &[(String, Vec<String>)]) -> String {
    if !scope_map.is_empty()
        && let Some((env_name, _)) = scoped_key_match(presented, scope_map, "write")
    {
        return env_name.to_owned();
    }
    presented.map_or_else(
        || sha256_hex(b"anonymous"),
        |key| sha256_hex(key.as_bytes()),
    )
}

/// `POST /v1/content-urls` mints a signed READ credential, so a scoped
/// consumer needs both `write` (the verb) and `read` (what it hands back).
pub(crate) fn mints_read_credential(method: &salvo::http::Method, path: &str) -> bool {
    method == salvo::http::Method::POST && path == "/v1/content-urls"
}

/// Route-family → required scope. Admin families are checked first for every
/// verb, then all non-GET verbs are writes, then GET is a read. Lifecycle
/// verbs (managed app start/stop, provenance refresh) are admin too.
/// Destructive model verbs (delete, unload) are admin on both the v1 and the
/// llama-swap-compat surfaces.
pub(crate) fn required_scope(method: &salvo::http::Method, path: &str) -> &'static str {
    if path.starts_with("/v1/downloads")
        || path.starts_with("/v1/shared-library")
        || path.starts_with("/v1/external-tools")
        || path == "/v1/models/refresh"
        || path == "/v1/models/import"
        || path.starts_with("/api/config")
        || path.starts_with("/v1/config")
        || (path.starts_with("/v1/models/")
            && (method == salvo::http::Method::DELETE || path.ends_with("/unload")))
        || path.starts_with("/api/models/unload")
        || (path.starts_with("/v1/apps/") && (path.ends_with("/start") || path.ends_with("/stop")))
        || path == "/comfyui/start"
        || path == "/v1/catalog/provenance/refresh"
    {
        return "admin";
    }
    if method != salvo::http::Method::GET {
        return "write";
    }
    "read"
}

/// Named 403 carrying the required scope; no key value is echoed.
pub(crate) fn insufficient_scope_response(required: &str) -> Response {
    super::openai_constraints::openai_error_response(
        StatusCode::FORBIDDEN,
        format!("Missing required scope: {required}"),
        Some("insufficient_scope"),
    )
}

/// Env read for the bearer key VALUE (REQ-7). Production: `std::env`, per
/// request, so rotation needs no restart. Test builds (this module is
/// `#[path]`-included into integration tests that run with
/// `forbid(unsafe_code)`): `set_env_var` injects overrides instead of
/// mutating the process-global env; the real env is still consulted first
/// when the name is not overridden.
#[cfg(not(test))]
pub(crate) fn env_var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

#[cfg(test)]
pub(super) static ENV_OVERRIDES: std::sync::Mutex<
    Option<std::collections::HashMap<String, String>>,
> = std::sync::Mutex::new(None);

/// Test-only env override (`Some` sets, `None` clears); see [`env_var`].
/// Only the `#[path]`-included integration tests call it, so the unit-test
/// build of this module sees it as dead code.
#[cfg(test)]
#[allow(dead_code)]
pub fn set_env_var(name: &str, value: Option<&str>) {
    let mut slot = ENV_OVERRIDES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let map = slot.get_or_insert_with(Default::default);
    match value {
        Some(v) => {
            map.insert(name.to_owned(), v.to_owned());
        }
        None => {
            map.remove(name);
        }
    }
}

#[cfg(test)]
pub(crate) fn env_var(name: &str) -> Option<String> {
    let slot = ENV_OVERRIDES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    slot.as_ref()
        .and_then(|map| map.get(name).cloned())
        .or_else(|| std::env::var(name).ok())
}

/// Hand-rolled constant-time byte comparison (REQ-7: no new dependency).
/// Double-pass over the longer slice with zero-fill for the shorter one, so
/// the work done does not depend on where (or whether) the inputs differ;
/// the length XOR folds any length mismatch into the same accumulator.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut acc = (a.len() ^ b.len()) as u64;
    for i in 0..a.len().max(b.len()) {
        let x = u64::from(a.get(i).copied().unwrap_or(0));
        let y = u64::from(b.get(i).copied().unwrap_or(0));
        acc |= x ^ y;
    }
    acc == 0
}

/// 401 with the OpenAI-shaped error envelope. Built inline via `json!` —
/// `OpenAiError::new` maps non-400/404/429/5xx classes to `server_error`,
/// and auth needs `authentication_error` + `invalid_api_key`; api-types is
/// shared DTO territory we do not extend here.
pub(crate) fn unauthorized_response() -> Response {
    let body = serde_json::json!({
        "error": {
            "message": "Invalid API key provided.",
            "type": "authentication_error",
            "param": null,
            "code": "invalid_api_key"
        }
    });
    let mut res = Response::new();
    res.status_code(StatusCode::UNAUTHORIZED);
    res.render(Json(body));
    res
}

/// JWT claims the bearer arm enforces. `exp` is required by [`Validation`].
/// (missing/expired = reject); `iss`/`aud` pin to the configured expectations
/// when set. Scopes ride the `scope` (space-delimited, `OAuth2` convention)
/// and/or `scp` (string or array) claims; a token carrying neither is
/// unconstrained (like the legacy key), a token carrying either must name
/// the route family's required scope or the arm answers the named 403.
#[derive(Debug, serde::Deserialize)]
struct JwtClaims {
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    scp: Option<serde_json::Value>,
}

/// Verify a bearer token against `[auth] jwt_*`: signature + expiry +
/// issuer + audience. `Some(claims)` on full pass, `None` on ANY failure
/// (missing material, bad signature, expired token, wrong iss/aud,
/// unreachable JWKS) — fail-closed; the caller answers 401. The token VALUE
/// is never logged, never in metrics, never echoed. HS256 re-reads its
/// secret per request and JWKS refreshes through a TTL cache, so rotation
/// needs no restart either way.
#[allow(dead_code)] // JWT arm retained for scoped bearer support
async fn verify_jwt(token: &str, jwt: &crate::config::JwtConfig) -> Option<JwtClaims> {
    let validation = jwt_validation(jwt);
    if let Some(claims) = verify_hs256(token, jwt, &validation) {
        return Some(claims);
    }
    verify_rs256(token, jwt, &validation).await
}

/// Shared claim rules: expiry required, `iss`/`aud` pinned when configured,
/// drift leeway from `[auth] jwt_clock_skew_secs`.
fn jwt_validation(jwt: &crate::config::JwtConfig) -> Validation {
    let mut validation = Validation::new(Algorithm::HS256);
    validation.leeway = jwt.clock_skew_secs;
    if let Some(issuer) = jwt.issuer.as_deref() {
        validation.set_issuer(&[issuer]);
    }
    if let Some(audience) = jwt.audience.as_deref() {
        validation.set_audience(&[audience]);
    }
    validation
}

/// HS256 attempt: secret re-read per request (rotation without a restart);
/// missing/empty secret is a quiet miss so the JWKS arm still runs.
fn verify_hs256(
    token: &str,
    jwt: &crate::config::JwtConfig,
    validation: &Validation,
) -> Option<JwtClaims> {
    let name = jwt.secret_env.as_deref()?;
    let secret = env_var(name).filter(|s| !s.is_empty())?;
    let key = DecodingKey::from_secret(secret.as_bytes());
    jsonwebtoken::decode::<JwtClaims>(token, &key, validation)
        .ok()
        .map(|data| data.claims)
}

/// RS256 attempt: `kid`-selected key from the TTL-cached JWKS.
#[allow(dead_code)] // JWT arm retained for scoped bearer support
async fn verify_rs256(
    token: &str,
    jwt: &crate::config::JwtConfig,
    hs: &Validation,
) -> Option<JwtClaims> {
    let url = jwt.jwks_url.as_deref()?;
    let kid = jsonwebtoken::decode_header(token).ok()?.kid?;
    let mut rs = hs.clone();
    rs.algorithms = vec![Algorithm::RS256];
    let key = jwks_key(url, &kid).await?;
    jsonwebtoken::decode::<JwtClaims>(token, &key, &rs)
        .ok()
        .map(|data| data.claims)
}

/// Scope check for a verified token: every `scope`/`scp` entry is granted;
/// an empty grant set means the token states no restriction (allow).
fn jwt_scope_grants(claims: &JwtClaims, required: &str) -> bool {
    let mut granted: Vec<&str> = Vec::new();
    if let Some(scope) = claims.scope.as_deref() {
        granted.extend(scope.split_whitespace());
    }
    match &claims.scp {
        Some(serde_json::Value::String(s)) => granted.extend(s.split_whitespace()),
        Some(serde_json::Value::Array(items)) => {
            granted.extend(items.iter().filter_map(|v| v.as_str()));
        }
        _ => {}
    }
    granted.is_empty() || granted.contains(&required)
}

/// JWKS key cache: `kid` → decoding key, pinned to the URL it came from.
/// Stale entries and `kid` misses trigger one refresh before giving up, so
/// rotation lands without a restart; a failed refresh is fail-closed
/// (reject) rather than served stale.
#[allow(dead_code)] // JWT arm retained for scoped bearer support
#[derive(Default)]
struct JwksCache {
    url: Option<String>,
    fetched_at: Option<Instant>,
    keys: HashMap<String, DecodingKey>,
}

/// JWKS entries outlive this long before a request forces a refresh.
#[allow(dead_code)] // JWT arm retained for scoped bearer support
const JWKS_TTL: std::time::Duration = std::time::Duration::from_secs(300);

#[allow(dead_code)] // JWT arm retained for scoped bearer support
static JWKS: std::sync::OnceLock<tokio::sync::RwLock<JwksCache>> = std::sync::OnceLock::new();

/// `kid`-selected RS256 key from the issuer JWKS, TTL-cached. `None` on any
/// fetch/parse/miss failure — fail-closed upstream.
#[allow(dead_code)] // JWT arm retained for scoped bearer support
async fn jwks_key(url: &str, kid: &str) -> Option<DecodingKey> {
    let slot = JWKS.get_or_init(|| tokio::sync::RwLock::new(JwksCache::default()));
    {
        let cache = slot.read().await;
        let fresh = cache.fetched_at.is_some_and(|at| at.elapsed() < JWKS_TTL);
        if cache.url.as_deref() == Some(url)
            && fresh
            && let Some(key) = cache.keys.get(kid)
        {
            return Some(key.clone());
        }
    }
    let fresh = fetch_jwks(url).await?;
    let mut cache = slot.write().await;
    cache.url = Some(url.to_owned());
    cache.fetched_at = Some(Instant::now());
    cache.keys = fresh;
    cache.keys.get(kid).cloned()
}

/// Fetch + parse an issuer JWKS document, keeping RSA keys only.
#[allow(dead_code)] // JWT arm retained for scoped bearer support
async fn fetch_jwks(url: &str) -> Option<HashMap<String, DecodingKey>> {
    let doc: JwksDocument = reqwest::get(url).await.ok()?.json().await.ok()?;
    let mut keys = HashMap::new();
    for key in doc.keys {
        if key.kty.as_deref() != Some("RSA") {
            continue;
        }
        let (Some(kid), Some(n), Some(e)) = (key.kid, key.n, key.e) else {
            continue;
        };
        if let Ok(key) = DecodingKey::from_rsa_components(&n, &e) {
            keys.insert(kid, key);
        }
    }
    Some(keys)
}

/// JWKS document shape: only the RSA fields the arm needs.
#[allow(dead_code)] // JWT arm retained for scoped bearer support
#[derive(Debug, serde::Deserialize)]
struct JwksDocument {
    #[serde(default)]
    keys: Vec<JwkEntry>,
}

/// One JWK: `kid`-addressed RSA components (all optional — incomplete
/// entries are skipped, never trusted).
#[allow(dead_code)] // JWT arm retained for scoped bearer support
#[derive(Debug, serde::Deserialize)]
struct JwkEntry {
    #[serde(default)]
    kid: Option<String>,
    #[serde(default)]
    kty: Option<String>,
    #[serde(default)]
    n: Option<String>,
    #[serde(default)]
    e: Option<String>,
}

/// The bearer layer decision, shared by the Salvo hoop and the
/// image-ops idempotency identity.
#[path = "middleware/bearer_verdict.rs"]
mod bearer_verdict;
/// The image-ops idempotency identity (TASK-image-ops-idempotency-isolation).
#[path = "middleware/image_ops_identity.rs"]
mod image_ops_identity;

#[allow(unused_imports)] // re-exports consumed by sibling modules in the binary target
pub(crate) use self::bearer_verdict::{BearerVerdict, bearer_verdict, presented_key};
#[allow(unused_imports)] // identity types are used by the route module
pub(crate) use self::image_ops_identity::{IdentityRefusal, ImageOpIdentity, image_op_identity};

#[cfg(test)]
#[path = "middleware/tests.rs"]
mod tests;
