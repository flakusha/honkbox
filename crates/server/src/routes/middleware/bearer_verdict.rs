//! The bearer layer's decision for one request, in one place: the Salvo
//! hoop (`salvo_middleware::RequireBearer`) answers with it, and the
//! image-ops idempotency identity resolves through it before any ledger
//! lookup (`TASK-image-ops-idempotency-isolation`).

use salvo::http::{HeaderMap, Method, header};

use super::super::{AppConfig, runtime_config};
use super::{
    JwtVerdict, constant_time_eq, env_var, jwt_verdict, mints_read_credential, required_scope,
    scoped_key_verdict,
};

/// The bearer credential a request presented (`Authorization: Bearer …`,
/// either scheme case, trimmed, never empty): `None` when absent, malformed
/// or blank. The key VALUE never leaves the bearer layer.
pub(crate) fn presented_key(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| {
            value
                .strip_prefix("Bearer ")
                .or_else(|| value.strip_prefix("bearer "))
        })
        .map(str::trim)
        .filter(|key| !key.is_empty())
}

/// What the bearer layer decided about one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BearerVerdict {
    /// The deployment runs without bearer auth: nothing is checked.
    Open,
    /// The credential is trusted: a registry key holding the required
    /// scope, the legacy env key, or a JWT that verified.
    Trusted,
    /// Trusted identity without the scope named here (the named 403).
    Forbidden(&'static str),
    /// No credential matched (the named 401).
    Unknown,
}

/// Decide one request. Order: auth off; scoped registry key (plus the extra
/// `read` a signed-URL mint hands back); the legacy env key; the JWT arm —
/// fail-closed to `Unknown`.
pub(crate) async fn bearer_verdict(
    config: &AppConfig,
    method: &Method,
    path: &str,
    provided: Option<&str>,
) -> BearerVerdict {
    if config.auth.mode != crate::config::AuthMode::Bearer {
        return BearerVerdict::Open;
    }
    let (scopes_enabled, scope_map) = runtime_config::scope_facts();
    if scopes_enabled && !scope_map.is_empty() {
        let required = required_scope(method, path);
        if let Some(allowed) = scoped_key_verdict(provided, &scope_map, required) {
            if !allowed {
                return BearerVerdict::Forbidden(required);
            }
            if mints_read_credential(method, path)
                && !matches!(scoped_key_verdict(provided, &scope_map, "read"), Some(true))
            {
                return BearerVerdict::Forbidden("read");
            }
            return BearerVerdict::Trusted;
        }
    }
    let expected = env_var(&config.auth.api_key_env).filter(|key| !key.is_empty());
    if matches!((expected, provided), (Some(e), Some(p)) if constant_time_eq(e.as_bytes(), p.as_bytes()))
    {
        return BearerVerdict::Trusted;
    }
    // JWT arm (additive): off unless `[auth] jwt_*` configures material.
    // Fail-closed: any bad token ends at `Unknown`.
    match jwt_verdict(provided, &config.auth.jwt, method, path).await {
        JwtVerdict::Pass => BearerVerdict::Trusted,
        JwtVerdict::Forbidden(scope) => BearerVerdict::Forbidden(scope),
        JwtVerdict::Reject => BearerVerdict::Unknown,
    }
}
