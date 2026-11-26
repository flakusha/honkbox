/// `[server] auth` mode (REQ-7): `none` (default, loopback-only
/// operation) or `bearer` (every route except the probes requires
/// `Authorization: Bearer <key>`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AuthMode {
    /// No auth; the bind-address fail-closed check in `main::serve` is the
    /// safety net for non-loopback binds.
    #[default]
    None,
    /// Bearer-key auth against the `[auth] api_key_env` value.
    Bearer,
}

impl AuthMode {
    /// Parse the `[server] auth` file key; whitespace-insensitive,
    /// case-insensitive; anything but `none`/`bearer` is a config error.
    fn parse(raw: &str, where_: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "bearer" => Ok(Self::Bearer),
            other => Err(format!(
                "{where_}: invalid [server] auth value {other:?} (expected none or bearer)"
            )),
        }
    }
}

/// Default `[auth] jwt_clock_skew_secs`: 60 s of `exp`/`nbf` leeway for
/// clock drift between issuer and this server (operator-tightenable; `0`
/// means exact).
pub const DEFAULT_JWT_CLOCK_SKEW_SECS: u64 = 60;

/// Resolved auth settings (REQ-7): the `[server] auth` mode plus the NAME
/// of the env var holding the bearer key (`[auth] api_key_env`). The key
/// VALUE is never stored here — the route middleware reads it per request
/// via `std::env`, so it cannot leak into logs, metrics, or dumps.
#[derive(Debug, Clone)]
pub struct AuthConfig {
    /// `[server] auth`.
    pub mode: AuthMode,
    /// `[auth] api_key_env`: env var NAME read at request time.
    pub api_key_env: String,
    /// `[auth] jwt_*`: the additive JWT bearer arm (off when unconfigured).
    pub jwt: JwtConfig,
}

impl Default for AuthConfig {
    fn default() -> Self {
        Self {
            mode: AuthMode::None,
            api_key_env: "HONKBOX_API_KEY".to_owned(),
            jwt: JwtConfig::default(),
        }
    }
}

/// Resolved `[auth] jwt_*` knobs: the additive JWT bearer arm. Everything is
/// fail-closed at request time — a token is trusted only when the material
/// is present AND signature + expiry + issuer + audience all verify. When
/// neither material source is configured the arm is off and the legacy
/// env-key path runs byte-for-byte as before. Only NAMES/URLs/expectations
/// are stored here: the HS256 secret is re-read from its env var per
/// request (rotation without a restart) and JWKS keys refresh through a
/// TTL cache (rotation via refresh, no restart).
#[derive(Debug, Clone)]
pub struct JwtConfig {
    /// `[auth] jwt_secret_env`: NAME of the env var holding the HS256 secret.
    pub secret_env: Option<String>,
    /// `[auth] jwt_jwks_url`: issuer JWKS URL for RS256 (`kid` selection).
    pub jwks_url: Option<String>,
    /// `[auth] jwt_issuer`: expected `iss` (unchecked when unset).
    pub issuer: Option<String>,
    /// `[auth] jwt_audience`: expected `aud` (unchecked when unset).
    pub audience: Option<String>,
    /// `[auth] jwt_clock_skew_secs`: `exp`/`nbf` leeway in seconds.
    pub clock_skew_secs: u64,
}

impl Default for JwtConfig {
    fn default() -> Self {
        Self {
            secret_env: None,
            jwks_url: None,
            issuer: None,
            audience: None,
            clock_skew_secs: DEFAULT_JWT_CLOCK_SKEW_SECS,
        }
    }
}

impl JwtConfig {
    /// The JWT arm is on when either key-material source is configured.
    pub fn enabled(&self) -> bool {
        self.secret_env.is_some() || self.jwks_url.is_some()
    }
}

/// Resolved `[auth]` signed-URL and scoped-key facts. Kept separate from
/// [`AuthConfig`] so the existing single-key mode (and its struct literals)
/// stays unchanged. Only env-var NAMES are stored — never secret VALUES.
#[derive(Debug, Clone)]
pub struct AuthFactsConfig {
    /// `[auth] signed_url_secret_env`: NAME of the secret's env var.
    pub signed_url_secret_env: String,
    /// `[auth] signed_url_ttl_secs`: signed-URL lifetime in seconds.
    pub signed_url_ttl_secs: u64,
    /// `[[auth.scopes]]` entries, de-duplicated by `api_key_env`.
    pub scopes: Vec<FileScope>,
}

impl Default for AuthFactsConfig {
    fn default() -> Self {
        Self {
            signed_url_secret_env: DEFAULT_SIGNED_URL_SECRET_ENV.to_owned(),
            signed_url_ttl_secs: DEFAULT_SIGNED_URL_TTL_SECS,
            scopes: Vec::new(),
        }
    }
}

/// Default `[auth] signed_url_secret_env` (a NAME, never a value).
pub const DEFAULT_SIGNED_URL_SECRET_ENV: &str = "HONKBOX_SIGNED_URL_SECRET";
/// Default `[auth] signed_url_ttl_secs`.
pub const DEFAULT_SIGNED_URL_TTL_SECS: u64 = 300;

/// One `[[auth.scopes]]` entry: a key env-var NAME plus the scopes granted to
/// keys read from it. Both fields are validated/cleaned in the file stage;
/// the secret VALUE behind `api_key_env` is never stored here.
#[derive(Debug, Clone, PartialEq, Eq, serde::Deserialize)]
pub struct FileScope {
    /// NAME of the env var holding the key (trimmed, non-empty).
    #[serde(default)]
    pub api_key_env: String,
    /// Scopes granted to that key (trimmed, empty entries dropped).
    #[serde(default)]
    pub scopes: Vec<String>,
}

/// Validate a configured env-var NAME (trimmed, non-empty). The VALUE behind
/// it is read at request time and never stored. Pure.
pub(super) fn parse_env_name(raw: &str, key: &str, where_: &str) -> Result<String, String> {
    let name = raw.trim();
    if name.is_empty() {
        Err(format!("{where_}: {key} must name an env var"))
    } else {
        Ok(name.to_owned())
    }
}

/// Validate `[auth] api_key_env` (an unnameable key would fail every request).
pub(super) fn parse_api_key_env(raw: &str, where_: &str) -> Result<String, String> {
    parse_env_name(raw, "[auth] api_key_env", where_)
}

/// Validate + clean `[[auth.scopes]]`: each `api_key_env` is a trimmed,
/// non-empty NAME, scopes are trimmed with empties dropped, and entries are
/// de-duplicated by `api_key_env` (first declaration wins). Pure.
pub(super) fn parse_scopes(raw: &[FileScope], where_: &str) -> Result<Vec<FileScope>, String> {
    use super::util::clean_slugs;

    let mut out: Vec<FileScope> = Vec::new();
    for (index, scope) in raw.iter().enumerate() {
        let name = scope.api_key_env.trim();
        if name.is_empty() {
            return Err(format!(
                "{where_}: [[auth.scopes]] #{index} must name an env var"
            ));
        }
        if out.iter().any(|kept| kept.api_key_env == name) {
            continue;
        }
        out.push(FileScope {
            api_key_env: name.to_owned(),
            scopes: clean_slugs(scope.scopes.iter().map(String::as_str)),
        });
    }
    Ok(out)
}

/// Fail-closed bind check (REQ-7 acceptance): `auth = none` on a
/// non-loopback bind refuses to start unless the operator passed the
/// explicit acknowledgement flag. `host` is loopback iff `localhost`,
/// `127.0.0.0/8`, or `::1`. Pure (args) so tests stay thread-safe.
pub fn check_bind_auth(
    mode: AuthMode,
    host: &str,
    allow_unauthenticated_bind: bool,
) -> Result<(), String> {
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    // Refuse when unauthenticated AND exposed; any of bearer auth, a
    // loopback bind, or the explicit ack makes the start safe.
    if mode == AuthMode::Bearer || loopback || allow_unauthenticated_bind {
        return Ok(());
    }
    Err(format!(
        "refusing to bind {host}: [server] auth = none on a non-loopback \
         address exposes every route without a key; set [server] auth = \
         bearer with [auth] api_key_env, or pass \
         --allow-unauthenticated-bind to acknowledge"
    ))
}

/// Parse the `--host` serve flag into a bind `IpAddr`: `localhost` binds
/// the IPv4 loopback (matching the historical default); anything else must
/// be a literal IP (`::1` included).
pub fn parse_bind_host(host: &str) -> Result<std::net::IpAddr, String> {
    if host.eq_ignore_ascii_case("localhost") {
        return Ok(std::net::IpAddr::from([127, 0, 0, 1]));
    }
    host.parse::<std::net::IpAddr>()
        .map_err(|_| format!("invalid --host {host:?}: expected an IP or localhost"))
}

/// Resolve the REQ-7 auth knobs plus the signed-URL and scoped-key facts:
/// defaults → `[server] auth` + `[auth]` file keys. Missing keys keep the
/// defaults; invalid values are config errors. There is deliberately NO env
/// stage for these: the configured env vars hold VALUES at request time, not
/// config overrides. Pure (args) so tests stay thread-safe.
#[allow(clippy::too_many_arguments)] // one settings fn owns every REQ-7 auth knob
pub(super) fn auth_settings(
    auth: Option<&str>,
    api_key_env: Option<&str>,
    signed_url_secret_env: Option<&str>,
    signed_url_ttl_secs: Option<u64>,
    scopes: &[FileScope],
    jwt_secret_env: Option<&str>,
    jwt_jwks_url: Option<&str>,
    jwt_issuer: Option<&str>,
    jwt_audience: Option<&str>,
    jwt_clock_skew_secs: Option<u64>,
    where_: &str,
) -> Result<(AuthConfig, AuthFactsConfig), String> {
    let mode = auth.map_or(Ok(AuthMode::None), |raw| AuthMode::parse(raw, where_))?;
    let env = api_key_env.map_or(Ok(AuthConfig::default().api_key_env), |raw| {
        parse_api_key_env(raw, where_)
    })?;
    let secret_env = signed_url_secret_env.map_or_else(
        || Ok(AuthFactsConfig::default().signed_url_secret_env),
        |raw| parse_env_name(raw, "[auth] signed_url_secret_env", where_),
    )?;
    let facts = AuthFactsConfig {
        signed_url_secret_env: secret_env,
        signed_url_ttl_secs: signed_url_ttl_secs.unwrap_or(DEFAULT_SIGNED_URL_TTL_SECS),
        scopes: parse_scopes(scopes, where_)?,
    };
    // JWT arm: NAMES/URLs/expectations only — VALUES stay in env/JWKS at
    // request time. Unset pair = arm off (legacy env-key path unchanged).
    let jwt = JwtConfig {
        secret_env: jwt_secret_env
            .map(|raw| parse_env_name(raw, "[auth] jwt_secret_env", where_))
            .transpose()?,
        jwks_url: jwt_jwks_url
            .map(|raw| parse_http_url(raw, "[auth] jwt_jwks_url", where_))
            .transpose()?,
        issuer: jwt_issuer
            .map(|raw| raw.trim().to_owned())
            .filter(|s| !s.is_empty()),
        audience: jwt_audience
            .map(|raw| raw.trim().to_owned())
            .filter(|s| !s.is_empty()),
        clock_skew_secs: jwt_clock_skew_secs.unwrap_or(DEFAULT_JWT_CLOCK_SKEW_SECS),
    };
    Ok((
        AuthConfig {
            mode,
            api_key_env: env,
            jwt,
        },
        facts,
    ))
}

/// Validate a configured HTTP(S) URL (trimmed, non-empty, `http(s)://`).
/// Pure.
pub(super) fn parse_http_url(raw: &str, key: &str, where_: &str) -> Result<String, String> {
    let url = raw.trim();
    if url.starts_with("http://") || url.starts_with("https://") {
        Ok(url.to_owned())
    } else {
        Err(format!(
            "{where_}: invalid {key} value {raw:?} (expected an http(s) URL)"
        ))
    }
}
