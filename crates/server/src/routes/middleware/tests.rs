use salvo::http::Method;

use super::*;

#[test]
fn signed_exemption_parses_query_pairs_not_substrings() {
    assert!(!is_signed_content_request(&signed_get(
        "/v1/jobs/01J/content/out.png?junk=expires=0&junk2=sig=0"
    )));
    assert!(is_signed_content_request(&signed_get(
        "/v1/jobs/01J/content/out.png?expires=1&sig=deadbeef"
    )));
    // A bearer client may forward the optional scope (or a partial set);
    // that must not enter signed mode and reject an otherwise valid bearer.
    assert!(!is_signed_content_request(&signed_get(
        "/v1/jobs/01J/content/out.png?scope=read"
    )));
    assert!(!is_signed_content_request(&signed_get(
        "/v1/jobs/01J/content/out.png?expires=1"
    )));
}

/// The exemption is an exact route shape, never a substring: the two mounted
/// content routes keep it, and every other path (the docs catch-all, a wrong
/// segment count, traversal or percent-encoded segments) stays on the bearer
/// path.
#[test]
fn signed_exemption_matches_only_the_two_mounted_content_routes() {
    let query = "?expires=1&sig=deadbeef";
    for path in ["/v1/jobs/01J/content/out.png", "/v1/jobs/01J/bundle.zip"] {
        let uri = format!("{path}{query}");
        assert!(is_signed_content_request(&signed_get(&uri)), "{uri}");
    }
    for path in [
        // The defect: another route that merely contains `/content/`.
        "/v1/docs/guide/content/x",
        "/v1/docs/content/out.png",
        "/content/out.png",
        "/v1/jobs/01J/other.zip",
        // Wrong segment count.
        "/v1/jobs/01J/content",
        "/v1/jobs/01J/content/",
        "/v1/jobs/01J/content/out.png/extra",
        "/v1/jobs/01J/bundle.zip/extra",
        "/v1/jobs//content/out.png",
        // Traversal-looking and percent-encoded segments.
        "/v1/jobs/../content/out.png",
        "/v1/jobs/01J/content/..",
        "/v1/jobs/01J/content/.",
        "/v1/jobs/01J/content/%2e%2e",
        "/v1/jobs/01J/content/a%2Fb",
        "/v1/jobs/..%2fcontent/out.png",
    ] {
        let uri = format!("{path}{query}");
        assert!(!is_signed_content_request(&signed_get(&uri)), "{uri}");
    }
}

/// Both mandatory params must be present and non-empty on a real content
/// route; a partial or substring-shaped pair stays on the bearer path.
#[test]
fn signed_exemption_requires_both_params_non_empty() {
    for query in [
        "",
        "expires=1",
        "sig=deadbeef",
        "expires=&sig=deadbeef",
        "expires=1&sig=",
        "scope=read",
        "junk=expires=0&junk2=sig=0",
    ] {
        let uri = format!("/v1/jobs/01J/content/out.png?{query}");
        assert!(!is_signed_content_request(&signed_get(&uri)), "{uri}");
    }
}
#[test]
fn minting_a_read_credential_requires_read_scope() {
    assert!(mints_read_credential(&Method::POST, "/v1/content-urls"));
    assert!(!mints_read_credential(&Method::GET, "/v1/content-urls"));
    assert!(!mints_read_credential(&Method::POST, "/v1/jobs"));
}

/// Destructive model verbs are admin-gated: a read/write consumer key must
/// never delete a model or unload a resident one, on either surface.
#[test]
fn destructive_model_verbs_require_admin() {
    assert_eq!(required_scope(&Method::GET, "/v1/models"), "read");
    assert_eq!(
        required_scope(&Method::DELETE, "/v1/models/llm:x.gguf"),
        "admin"
    );
    assert_eq!(
        required_scope(&Method::POST, "/v1/models/llm:x.gguf/unload"),
        "admin"
    );
    assert_eq!(required_scope(&Method::POST, "/api/models/unload"), "admin");
    assert_eq!(required_scope(&Method::POST, "/v1/chat"), "write");
}

/// App lifecycle and provenance refresh are admin verbs: a read/write key
/// must never start, stop, or refresh.
#[test]
fn app_lifecycle_and_provenance_refresh_require_admin() {
    for path in [
        "/v1/apps/comfyui/start",
        "/v1/apps/llama/stop",
        "/comfyui/start",
        "/v1/catalog/provenance/refresh",
    ] {
        assert_eq!(required_scope(&Method::POST, path), "admin", "{path}");
    }
    // The plain app read stays a read; an unrelated app write stays a write.
    assert_eq!(required_scope(&Method::GET, "/v1/apps/comfyui"), "read");
    assert_eq!(required_scope(&Method::POST, "/v1/apps"), "write");
}

/// The JWT arm enforces the same admin scope. The deleted handler re-check
/// only knew env-key bearers, so a JWT admin could never pass it.
#[tokio::test]
async fn jwt_admin_scope_passes_app_lifecycle_and_provenance_refresh() {
    let name = "HONKBOX_TEST_JWT_MW_ADMIN_ROUTES";
    set_env_var(name, Some("topsekrit"));
    let jwt = hs_config(name, None, None);
    let token = |scope: &str| {
        mint_hs256(
            "topsekrit",
            &serde_json::json!({"exp": epoch_now() + 3600, "scope": scope}),
        )
    };
    let admin = token("admin");
    let rw = token("read write");
    for path in [
        "/v1/apps/comfyui/start",
        "/v1/apps/llama/stop",
        "/comfyui/start",
        "/v1/catalog/provenance/refresh",
    ] {
        assert_eq!(
            jwt_verdict(Some(&admin), &jwt, &Method::POST, path).await,
            JwtVerdict::Pass,
            "{path}"
        );
        assert_eq!(
            jwt_verdict(Some(&rw), &jwt, &Method::POST, path).await,
            JwtVerdict::Forbidden("admin"),
            "{path}"
        );
    }
    set_env_var(name, None);
}
/// HS256 helper: config pinning `secret_env` to a per-test env NAME
/// (parallel-safe: `ENV_OVERRIDES` is keyed by name) plus optional
/// `iss`/`aud` pins.
fn hs_config(name: &str, issuer: Option<&str>, audience: Option<&str>) -> crate::config::JwtConfig {
    crate::config::JwtConfig {
        secret_env: Some(name.to_owned()),
        jwks_url: None,
        issuer: issuer.map(str::to_owned),
        audience: audience.map(str::to_owned),
        clock_skew_secs: 60,
    }
}

fn epoch_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock")
        .as_secs()
}

/// Mint an HS256 token with `jsonwebtoken::encode` (already a server
/// dependency — no new dev-deps). Claims ride a JSON value because
/// `JwtClaims` is decode-only.
fn mint_hs256(secret: &str, claims: &serde_json::Value) -> String {
    jsonwebtoken::encode(
        &jsonwebtoken::Header::default(),
        &claims,
        &jsonwebtoken::EncodingKey::from_secret(secret.as_bytes()),
    )
    .expect("mint")
}

#[test]
fn hs256_valid_token_passes() {
    let name = "HONKBOX_TEST_JWT_MW_VALID";
    set_env_var(name, Some("topsekrit"));
    let jwt = hs_config(name, Some("honkbox"), Some("api"));
    let token = mint_hs256(
        "topsekrit",
        &serde_json::json!({"iss": "honkbox", "aud": "api", "exp": epoch_now() + 3600}),
    );
    assert!(verify_hs256(&token, &jwt, &jwt_validation(&jwt)).is_some());
    set_env_var(name, None);
}

#[test]
fn hs256_bad_signature_expired_wrong_aud_and_missing_secret_reject() {
    let name = "HONKBOX_TEST_JWT_MW_REJECT";
    set_env_var(name, Some("topsekrit"));
    let jwt = hs_config(name, Some("honkbox"), Some("api"));
    let validation = jwt_validation(&jwt);
    let good = mint_hs256(
        "topsekrit",
        &serde_json::json!({"iss": "honkbox", "aud": "api", "exp": epoch_now() + 3600}),
    );
    // Bad signature: same shape, wrong key.
    let forged = mint_hs256(
        "wrongkey",
        &serde_json::json!({"iss": "honkbox", "aud": "api", "exp": epoch_now() + 3600}),
    );
    assert!(verify_hs256(&forged, &jwt, &validation).is_none());
    // Tampered body: flip the last signature char.
    let mut tampered = good.clone();
    let last = tampered.pop().expect("token");
    tampered.push(if last == 'A' { 'B' } else { 'A' });
    assert!(verify_hs256(&tampered, &jwt, &validation).is_none());
    // Expired beyond leeway.
    let stale = mint_hs256(
        "topsekrit",
        &serde_json::json!({"iss": "honkbox", "aud": "api", "exp": epoch_now() - 3600}),
    );
    assert!(verify_hs256(&stale, &jwt, &validation).is_none());
    // Wrong audience.
    let alien = mint_hs256(
        "topsekrit",
        &serde_json::json!({"iss": "honkbox", "aud": "someone-else", "exp": epoch_now() + 3600}),
    );
    assert!(verify_hs256(&alien, &jwt, &validation).is_none());
    // Garbage is not a token.
    assert!(verify_hs256("not.a.token", &jwt, &validation).is_none());
    // Missing secret material is a quiet miss (the RS256 arm runs next).
    set_env_var(name, None);
    assert!(verify_hs256(&good, &jwt, &validation).is_none());
}

#[test]
fn jwt_validation_pins_issuer_audience_and_leeway() {
    let jwt = hs_config("HONKBOX_TEST_JWT_MW_UNUSED", Some("honkbox"), Some("api"));
    let validation = jwt_validation(&jwt);
    assert_eq!(validation.leeway, 60);
    assert!(
        validation
            .iss
            .as_ref()
            .is_some_and(|iss| iss.contains("honkbox"))
    );
    assert!(
        validation
            .aud
            .as_ref()
            .is_some_and(|aud| aud.contains("api"))
    );
    let open = crate::config::JwtConfig::default();
    let validation = jwt_validation(&open);
    assert!(validation.iss.is_none(), "unset issuer is unchecked");
    assert!(validation.aud.is_none(), "unset audience is unchecked");
}

#[test]
fn jwt_scope_grants_covers_scope_and_scp_forms() {
    let claims = |body: serde_json::Value| -> JwtClaims {
        serde_json::from_value(body).expect("claims decode")
    };
    // No restriction stated: allow (the legacy-key path).
    assert!(jwt_scope_grants(&claims(serde_json::json!({})), "read"));
    assert!(jwt_scope_grants(
        &claims(serde_json::json!({"scope": ""})),
        "read"
    ));
    // `scope` is space-delimited (OAuth2 convention).
    let scoped = claims(serde_json::json!({"scope": "read write"}));
    assert!(jwt_scope_grants(&scoped, "read"));
    assert!(jwt_scope_grants(&scoped, "write"));
    assert!(!jwt_scope_grants(&scoped, "admin"));
    // `scp` as a space-delimited string.
    let scp_str = claims(serde_json::json!({"scp": "read write"}));
    assert!(jwt_scope_grants(&scp_str, "write"));
    assert!(!jwt_scope_grants(&scp_str, "admin"));
    // `scp` as an array; non-strings are ignored, never granted.
    let scp_arr = claims(serde_json::json!({"scp": ["read", 42, "write"]}));
    assert!(jwt_scope_grants(&scp_arr, "read"));
    assert!(!jwt_scope_grants(&scp_arr, "admin"));
    // A token carrying either claim names the required family or fails.
    let both = claims(serde_json::json!({"scope": "read", "scp": ["write"]}));
    assert!(jwt_scope_grants(&both, "write"));
    assert!(!jwt_scope_grants(&both, "admin"));
}

#[test]
fn jwt_arm_enabled_only_with_material() {
    assert!(!crate::config::JwtConfig::default().enabled());
    assert!(hs_config("HONKBOX_TEST_JWT_MW_ENABLE", None, None).enabled());
    let jwks_only = crate::config::JwtConfig {
        jwks_url: Some("https://issuer.example.com/.well-known/jwks.json".to_owned()),
        ..crate::config::JwtConfig::default()
    };
    assert!(jwks_only.enabled());
}

/// A GET request for `uri`, exactly as the bearer hoop sees it.
fn signed_get(uri: &str) -> Request {
    let mut req = Request::new();
    *req.method_mut() = Method::GET;
    *req.uri_mut() = uri.parse().expect("uri");
    req
}
