use super::*;

#[test]
fn roundtrip_tamper_and_expiry() {
    let secret = b"test-secret";
    let job = "01J00000000000000000000000";
    let query = signed_query(secret, job, "out.png", 4_102_444_800, READ_SCOPE);
    let mut parts = query.split('&');
    let expires = parts.next().unwrap().trim_start_matches("expires=");
    let sig = parts.next().unwrap().trim_start_matches("sig=");
    let scope = parts.next().unwrap().trim_start_matches("scope=");
    let parsed = SignedQuery {
        expires: Some(expires.to_owned()),
        sig: Some(sig.to_owned()),
        scope: Some(scope.to_owned()),
    };
    assert!(verify_query(secret, job, "out.png", &parsed));
    // A URL for another job or another name must not authorize this one.
    assert!(!verify_query(
        secret,
        "01J00000000000000000000001",
        "out.png",
        &parsed
    ));
    assert!(!verify_query(secret, job, "other.png", &parsed));
    // An already-elapsed expiry is rejected even with a valid signature.
    let expired_query = SignedQuery {
        expires: Some("1".to_owned()),
        ..parsed
    };
    assert!(!verify_query(secret, job, "out.png", &expired_query));
    assert!(!verify_query(
        secret,
        job,
        "out.png",
        &SignedQuery::default()
    ));
}

#[test]
fn presence_requires_both_mandatory_params() {
    let query = |expires: Option<&str>, sig: Option<&str>, scope: Option<&str>| SignedQuery {
        expires: expires.map(str::to_owned),
        sig: sig.map(str::to_owned),
        scope: scope.map(str::to_owned),
    };
    // `scope` alone is forwarded by bearer clients: never signed mode.
    assert!(!query(None, None, Some(READ_SCOPE)).is_present());
    assert!(!query(Some("4102444800"), None, None).is_present());
    assert!(!query(Some(""), Some("aa"), None).is_present());
    assert!(query(Some("4102444800"), Some("aa"), None).is_present());
}
