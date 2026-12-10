use super::*;

#[test]
fn discovery_cap_defaults_and_rejects_zero() {
    assert_eq!(
        resolve_discovery_cap(None).expect("default"),
        DEFAULT_DISCOVERY_CAP
    );
    assert_eq!(resolve_discovery_cap(Some(7)).expect("override"), 7);
    assert_eq!(
        resolve_discovery_cap(Some(0)).unwrap_err(),
        "[mesh] discovery_cap must be at least 1"
    );
}

/// The const tables are exactly what the ticket pins: the request
/// allowlist, the response allowlist, and the hop-by-hop set.
#[test]
fn header_tables_pin_exact_sets() {
    assert_eq!(
        FORWARDED_REQUEST_HEADERS,
        ["accept"],
        "request allowlist is exactly {{accept}}; accept-encoding is excluded (no reqwest decoder), user-agent/x-request-id are rewritten, not forwarded"
    );
    assert_eq!(
        FORWARDED_RESPONSE_HEADERS,
        ["content-type"],
        "response allowlist is exactly {{content-type}}; x-request-id echoes stripped, retry-after mapped not relayed"
    );
    assert_eq!(
        HOP_BY_HOP_HEADERS,
        [
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "proxy-connection",
            "te",
            "trailer",
            "transfer-encoding",
            "upgrade",
        ],
        "hop-by-hop set per RFC 7230 §6.1 + proxy-*"
    );
    assert_eq!(
        STRIPPED_CREDENTIAL_HEADERS,
        ["authorization", "cookie", "x-api-key", "x-forwarded-for"],
    );
}

/// No allowlist entry may ever collide with a hop-by-hop header (they are
/// stripped in BOTH directions; an overlap would be a contract bug).
#[test]
fn allowlists_never_overlap_hop_by_hop() {
    for name in FORWARDED_REQUEST_HEADERS
        .iter()
        .chain(FORWARDED_RESPONSE_HEADERS.iter())
    {
        assert!(
            !HOP_BY_HOP_HEADERS.contains(name),
            "allowlist entry {name} collides with the hop-by-hop set"
        );
    }
    // Credential headers are never forwarded either.
    for name in STRIPPED_CREDENTIAL_HEADERS {
        assert!(!FORWARDED_REQUEST_HEADERS.contains(name));
        assert!(!FORWARDED_RESPONSE_HEADERS.contains(name));
    }
}

/// Pure builder: only allowlisted + rewritten headers survive.
#[test]
fn build_request_headers_strips_everything_else() {
    let mut inbound = HeaderMap::new();
    inbound.insert("accept", HeaderValue::from_static("text/event-stream"));
    inbound.insert("accept-encoding", HeaderValue::from_static("gzip"));
    inbound.insert(
        "authorization",
        HeaderValue::from_static("Bearer client-secret"),
    );
    inbound.insert("cookie", HeaderValue::from_static("session=steal"));
    inbound.insert("x-api-key", HeaderValue::from_static("sk-steal"));
    inbound.insert("x-forwarded-for", HeaderValue::from_static("10.9.8.7"));
    inbound.insert("x-honkbox-internal", HeaderValue::from_static("nope"));
    inbound.insert("x-request-id", HeaderValue::from_static("client-id"));
    inbound.insert("connection", HeaderValue::from_static("keep-alive"));

    let out = build_request_headers(&inbound, "fresh-id");
    assert_eq!(out.get("accept").unwrap(), "text/event-stream");
    assert!(
        out.get("accept-encoding").is_none(),
        "accept-encoding is never forwarded: reqwest here cannot decode a compressed body"
    );
    assert_eq!(
        out.get("user-agent").unwrap(),
        concat!("honkbox/", env!("CARGO_PKG_VERSION")),
        "user-agent rewritten"
    );
    assert_eq!(out.get("x-request-id").unwrap(), "fresh-id", "regenerated");
    for name in [
        "accept-encoding",
        "authorization",
        "cookie",
        "x-api-key",
        "x-forwarded-for",
        "x-honkbox-internal",
        "connection",
    ] {
        assert!(
            out.get(name).is_none(),
            "credential/forbidden header {name} must never reach the outbound request"
        );
    }
}

/// An empty inbound request still yields the rewritten identity headers.
#[test]
fn build_request_headers_minimal() {
    let out = build_request_headers(&HeaderMap::new(), "id-1");
    assert_eq!(out.len(), 2);
    assert_eq!(out.get("x-request-id").unwrap(), "id-1");
    assert!(out.get("user-agent").is_some());
}

/// Response filter: only content-type survives; x-request-id echoes and
/// retry-after (mapped elsewhere) are not relayed.
#[test]
fn filter_response_headers_allowlist_only() {
    let mut upstream = HeaderMap::new();
    upstream.insert(
        "content-type",
        HeaderValue::from_static("text/event-stream"),
    );
    upstream.insert("x-request-id", HeaderValue::from_static("upstream-echo"));
    upstream.insert("retry-after", HeaderValue::from_static("7"));
    upstream.insert("set-cookie", HeaderValue::from_static("a=b"));
    upstream.insert("transfer-encoding", HeaderValue::from_static("chunked"));
    upstream.insert("server", HeaderValue::from_static("mesh"));

    let out = filter_response_headers(&upstream);
    assert_eq!(out.len(), 1);
    assert_eq!(out.get("content-type").unwrap(), "text/event-stream");
}

/// `retry-after` parses as delta-seconds only; absent/invalid → None.
#[test]
fn retry_after_mapped_not_relayed() {
    let mut headers = HeaderMap::new();
    assert_eq!(parse_retry_after(&headers), None);
    headers.insert("retry-after", HeaderValue::from_static("12"));
    assert_eq!(parse_retry_after(&headers), Some(Duration::from_secs(12)));
    headers.insert("retry-after", HeaderValue::from_static("soon"));
    assert_eq!(parse_retry_after(&headers), None);
    headers.insert("retry-after", HeaderValue::from_static(" 30 "));
    assert_eq!(parse_retry_after(&headers), Some(Duration::from_secs(30)));
}

/// Config resolve: loud errors for typos, enabled-without-upstreams, and
/// duplicate labels; disabled-with-upstreams is allowed with a warning.
#[test]
fn mesh_config_resolution_rules() {
    let upstream = |name: &str, url: &str| FileMeshUpstream {
        name: Some(name.to_owned()),
        base_url: Some(url.to_owned()),
        bearer_token: Some("secret".to_owned()),
    };
    let mesh = FileMesh {
        enabled: Some(true),
        upstreams: Some(vec![upstream("peer-a", "http://10.0.0.9:8080")]),
        max_response_bytes: None,
        discovery_ttl_secs: Some(DEFAULT_DISCOVERY_TTL_SECS),
        discovery_cap: Some(DEFAULT_DISCOVERY_CAP),
    };
    let resolved = MeshConfig::resolve(&mesh).unwrap();
    assert!(resolved.enabled);
    assert_eq!(resolved.upstreams.len(), 1);
    assert_eq!(
        resolved.max_response_bytes, DEFAULT_MAX_RESPONSE_BYTES,
        "absent cap keeps the default"
    );

    // Default is OFF.
    let off = MeshConfig::resolve(&FileMesh::default()).unwrap();
    assert!(!off.enabled);
    assert_eq!(off.upstreams.len(), 0);

    // enabled + zero upstreams is a config error.
    let empty = FileMesh {
        enabled: Some(true),
        upstreams: None,
        max_response_bytes: None,
        discovery_ttl_secs: Some(DEFAULT_DISCOVERY_TTL_SECS),
        discovery_cap: Some(DEFAULT_DISCOVERY_CAP),
    };
    assert!(MeshConfig::resolve(&empty).is_err());

    // Duplicate labels are a config error.
    let dup = FileMesh {
        enabled: Some(true),
        upstreams: Some(vec![
            upstream("a", "http://a:1"),
            upstream("a", "http://a:2"),
        ]),
        max_response_bytes: None,
        discovery_ttl_secs: Some(DEFAULT_DISCOVERY_TTL_SECS),
        discovery_cap: Some(DEFAULT_DISCOVERY_CAP),
    };
    assert!(MeshConfig::resolve(&dup).is_err());

    // Bad scheme / unparseable URL is a config error.
    for bad_url in ["ftp://a:1", "not a url", ""] {
        let bad = FileMesh {
            enabled: Some(true),
            upstreams: Some(vec![upstream("a", bad_url)]),
            max_response_bytes: None,
            discovery_ttl_secs: Some(DEFAULT_DISCOVERY_TTL_SECS),
            discovery_cap: Some(DEFAULT_DISCOVERY_CAP),
        };
        assert!(MeshConfig::resolve(&bad).is_err(), "url {bad_url:?}");
    }

    // Upstreams while disabled is allowed (warn + keep off).
    let disabled = FileMesh {
        enabled: Some(false),
        upstreams: Some(vec![upstream("peer-a", "http://10.0.0.9:8080")]),
        max_response_bytes: None,
        discovery_ttl_secs: Some(DEFAULT_DISCOVERY_TTL_SECS),
        discovery_cap: Some(DEFAULT_DISCOVERY_CAP),
    };
    let cfg = MeshConfig::resolve(&disabled).unwrap();
    assert!(!cfg.enabled);
    assert_eq!(cfg.upstreams.len(), 1);
}

/// Both config Debug layers hide the literal bearer token: the file stage
/// (`FileMesh`, whose Debug is derived) and the resolved `MeshConfig` read by
/// `LoadedConfig`'s derived Debug.
#[test]
fn debug_redacts_bearer_token_at_file_and_resolved_stages() {
    const SENTINEL: &str = "SENTINEL-bearer-6f3a91ce-2d47-4b8e-9a11-77c0f5d2e4b6";
    let file = FileMesh {
        enabled: Some(true),
        upstreams: Some(vec![FileMeshUpstream {
            name: Some("peer".to_owned()),
            base_url: Some("https://peer.internal:9000".to_owned()),
            bearer_token: Some(SENTINEL.to_owned()),
        }]),
        max_response_bytes: None,
        discovery_ttl_secs: Some(DEFAULT_DISCOVERY_TTL_SECS),
        discovery_cap: Some(DEFAULT_DISCOVERY_CAP),
    };

    let file_debug = format!("{file:?}");
    assert!(
        !file_debug.contains(SENTINEL),
        "file stage leaked the token"
    );
    assert!(
        file_debug.contains("<redacted>"),
        "file stage lost redaction"
    );

    let resolved = MeshConfig::resolve(&file).unwrap();
    let rendered = format!("{resolved:?}");
    assert!(
        !rendered.contains(SENTINEL),
        "resolved config leaked the token"
    );
    assert!(
        rendered.contains("<redacted>"),
        "resolved config lost redaction"
    );
}

/// URL userinfo (`user:pass@host`) is secret material under the same rule as
/// the bearer token: it must not survive into a resolve error message (which
/// echoes the raw operator string) or into the resolved upstream's `Debug`.
#[test]
fn debug_and_resolve_errors_redact_base_url_userinfo() {
    const USER: &str = "SENTINEL-user-1c4d8a02";
    const PASS: &str = "SENTINEL-pass-9be20f57";

    // Parse failure echoes the raw string: credentials must be masked.
    let bad = FileMesh {
        enabled: Some(true),
        upstreams: Some(vec![FileMeshUpstream {
            name: Some("a".to_owned()),
            base_url: Some(format!("https://{USER}:{PASS}@bad host.example")),
            bearer_token: None,
        }]),
        max_response_bytes: None,
        discovery_ttl_secs: Some(DEFAULT_DISCOVERY_TTL_SECS),
        discovery_cap: Some(DEFAULT_DISCOVERY_CAP),
    };
    let err = MeshConfig::resolve(&bad).unwrap_err();
    assert!(
        !err.contains(USER) && !err.contains(PASS),
        "resolve error leaked userinfo: {err}"
    );

    // Parseable userinfo upstream: the resolved Debug must mask it too.
    let file = FileMesh {
        enabled: Some(true),
        upstreams: Some(vec![FileMeshUpstream {
            name: Some("a".to_owned()),
            base_url: Some(format!("https://{USER}:{PASS}@peer.internal:9000")),
            bearer_token: None,
        }]),
        max_response_bytes: None,
        discovery_ttl_secs: Some(DEFAULT_DISCOVERY_TTL_SECS),
        discovery_cap: Some(DEFAULT_DISCOVERY_CAP),
    };
    let resolved = MeshConfig::resolve(&file).expect("userinfo url resolves");
    let rendered = format!("{resolved:?}");
    assert!(
        !rendered.contains(USER) && !rendered.contains(PASS),
        "resolved Debug leaked userinfo: {rendered}"
    );
    // The field itself keeps its value (only display sinks are redacted).
    assert_eq!(resolved.upstreams[0].base_url.username(), USER);
    // The file-stage Debug must mask userinfo too (same rule as resolved).
    let file_debug = format!("{file:?}");
    assert!(
        !file_debug.contains(USER) && !file_debug.contains(PASS),
        "file Debug leaked userinfo: {file_debug}"
    );
}

/// One configured provider for the policy tests. Names are the scope /
/// group declaration, so no new config field is needed.
fn peer(name: &str) -> MeshUpstream {
    MeshUpstream {
        name: name.to_owned(),
        base_url: Url::parse("http://peer.example").expect("valid base"),
        bearer_token: None,
    }
}

fn hints(scope: MeshScope, group: Option<&str>) -> RerouteHints {
    RerouteHints {
        scope,
        group: group.map(str::to_owned),
        targets: Vec::new(),
        exclude: Vec::new(),
    }
}

#[test]
fn scope_markers_are_sticky_and_unknown_is_named() {
    assert_eq!(
        parse_scope(None, "/v1/chat", None).unwrap(),
        MeshScope::Public
    );
    assert_eq!(
        parse_scope(Some(&HeaderValue::from_static("private")), "/v1/chat", None).unwrap(),
        MeshScope::Private
    );
    assert_eq!(
        parse_scope(None, "/private/v1/chat", None).unwrap(),
        MeshScope::Private
    );
    assert_eq!(
        parse_scope(None, "/v1/chat", Some("chat@private")).unwrap(),
        MeshScope::Private
    );
    // A public header cannot widen a request that carries a private marker.
    assert_eq!(
        parse_scope(
            Some(&HeaderValue::from_static("public")),
            "/private/v1/chat",
            Some("chat@private")
        )
        .unwrap(),
        MeshScope::Private
    );
    let bad = parse_scope(Some(&HeaderValue::from_static("bogus")), "/v1/chat", None).unwrap_err();
    assert_eq!(bad.code(), "mesh_invalid_scope");
    assert_eq!(bad.response_status(), StatusCode::BAD_REQUEST);
}

#[test]
fn provider_name_lists_are_strict_without_echoing_values() {
    assert_eq!(
        parse_name_list(None, MESH_TARGET_HEADER).unwrap(),
        Vec::<String>::new()
    );
    assert_eq!(
        parse_name_list(
            Some(&HeaderValue::from_static(" chat@one , peer-two ")),
            MESH_TARGET_HEADER
        )
        .unwrap(),
        ["chat@one", "peer-two"]
    );
    for raw in ["a,,b", "a b", "", "http://x", ",a"] {
        let err = parse_name_list(
            Some(&HeaderValue::from_str(raw).unwrap()),
            MESH_TARGET_HEADER,
        )
        .unwrap_err();
        assert_eq!(err.code(), "mesh_invalid_target", "raw {raw:?}");
        assert_eq!(err.response_status(), StatusCode::BAD_REQUEST);
        if !raw.is_empty() {
            assert!(!err.to_string().contains(raw), "raw value never echoed");
        }
    }
    let err =
        parse_name_list(Some(&HeaderValue::from_static("a,,b")), MESH_EXCLUDE_HEADER).unwrap_err();
    assert_eq!(err.code(), "mesh_invalid_exclude");
}

#[test]
fn scope_and_group_derived_from_existing_config_labels() {
    assert!(upstream_is_private(&peer("chat@private")));
    assert!(upstream_is_private(&peer("chat@private-2")));
    assert!(upstream_is_private(&peer("private:chat")));
    assert!(!upstream_is_private(&peer("chat@peer-a")));
    let mut path_private = peer("peer");
    path_private.base_url = Url::parse("http://peer.example/private/v1").unwrap();
    assert!(upstream_is_private(&path_private));
    assert_eq!(upstream_group(&peer("chat@peer-a")), "chat");
    assert_eq!(model_group("chat@private"), "chat");
    assert!(model_is_private("chat@private"));
    assert!(!model_is_private("chat@peer-a"));
}

#[test]
fn selection_orders_groups_filters_scope_and_caps_budget() {
    let upstreams = vec![
        peer("other@public-a"),
        peer("chat@public-b"),
        peer("chat@private"),
    ];
    let public = hints(MeshScope::Public, Some("chat"));
    let plan = select_upstreams(&upstreams, &public, |_| false, 2).unwrap();
    assert_eq!(
        plan.iter().map(|u| u.name.as_str()).collect::<Vec<_>>(),
        ["chat@public-b", "other@public-a"],
        "matching model group first, config order within a group"
    );
    assert!(plan.len() <= 2, "budget is a hard cap");

    let private = hints(MeshScope::Private, None);
    let plan = select_upstreams(&upstreams, &private, |_| false, DEFAULT_ATTEMPT_BUDGET).unwrap();
    assert_eq!(plan.len(), 1);
    assert_eq!(plan[0].name, "chat@private");
    assert!(plan.iter().all(|u| upstream_is_private(u)));

    let mut excluded = hints(MeshScope::Public, None);
    excluded.exclude.push("chat@public-b".to_owned());
    let plan = select_upstreams(&upstreams, &excluded, |_| false, 4).unwrap();
    assert_eq!(plan.len(), 1, "excluded provider never selected");
    assert_eq!(plan[0].name, "other@public-a");

    let cooling = |name: &str| name == "chat@private";
    let err = select_upstreams(&upstreams, &private, cooling, 3).unwrap_err();
    assert_eq!(err.code(), "mesh_private_scope_blocked");
    assert_eq!(err.response_status(), StatusCode::BAD_GATEWAY);
}

#[test]
fn pinned_targets_fail_closed_on_conflict_or_cooldown() {
    let upstreams = vec![peer("chat@public-a"), peer("chat@private")];
    let mut pinned = hints(MeshScope::Public, Some("chat"));
    pinned.targets.push("ghost".to_owned());
    let err = select_upstreams(&upstreams, &pinned, |_| false, 3).unwrap_err();
    assert_eq!(err.code(), "mesh_target_conflict");
    assert_eq!(err.response_status(), StatusCode::CONFLICT);

    pinned.targets = vec!["chat@public-a".to_owned()];
    pinned.exclude = vec!["chat@public-a".to_owned()];
    assert_eq!(
        select_upstreams(&upstreams, &pinned, |_| false, 3)
            .unwrap_err()
            .code(),
        "mesh_target_conflict"
    );

    pinned.exclude.clear();
    pinned.targets.push("chat@public-a".to_owned());
    assert_eq!(
        select_upstreams(&upstreams, &pinned, |_| false, 3)
            .unwrap_err()
            .code(),
        "mesh_target_conflict"
    );

    pinned.targets.pop();
    let cooling = |name: &str| name == "chat@public-a";
    let err = select_upstreams(&upstreams, &pinned, cooling, 3).unwrap_err();
    assert_eq!(err.code(), "mesh_target_unavailable");
    assert_eq!(err.response_status(), StatusCode::BAD_GATEWAY);

    let plan = select_upstreams(&upstreams, &pinned, |_| false, 1).unwrap();
    assert_eq!(plan.len(), 1, "pins keep declaration order");
    assert_eq!(plan[0].name, "chat@public-a");
}

#[test]
fn cooldown_is_clock_injected_bounded_and_clearable() {
    let now = Instant::now();
    let cooldowns = Cooldowns::new();
    assert!(!cooldowns.is_cooling("peer", now));
    cooldowns.record_failure("peer", Duration::from_secs(5), now);
    assert!(cooldowns.is_cooling("peer", now));
    assert!(cooldowns.is_cooling("peer", now + Duration::from_secs(4)));
    assert!(!cooldowns.is_cooling("peer", now + Duration::from_secs(6)));
    cooldowns.clear("peer");
    assert!(!cooldowns.is_cooling("peer", now));
    // Even an absurd config ttl cannot pin a provider for long.
    cooldowns.record_failure("peer", Duration::from_secs(u64::MAX), now);
    assert!(!cooldowns.is_cooling("peer", now + Duration::from_secs(3601)));
}

#[test]
fn metric_labels_are_a_closed_bounded_set() {
    let kinds = [
        MeshMetricKind::Selected,
        MeshMetricKind::Retry,
        MeshMetricKind::Cooldown,
        MeshMetricKind::Rejected,
        MeshMetricKind::PrivateBlocked,
        MeshMetricKind::Exhausted,
    ];
    for (index, kind) in kinds.into_iter().enumerate() {
        assert_eq!(kind.label(), MESH_METRIC_KINDS[index]);
    }
    let before = mesh_metric_count(MeshMetricKind::Selected);
    record_mesh_metric(MeshMetricKind::Selected);
    assert_eq!(mesh_metric_count(MeshMetricKind::Selected), before + 1);
}
