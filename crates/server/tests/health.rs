//! `/health` contract: 200 + `"{"status":"ok"}` JSON by default, a
//! literal `OK` body for text/plain-preferring probes (REQ-2).

// No lib target on this binary crate, so include the routes module directly.
#[allow(dead_code)]
#[path = "../src/admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "../src/artifacts.rs"]
mod artifacts;
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/container.rs"]
mod container;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/formats.rs"]
mod formats;
#[path = "../src/job_journal.rs"]
mod job_journal;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/jobs_registry.rs"]
mod jobs_registry;
#[path = "../src/metrics.rs"]
mod metrics;
#[allow(dead_code)]
#[path = "../src/ora.rs"]
mod ora;
#[allow(dead_code)]
#[path = "../src/raster.rs"]
mod raster;
#[path = "../src/routes.rs"]
mod routes;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

#[allow(dead_code)]
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[allow(dead_code)]
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/salvo_version.rs"]
mod salvo_version;

#[path = "support/listener.rs"]
mod listener;

// Included only so `routes.rs`'s `crate::swap` paths resolve in this test
// binary; the swap module itself is not exercised here.
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;

use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use routes::{AppConfig, AuthConfig};
use std::sync::{Arc, RwLock};

fn test_app() -> AppConfig {
    AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(ModelCatalog {
            object: "list".to_owned(),
            data: Vec::new(),
        }))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
        llm_model: None,
        stt_model: None,
        tts_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: std::sync::Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: std::time::Duration::from_hours(24),
        data_dir: None,
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            None.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: std::sync::Arc::new(
            downloads::DownloadManager::new(None).expect("download manager"),
        ),
    }
}

/// GET `/health` with the given `Accept` value (`None` = no header);
/// returns (status, content-type, body).
async fn health_with_accept(accept: Option<&str>) -> (StatusCode, String, String) {
    let server = TestServer::start(salvo_app::router(&Arc::new(test_app()))).await;
    let mut request = TestServer::client().get(server.url("/health"));
    if let Some(accept) = accept {
        request = request.header("accept", accept);
    }
    let response = server.request(request).await;
    let content_type = response
        .headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let status = response.status;
    let body = response.text();
    server.shutdown().await;
    (status, content_type, body)
}

/// A missing asset-like path under the (unbuilt) docs tree 404s with a hint
/// naming the docs build command instead of answering 200 with the fallback
/// page; extension-less SPA deep routes still get the 200 fallback.
/// The exact `/api-docs` and `/api-docs/index.html` URLs redirect (see
/// `api_docs_index_redirects_to_openapi`), so a sibling path is probed.
#[tokio::test]
async fn ui_fallback_404s_asset_paths_keeps_spa_routes() {
    // Hermetic empty web-dist in dev-disk mode: the embedded bundle is
    // compile-time and may legitimately contain an `api-docs/` build, which
    // would make the missing-asset assertion environment-dependent.
    let base = std::env::temp_dir().join(format!("honkbox-k2-noassets-{}", std::process::id()));
    std::fs::create_dir_all(&base).expect("create empty web-dist fixture");
    let mut config = test_app();
    config.dev = true;
    config.web_dist_dir = base.clone();
    let server = TestServer::start(salvo_app::router(&Arc::new(config))).await;
    let client = TestServer::client();

    let response = server
        .request(client.get(server.url("/api-docs/types/Version.html")))
        .await;
    assert_eq!(response.status, StatusCode::NOT_FOUND);
    assert!(
        response.text().contains("bun run docs:api"),
        "{}",
        response.text()
    );

    let status = server
        .request(client.get(server.url("/some/ui/page")))
        .await
        .status;
    assert_eq!(status, StatusCode::OK);
    let status = server.request(client.get(server.url("/"))).await.status;
    assert_eq!(status, StatusCode::OK);

    server.shutdown().await;
    std::fs::remove_dir_all(&base).expect("clean web-dist fixture");
}

/// While the typedoc build is absent, the advertised
/// `/api-docs/index.html` discovery link (Link headers, UI shell, docs
/// guide) and bare `/api-docs` permanently redirect to the `OpenAPI`
/// contract instead of falling through to the SPA fallback page.
#[tokio::test]
async fn api_docs_index_redirects_to_openapi() {
    // Hermetic empty web-dist in dev-disk mode: the embedded bundle is
    // compile-time and may legitimately contain an `api-docs/` build, which
    // would make the release-shaped assertion environment-dependent.
    let base = std::env::temp_dir().join(format!("honkbox-k2-nodocs-{}", std::process::id()));
    std::fs::create_dir_all(&base).expect("create empty web-dist fixture");
    let mut config = test_app();
    config.dev = true;
    config.web_dist_dir = base.clone();
    let server = TestServer::start(salvo_app::router(&Arc::new(config))).await;
    // No redirect following: the assertion is on the 301 itself.
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("no-redirect client");

    for path in ["/api-docs/index.html", "/api-docs"] {
        let response = server.request(client.get(server.url(path))).await;
        assert_eq!(response.status, StatusCode::MOVED_PERMANENTLY, "{path}");
        let location = response
            .headers
            .get("location")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        assert_eq!(location, "/v1/openapi.json", "{path}");
    }

    // The discovery Link header still advertises the now-resolvable URL.
    let response = server.request(client.get(server.url("/api/version"))).await;
    let link = response
        .headers
        .get("link")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default();
    assert!(
        link.contains("</api-docs/index.html>; rel=\"help\""),
        "{link}"
    );

    server.shutdown().await;
    std::fs::remove_dir_all(&base).expect("clean docs fixture");
}

/// When the typedoc build IS present (dev-disk mode), `/api-docs` and
/// `/api-docs/index.html` serve the real HTML artifact — the redirect must
/// not shadow it (regression guard).
#[tokio::test]
async fn api_docs_serves_typedoc_artifact_when_present() {
    let base = std::env::temp_dir().join(format!("honkbox-k2-docs-{}", std::process::id()));
    let docs_dir = base.join("web-dist").join("api-docs");
    std::fs::create_dir_all(&docs_dir).expect("create docs dir");
    let body = "<html><body>honkbox api docs fixture</body></html>";
    std::fs::write(docs_dir.join("index.html"), body).expect("write index.html");

    let mut config = test_app();
    config.dev = true;
    config.web_dist_dir = base.join("web-dist");
    let server = TestServer::start(salvo_app::router(&Arc::new(config))).await;
    let client = TestServer::client();

    for path in ["/api-docs/index.html", "/api-docs"] {
        let response = server.request(client.get(server.url(path))).await;
        assert_eq!(response.status, StatusCode::OK, "{path}");
        let content_type = response
            .headers
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default();
        assert!(
            content_type.starts_with("text/html"),
            "{path}: {content_type}"
        );
        assert!(
            response.text().contains("honkbox api docs fixture"),
            "{path}"
        );
    }

    server.shutdown().await;
    std::fs::remove_dir_all(&base).expect("clean docs fixture");
}

/// Release-shaped default: JSON `Health` (no Accept header at all).
#[tokio::test]
async fn health_returns_ok() {
    let (status, content_type, body) = health_with_accept(None).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        content_type.starts_with("application/json"),
        "{content_type}"
    );
    assert_eq!(body, r#"{"status":"ok"}"#);
}

/// Explicit JSON preference keeps the JSON body.
#[tokio::test]
async fn health_json_accept_keeps_json() {
    let (status, content_type, body) = health_with_accept(Some("application/json")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        content_type.starts_with("application/json"),
        "{content_type}"
    );
    assert_eq!(body, r#"{"status":"ok"}"#);

    // Wildcards and unrelated types never flip the default.
    for accept in ["*/*", "text/*", "text/html", "application/xml, text/html"] {
        let (_, content_type, body) = health_with_accept(Some(accept)).await;
        assert!(content_type.starts_with("application/json"), "{accept}");
        assert_eq!(body, r#"{"status":"ok"}"#);
    }
}

/// A text/plain preference gets the literal `OK` body (uptime probes).
#[tokio::test]
async fn health_text_plain_prefers_ok_body() {
    for accept in [
        "text/plain",
        "text/plain;charset=utf-8",
        "text/html;q=0.1, text/plain;q=0.9",
    ] {
        let (status, content_type, body) = health_with_accept(Some(accept)).await;
        assert_eq!(status, StatusCode::OK, "{accept}");
        assert!(
            content_type.starts_with("text/plain"),
            "{accept}: {content_type}"
        );
        assert_eq!(body, "OK", "{accept}");
    }

    // JSON outranks plain when its q-value wins.
    let (_, content_type, body) =
        health_with_accept(Some("text/plain;q=0.5, application/json;q=1.0")).await;
    assert!(
        content_type.starts_with("application/json"),
        "{content_type}"
    );
    assert_eq!(body, r#"{"status":"ok"}"#);
}
