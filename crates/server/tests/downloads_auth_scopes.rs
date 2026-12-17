//! Salvo negative-auth coverage for `/v1/downloads` (part 1 owed tests):
//! missing/invalid token → 401, non-admin scope → 403, with ZERO enqueue,
//! cancel or disk mutation on rejection. Lives in its OWN test binary:
//! `runtime_config::configure` publishes a process-global `OnceLock`
//! snapshot (scoped keys take precedence over the legacy env key), so a
//! scoped config must not leak into other harnesses.

// No lib target on this binary crate, so include the modules directly.
#[allow(dead_code)]
#[path = "../src/admission.rs"]
mod admission;
#[allow(dead_code)]
#[path = "../src/artifacts.rs"]
mod artifacts;
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)] // the config submodules have callers only in the bin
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
#[allow(dead_code)]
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
// arrives through the included routes module (a second `mod` would load
// the file twice)
use routes::runtime_config;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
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

use std::sync::{Arc, RwLock};

use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use routes::{AppConfig, set_env_var};
use serde_json::Value;

const ADMIN_ENV: &str = "HONKBOX_DL_SCOPE_ADMIN_KEY";
const RW_ENV: &str = "HONKBOX_DL_SCOPE_RW_KEY";
const LEGACY_ENV: &str = "HONKBOX_DL_SCOPE_LEGACY_KEY";
const ADMIN_KEY: &str = "admin-key-value";
const RW_KEY: &str = "rw-key-value";
const LEGACY_KEY: &str = "legacy-key-value";

/// Scoped bearer config loaded from a real honkbox.toml (the same path
/// production takes), then published through the process-global
/// `configure` — legal here because this binary owns its FACTS slot.
fn scoped_config(dir: &std::path::Path) -> config::LoadedConfig {
    let toml_path = dir.join("honkbox.toml");
    let toml = concat!(
        "[server]\n",
        "auth = \"bearer\"\n",
        "\n",
        "[auth]\n",
        "api_key_env = \"HONKBOX_DL_SCOPE_LEGACY_KEY\"\n",
        "\n",
        "[[auth.scopes]]\n",
        "api_key_env = \"HONKBOX_DL_SCOPE_ADMIN_KEY\"\n",
        "scopes = [\"admin\"]\n",
        "\n",
        "[[auth.scopes]]\n",
        "api_key_env = \"HONKBOX_DL_SCOPE_RW_KEY\"\n",
        "scopes = [\"read\", \"write\"]\n"
    );
    std::fs::write(&toml_path, toml).expect("write honkbox.toml");
    config::load(Some(toml_path), Some(dir.to_path_buf())).expect("load scoped config")
}

fn app(loaded: &config::LoadedConfig, root: &std::path::Path) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: loaded.auth.clone(),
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
        data_dir: Some(root.to_path_buf()),
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            Some(root.to_path_buf()).clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(
            downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
                .expect("download manager"),
        ),
    })
}

/// GET `path` with an optional Authorization header.
async fn get(server: &TestServer, path: &str, authorization: Option<&str>) -> (StatusCode, String) {
    let mut request = TestServer::client().get(server.url(path));
    if let Some(value) = authorization {
        request = request.header("authorization", value);
    }
    let response = server.request(request).await;
    let status = response.status;
    let body = response.text();
    (status, body)
}

fn assert_auth_error_envelope(body: &str) {
    let value: Value = serde_json::from_str(body).expect("401 body is JSON");
    let error = value.get("error").expect("error envelope");
    assert_eq!(error["type"], "authentication_error");
    assert_eq!(error["code"], "invalid_api_key");
}

/// No `.part`/final file anywhere under the models root and no entries in
/// the supervisor: a rejection never mutated anything.
fn assert_zero_disk_and_registry(app: &AppConfig, root: &std::path::Path) {
    assert!(
        app.downloads.states().is_empty(),
        "a rejected request enqueued"
    );
    let models = root.join("models");
    assert_no_files(&models);
}

fn assert_no_files(dir: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_dir() {
            assert_no_files(&path);
        } else {
            panic!("rejected downloads mutated the disk: {}", path.display());
        }
    }
}

/// A read/write key is 403 (`insufficient_scope` naming `admin`) on every
/// destructive model verb, on both the v1 and the compat surfaces.
async fn assert_destructive_model_verbs_forbidden(server: &TestServer) {
    for (method, path) in [
        ("DELETE", "/v1/models/llm:any.gguf"),
        ("POST", "/v1/models/llm:any.gguf/unload"),
        ("POST", "/api/models/unload"),
    ] {
        let request = if method == "DELETE" {
            TestServer::client().delete(server.url(path))
        } else {
            TestServer::client().post(server.url(path))
        };
        let request = request.header("authorization", format!("Bearer {RW_KEY}"));
        let response = server.request(request).await;
        let status = response.status;
        let body = response.text();
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} {path}: {body}");
        assert!(
            body.contains("insufficient_scope") && body.contains("admin"),
            "{method} {path}: {body}"
        );
    }
}

#[tokio::test]
async fn downloads_reject_missing_invalid_and_non_admin_scopes() {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("hb-dl-auth-scopes-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    let loaded = scoped_config(&dir);
    runtime_config::configure(&loaded);
    set_env_var(ADMIN_ENV, Some(ADMIN_KEY));
    set_env_var(RW_ENV, Some(RW_KEY));
    set_env_var(LEGACY_ENV, Some(LEGACY_KEY));

    let root = dir.join("data");
    std::fs::create_dir_all(&root).expect("data dir");
    let app = app(&loaded, &root);
    let server = TestServer::start(salvo_app::router(&app)).await;

    // Missing token → 401 with the OpenAI-shaped envelope.
    let (status, body) = get(&server, "/v1/downloads", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_auth_error_envelope(&body);
    // Invalid token → 401, and the presented value is never echoed.
    let (status, body) = get(&server, "/v1/downloads", Some("Bearer nope")).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_auth_error_envelope(&body);
    assert!(!body.contains(ADMIN_KEY) && !body.contains(RW_KEY));

    // Non-admin (`read`/`write`) scope → 403 naming the required `admin`
    // scope, on both the read and the write verbs.
    let (status, body) = get(&server, "/v1/downloads", Some(&format!("Bearer {RW_KEY}"))).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
    assert!(
        body.contains("insufficient_scope") && body.contains("admin"),
        "{body}"
    );
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/downloads"))
                .header("authorization", format!("Bearer {RW_KEY}"))
                .json(&serde_json::json!({"url": "http://127.0.0.1:9/x.gguf", "kind": "llm"})),
        )
        .await;
    assert_eq!(
        response.status,
        StatusCode::FORBIDDEN,
        "{}",
        response.text()
    );
    let response = server
        .request(
            TestServer::client()
                .delete(server.url("/v1/downloads/dl_unknown"))
                .header("authorization", format!("Bearer {RW_KEY}")),
        )
        .await;
    assert_eq!(
        response.status,
        StatusCode::FORBIDDEN,
        "{}",
        response.text()
    );
    assert_zero_disk_and_registry(&app, &root);

    assert_destructive_model_verbs_forbidden(&server).await;

    // Admin scope passes the bearer layer on read AND write verbs.
    let (status, _) = get(
        &server,
        "/v1/downloads",
        Some(&format!("Bearer {ADMIN_KEY}")),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/downloads"))
                .header("authorization", format!("Bearer {ADMIN_KEY}"))
                .json(&serde_json::json!({"kind": "llm"})),
        )
        .await;
    // A payload without a source is a 400 AUTH-PASSED rejection: the
    // bearer layer let it reach the handler.
    assert_eq!(
        response.status,
        StatusCode::BAD_REQUEST,
        "{}",
        response.text()
    );
    assert_zero_disk_and_registry(&app, &root);

    // The legacy `[auth] api_key_env` value still works (scopes only
    // take precedence; the legacy arm is preserved).
    let (status, _) = get(
        &server,
        "/v1/downloads",
        Some(&format!("Bearer {LEGACY_KEY}")),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    server.shutdown().await;
    set_env_var(ADMIN_ENV, None);
    set_env_var(RW_ENV, None);
    set_env_var(LEGACY_ENV, None);
    std::fs::remove_dir_all(&dir).ok();
}
