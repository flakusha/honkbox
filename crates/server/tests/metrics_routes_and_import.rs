//! Route-label parity for every mounted Salvo API route, plus the
//! import/verify hardening regressions: envelope errors, directory sources,
//! no-overwrite commits, unique staging files and concurrent imports.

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
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/container.rs"]
mod container;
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

use std::path::{Path, PathBuf};
use std::sync::Arc;

use listener::{ResponseEnvelope, TestServer};
use reqwest::StatusCode;
use routes::{AppConfig, AuthConfig};

// ---------------------------------------------------------------- metrics

#[test]
fn verify_and_import_have_their_own_route_labels() {
    assert_eq!(
        metrics::route_label("/v1/downloads/verify"),
        "/v1/downloads/verify"
    );
    assert_eq!(
        metrics::route_label("/v1/models/import"),
        "/v1/models/import"
    );
}

/// Every router mounted by `salvo_app.rs`, fed with concrete sample
/// segments, must label to its own template: never `"other"` and never a
/// `{id}`/`{slug}` catch-all from another route.
#[test]
fn every_mounted_route_labels_to_its_template() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let app = std::fs::read_to_string(src.join("salvo_app.rs")).expect("salvo_app.rs");
    let sources = mounted_router_sources(&app, &src);
    assert!(
        !sources.is_empty(),
        "no mounted routers found in salvo_app.rs"
    );
    let mut checked = 0;
    for path in sources {
        let text = std::fs::read_to_string(&path).expect("mount source");
        for template in mounted_routes(&text, &path) {
            let sample = concrete_path(&template);
            // wave31 K2 mounted the docs UI at /api-docs and
            // /api-docs/index.html as 301s into the `other` bucket by
            // design; allow exactly that label for them, no new one.
            if template == "/api-docs" || template == "/api-docs/index.html" {
                assert_eq!(
                    metrics::route_label(&sample),
                    "other",
                    "docs mount {template} must stay in the `other` bucket"
                );
            } else {
                assert_eq!(
                    metrics::route_label(&sample),
                    template,
                    "mounted route {template} is mislabeled for {sample}"
                );
            }
            checked += 1;
        }
    }
    assert!(checked >= 99, "only {checked} mounted routes scanned");
}

/// Router sources pushed by `salvo_app.rs`, resolved to files: the Salvo
/// batches under `salvo_routes/` plus native `routes/` modules (e.g. docs).
fn mounted_router_sources(app: &str, src: &Path) -> Vec<PathBuf> {
    let mut sources = Vec::new();
    for (marker, dir) in [
        (".push(salvo_routes::", "salvo_routes"),
        (".push(crate::routes::", "routes"),
    ] {
        let mut rest = app;
        while let Some(at) = rest.find(marker) {
            rest = &rest[at + marker.len()..];
            let name = rest.split("::router()").next().unwrap_or_default().trim();
            sources.push(src.join(dir).join(format!("{name}.rs")));
        }
    }
    sources.sort();
    sources.dedup();
    sources
}

/// `Router::with_path("...")` arguments, normalized to a leading slash. A
/// non-literal argument fails loudly: extend this guard instead of silently
/// losing a route from parity coverage.
fn mounted_routes(text: &str, path: &Path) -> Vec<String> {
    let mut routes = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find("with_path(") {
        rest = rest[at + "with_path(".len()..].trim_start();
        let Some(literal) = rest.strip_prefix('"') else {
            panic!("{}: non-literal Router::with_path mount", path.display());
        };
        let end = literal.find('"').expect("unterminated mount path");
        let route = &literal[..end];
        routes.push(if route.starts_with('/') {
            route.to_owned()
        } else {
            format!("/{route}")
        });
        rest = &literal[end + 1..];
    }
    routes
}

/// Replace every `{param}` with one concrete segment.
fn concrete_path(template: &str) -> String {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let close = rest[open..].find('}').expect("unterminated placeholder") + open;
        out.push_str("sample");
        rest = &rest[close + 1..];
    }
    out.push_str(rest);
    out
}

// ------------------------------------------------------- import + verify

/// Unique per-test temp dir under the system temp dir.
fn temp_root(tag: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-import-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
    std::fs::create_dir_all(&dir).expect("temp root");
    dir
}

/// Supervisor rooted at `root/models`.
fn manager(root: &Path) -> Arc<downloads::DownloadManager> {
    Arc::new(
        downloads::DownloadManager::new_for_fixture(Some(root.join("models")))
            .expect("download manager"),
    )
}

/// Release-shaped `AppConfig` (empty catalog, stub pipelines) with the given
/// download supervisor.
fn app_config(root: &Path, mgr: Arc<downloads::DownloadManager>) -> AppConfig {
    AppConfig {
        auth: AuthConfig::default(),
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(std::sync::RwLock::new(Arc::new(
            honkbox_api_types::ModelCatalog {
                object: "list".to_owned(),
                data: Vec::new(),
            },
        ))),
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
        llm: Arc::new(honkbox_llm_worker::StubLlm::default()),
        stt: Arc::new(honkbox_audio_worker::StubStt),
        tts: Arc::new(honkbox_audio_worker::StubTts),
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
        downloads: mgr,
    }
}

/// Start the production router on an ephemeral port over a fresh root.
async fn serve(root: &Path) -> TestServer {
    TestServer::start(salvo_app::router(&Arc::new(app_config(
        root,
        manager(root),
    ))))
    .await
}

/// `POST /v1/models/import` for one source file.
async fn import(server: &TestServer, path: &str, source: &Path) -> ResponseEnvelope {
    server
        .post_json(
            "/v1/models/import",
            &serde_json::json!({
                "kind": "llm",
                "path": path,
                "source_path": source.display().to_string(),
            }),
        )
        .await
}

/// Named `error.code` of an `OpenAI` error envelope.
fn error_code(response: &ResponseEnvelope) -> String {
    let body: serde_json::Value = response.json().expect("error envelope");
    body["error"]["code"]
        .as_str()
        .expect("error code")
        .to_owned()
}

/// `<target><suffix>` sibling path.
fn sibling(target: &Path, suffix: &str) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(suffix);
    PathBuf::from(os)
}

/// Every `.part` file (stale destination or leftover staging) in `dir`.
fn part_files(dir: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(dir)
        .expect("dir")
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            path.extension()
                .is_some_and(|ext| ext == "part")
                .then_some(path)
        })
        .collect()
}

/// Assert no `.part` file (stale destination or leftover staging) remains.
fn assert_no_part_files(dir: &Path) {
    assert_eq!(
        part_files(dir),
        Vec::<PathBuf>::new(),
        "leftover .part files"
    );
}

#[tokio::test]
async fn import_rejects_directory_source() {
    let root = temp_root("dir-source");
    let source = root.join("source-dir");
    std::fs::create_dir_all(&source).expect("source dir");
    let server = serve(&root).await;
    let response = import(&server, "dir.gguf", &source).await;
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert_eq!(error_code(&response), "source_not_regular_file");
    assert!(!root.join("models/llm/dir.gguf").exists());
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn import_missing_source_and_invalid_json_use_the_envelope() {
    let root = temp_root("missing-source");
    let server = serve(&root).await;
    let response = import(&server, "missing.gguf", &root.join("nope")).await;
    assert_eq!(response.status, StatusCode::NOT_FOUND);
    assert_eq!(error_code(&response), "source_not_found");

    let raw = server
        .request(
            TestServer::client()
                .post(server.url("/v1/models/import"))
                .body("not json"),
        )
        .await;
    assert_eq!(raw.status, StatusCode::BAD_REQUEST);
    assert_eq!(error_code(&raw), "invalid_request");
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn import_refuses_existing_destination_and_leaves_it_untouched() {
    let root = temp_root("existing-dest");
    let source = root.join("source.gguf");
    std::fs::write(&source, b"new bytes").expect("source");
    let dest = root.join("models/llm/taken.gguf");
    std::fs::create_dir_all(dest.parent().expect("parent")).expect("dest dir");
    std::fs::write(&dest, b"original").expect("dest");
    let server = serve(&root).await;
    let response = import(&server, "taken.gguf", &source).await;
    assert_eq!(response.status, StatusCode::CONFLICT);
    assert_eq!(error_code(&response), "destination_exists");
    assert_eq!(std::fs::read(&dest).expect("dest kept"), b"original");
    assert_no_part_files(dest.parent().expect("parent"));
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn import_reports_committed_bytes_and_cleans_staging() {
    let root = temp_root("import-ok");
    let content = vec![7_u8; 2 * 1024 * 1024 + 13];
    let source = root.join("source.gguf");
    std::fs::write(&source, &content).expect("source");
    let server = serve(&root).await;
    let response = import(&server, "ok.gguf", &source).await;
    assert_eq!(response.status, StatusCode::OK);
    let result: honkbox_api_types::ModelImportResult = response.json().expect("import dto");
    let dest = root.join("models/llm/ok.gguf");
    assert_eq!(std::fs::read(&dest).expect("committed"), content);
    assert_eq!(result.bytes, u64::try_from(content.len()).expect("len"));
    assert_eq!(result.sha256.len(), 64);
    let sidecar: serde_json::Value =
        serde_json::from_slice(&std::fs::read(sibling(&dest, ".sha256.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(sidecar["sha256"].as_str(), Some(result.sha256.as_str()));
    assert_no_part_files(dest.parent().expect("parent"));
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn import_never_clobbers_a_preexisting_part_file() {
    let root = temp_root("stale-part");
    let source = root.join("source.gguf");
    std::fs::write(&source, b"fresh").expect("source");
    let dest = root.join("models/llm/keep.gguf");
    std::fs::create_dir_all(dest.parent().expect("parent")).expect("dest dir");
    let stale = sibling(&dest, ".part");
    std::fs::write(&stale, b"someone else").expect("stale part");
    let server = serve(&root).await;
    let response = import(&server, "keep.gguf", &source).await;
    assert_eq!(response.status, StatusCode::OK);
    assert_eq!(std::fs::read(&stale).expect("stale kept"), b"someone else");
    assert_eq!(std::fs::read(&dest).expect("committed"), b"fresh");
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn concurrent_imports_commit_exactly_once() {
    let root = temp_root("import-race");
    let content = vec![3_u8; 1024 * 1024];
    let source = root.join("source.gguf");
    std::fs::write(&source, &content).expect("source");
    let server = serve(&root).await;
    let (first, second) = tokio::join!(
        import(&server, "race.gguf", &source),
        import(&server, "race.gguf", &source)
    );
    let statuses = [first.status, second.status];
    assert_eq!(
        statuses.iter().filter(|s| **s == StatusCode::OK).count(),
        1,
        "{statuses:?}"
    );
    assert_eq!(
        statuses
            .iter()
            .filter(|s| **s == StatusCode::CONFLICT)
            .count(),
        1,
        "{statuses:?}"
    );
    let winner = if first.status == StatusCode::OK {
        &first
    } else {
        &second
    };
    let result: honkbox_api_types::ModelImportResult = winner.json().expect("import dto");
    let dest = root.join("models/llm/race.gguf");
    assert_eq!(std::fs::read(&dest).expect("committed"), content);
    assert_eq!(result.bytes, u64::try_from(content.len()).expect("len"));
    let sidecar: serde_json::Value =
        serde_json::from_slice(&std::fs::read(sibling(&dest, ".sha256.json")).expect("sidecar"))
            .expect("sidecar json");
    assert_eq!(sidecar["sha256"].as_str(), Some(result.sha256.as_str()));
    assert_no_part_files(dest.parent().expect("parent"));
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn verify_on_a_subdirectory_is_404_not_500() {
    let root = temp_root("verify-dir");
    let subdir = root.join("models/llm/subdir");
    std::fs::create_dir_all(&subdir).expect("subdir");
    let server = serve(&root).await;
    let response = server
        .post_json(
            "/v1/downloads/verify",
            &serde_json::json!({"kind": "llm", "path": "subdir"}),
        )
        .await;
    assert_eq!(response.status, StatusCode::NOT_FOUND);
    assert!(response.text().contains("managed file not found"));
    server.shutdown().await;
    std::fs::remove_dir_all(&root).ok();
}
