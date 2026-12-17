//! `POST /v1/jobs/openscad`: observable typed-job, artifact and capability
//! contracts. Every engine is a per-test executable; no `OpenSCAD` is needed.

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

// Lets request helpers take `&TestServer`, `Arc<TestServer>` or `&Arc<TestServer>`.
impl AsRef<TestServer> for TestServer {
    fn as_ref(&self) -> &TestServer {
        self
    }
}

use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use honkbox_api_types::ModelCatalog;
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_external_tools::{
    Capability, Config as ProbeConfig, Registry, Status, ToolId, Unavailable,
};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::{StatusCode, header::HeaderMap};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};

use routes::{AppConfig, AuthConfig};

const ENGINE_VERSION: &str = "2025.01";

fn tmp_dir(name: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-openscad-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test data dir");
    dir
}

fn app_with(data_dir: Option<PathBuf>) -> Arc<AppConfig> {
    Arc::new(AppConfig {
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
        sd_model: None,
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: data_dir.clone(),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
        artifacts: Arc::new(artifacts::Registry::new(
            data_dir,
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
    })
}

async fn server(config: Arc<AppConfig>) -> Arc<TestServer> {
    Arc::new(TestServer::start(salvo_app::router(&config)).await)
}

async fn reset_shared_state() {
    admission::configure(Duration::ZERO);
    honkbox_residency::global().configure(honkbox_residency::LedgerConfig::new());
    routes::set_registry_for_tests(None).await;
    routes::openscad::reset_for_tests();
}

async fn install_engine(binary: PathBuf, available: bool) {
    routes::set_registry_for_tests(Some(Registry::from_statuses(
        ProbeConfig {
            openscad_path: Some(binary),
            ..ProbeConfig::default()
        },
        vec![Status {
            id: ToolId::OpenScad,
            version: available.then(|| ENGINE_VERSION.to_owned()),
            capabilities: if available {
                vec![Capability::ParametricMesh]
            } else {
                Vec::default()
            },
            devices: Vec::new(),
            unavailable: (!available).then_some(Unavailable::NotInstalled),
        }],
    )))
    .await;
}

fn box_request() -> Value {
    json!({
        "manifest": 1,
        "prop": {"kind": "box", "width_mm": 40.0, "depth_mm": 20.0, "height_mm": 30.0},
        "engine": {"openscad_version": ENGINE_VERSION},
        "output": {"max_bytes": 1_048_576},
        "timeout_secs": 60
    })
}

fn cylinder_request() -> Value {
    json!({
        "manifest": 1,
        "prop": {"kind": "cylinder", "diameter_mm": 20.0, "height_mm": 30.0, "segments": 32},
        "engine": {"openscad_version": ENGINE_VERSION},
        "output": {"max_bytes": 1_048_576},
        "timeout_secs": 60
    })
}

/// A deterministic tetrahedron, as an exact binary STL (four triangles).
fn fixture_stl() -> Vec<u8> {
    let v0 = [0.0_f32, 0.0, 0.0];
    let v1 = [10.0, 0.0, 0.0];
    let v2 = [0.0, 10.0, 0.0];
    let v3 = [0.0, 0.0, 10.0];
    let mut bytes = vec![0; 80];
    bytes.extend_from_slice(&4_u32.to_le_bytes());
    for triangle in [[v0, v1, v2], [v0, v3, v1], [v0, v2, v3], [v1, v3, v2]] {
        bytes.extend_from_slice(&[0.0_f32; 3].map(f32::to_le_bytes).concat());
        for vertex in triangle {
            bytes.extend_from_slice(&vertex.map(f32::to_le_bytes).concat());
        }
        bytes.extend_from_slice(&0_u16.to_le_bytes());
    }
    bytes
}

/// A fake engine supporting `--version` and `-o <path> <recipe>`. The failure
/// variant deliberately leaves a valid STL behind before exiting non-zero.
fn fake_openscad(dir: &Path, fail: bool) -> PathBuf {
    let binary = dir.join(if fail { "openscad-fail" } else { "openscad-ok" });
    let fixture = dir.join("fixture.stl");
    std::fs::write(&fixture, fixture_stl()).expect("fixture STL");
    let script = format!(
        r#"#!/bin/sh
if [ "$1" = "--version" ]; then
    echo 'OpenSCAD version {ENGINE_VERSION}'
    exit 0
fi
printf 'run\n' >> '{dir}/calls.log'
printf '%s\n' "$@" > '{dir}/argv.log'
out=
want=0
for arg do
    if [ "$want" = 1 ]; then out=$arg; want=0; continue; fi
    if [ "$arg" = "-o" ]; then want=1; fi
done
[ -n "$out" ] || exit 2
cat '{fixture}' > "$out" || exit 3
exit {failure}
"#,
        dir = dir.display(),
        fixture = fixture.display(),
        failure = i32::from(fail),
    );
    std::fs::write(&binary, script).expect("fake OpenSCAD script");
    std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755))
        .expect("executable fake OpenSCAD");
    binary
}

fn call_count(dir: &Path) -> usize {
    std::fs::read_to_string(dir.join("calls.log")).map_or(0, |text| text.lines().count())
}

async fn post_job(
    app: impl AsRef<TestServer>,
    body: Value,
    idempotency_key: Option<&str>,
) -> (StatusCode, Value, HeaderMap) {
    let app = app.as_ref();
    let mut request = TestServer::client()
        .post(app.url("/v1/jobs/openscad"))
        .header("content-type", "application/json")
        .json(&body);
    if let Some(key) = idempotency_key {
        request = request.header("idempotency-key", key);
    }
    let response = app.request(request).await;
    let status = response.status;
    let headers = response.headers.clone();
    let value = response.json::<Value>().unwrap_or(Value::Null);
    (status, value, headers)
}

async fn get(app: impl AsRef<TestServer>, uri: &str) -> (StatusCode, HeaderMap, Vec<u8>) {
    let response = app.as_ref().get(uri).await;
    (response.status, response.headers, response.body)
}

async fn get_json(app: impl AsRef<TestServer>, uri: &str) -> Value {
    let (status, _, bytes) = get(app, uri).await;
    assert_eq!(status, StatusCode::OK, "GET {uri}");
    serde_json::from_slice(&bytes).expect("json")
}

async fn content(app: impl AsRef<TestServer>, bundle: &str, name: &str) -> (StatusCode, Vec<u8>) {
    let (status, _, bytes) = get(app, &format!("/v1/jobs/{bundle}/content/{name}")).await;
    (status, bytes)
}

async fn wait_terminal(app: impl AsRef<TestServer>, bundle: &str) -> Value {
    let app = app.as_ref();
    for _ in 0..500 {
        let (status, bytes) = content(app, bundle, "status.json").await;
        if status == StatusCode::OK {
            return serde_json::from_slice(&bytes).expect("terminal status");
        }
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "status route: {}",
            String::from_utf8_lossy(&bytes)
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("job {bundle} did not publish a terminal status");
}

async fn wait_idle(app: impl AsRef<TestServer>) {
    let app = app.as_ref();
    for _ in 0..500 {
        let jobs = get_json(app, "/v1/jobs").await;
        if jobs["data"].as_array().is_some_and(Vec::is_empty) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("job registry did not become idle");
}

fn assert_rejected(
    status: StatusCode,
    body: &Value,
    headers: &HeaderMap,
    expected: StatusCode,
    code: &str,
) {
    assert_eq!(status, expected, "{body}");
    assert_eq!(body["error"]["code"], code, "{body}");
    assert!(
        headers.get("x-job-id").is_none(),
        "rejected before admission: {body}"
    );
}

#[tokio::test]
#[allow(clippy::float_cmp, reason = "stub emits exact sentinel bounds")]
async fn admitted_box_publishes_a_valid_hash_checked_stl_and_manifest() {
    let _slot = routes::LEDGER_TEST_GATE.lock().await;
    reset_shared_state().await;
    let dir = tmp_dir("success");
    let binary = fake_openscad(&dir, false);
    install_engine(binary, true).await;
    let app = server(app_with(Some(dir.clone()))).await;

    let (status, accepted, headers) = post_job(app.clone(), box_request(), None).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{accepted}");
    assert_eq!(accepted["status"], "queued");
    let job_id = accepted["job_id"].as_str().expect("job id");
    let bundle = accepted["bundle"].as_str().expect("bundle id");
    assert_eq!(headers["x-job-id"], job_id);
    assert_eq!(bundle.len(), 26);

    let terminal = wait_terminal(&app, bundle).await;
    assert_eq!(terminal["status"], "done", "{terminal}");
    wait_idle(&app).await;
    let (status, stl) = content(&app, bundle, "output.stl").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stl, fixture_stl());
    let stl_stats = honkbox_external_tools::openscad::validate_binary_stl(&stl, 1_048_576, 100_000)
        .expect("valid published STL");
    assert_eq!(stl_stats.triangles, 4);
    assert_eq!(stl_stats.min_mm, [0.0; 3]);
    assert_eq!(stl_stats.max_mm, [10.0; 3]);
    let digest = artifacts::hex_lower(&Sha256::digest(&stl));

    let (status, bytes) = content(&app, bundle, "manifest.json").await;
    assert_eq!(status, StatusCode::OK);
    let manifest: Value = serde_json::from_slice(&bytes).expect("manifest JSON");
    let artifact = manifest["artifacts"]
        .as_array()
        .expect("artifacts")
        .iter()
        .find(|row| row["name"] == "output.stl")
        .expect("STL artifact row");
    assert_eq!(artifact["kind"], "stl");
    assert_eq!(artifact["sha256"], digest);
    assert_eq!(artifact["artifact_id"], digest);
    assert_eq!(artifact["bytes"], stl.len());
    assert_eq!(manifest["manifest"], 1);
    assert_eq!(
        manifest["recipe_version"],
        honkbox_external_tools::openscad::RECIPE_VERSION
    );
    assert_eq!(manifest["openscad_version"], ENGINE_VERSION);
    assert_eq!(manifest["job"]["prop"], box_request()["prop"]);
    assert_eq!(manifest["stats"]["triangles"], 4);
    assert!(
        manifest["recipe_sha256"].as_str().is_some_and(
            |digest| digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit())
        )
    );

    let (status, _, stored) = get(app.clone(), &format!("/v1/artifacts/{digest}/bytes")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stored, stl);
    let openapi = get_json(app, "/v1/openapi.json").await;
    assert!(openapi["paths"]["/v1/jobs/openscad"].is_object());
    reset_shared_state().await;
}

#[tokio::test]
async fn admitted_cylinder_publishes_the_canonical_typed_prop() {
    let _slot = routes::LEDGER_TEST_GATE.lock().await;
    reset_shared_state().await;
    let dir = tmp_dir("cylinder");
    let binary = fake_openscad(&dir, false);
    install_engine(binary, true).await;
    let app = server(app_with(Some(dir.clone()))).await;
    let request = cylinder_request();

    let (status, accepted, _) = post_job(app.clone(), request.clone(), None).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{accepted}");
    let bundle = accepted["bundle"].as_str().expect("bundle");
    assert_eq!(wait_terminal(&app, bundle).await["status"], "done");
    wait_idle(&app).await;
    let (status, bytes) = content(&app, bundle, "manifest.json").await;
    assert_eq!(status, StatusCode::OK);
    let manifest: Value = serde_json::from_slice(&bytes).expect("manifest");
    assert_eq!(manifest["job"]["prop"], request["prop"]);
    let (status, stl) = content(&app, bundle, "output.stl").await;
    assert_eq!(status, StatusCode::OK);
    let stl_stats =
        honkbox_external_tools::openscad::validate_binary_stl(&stl, 1_048_576, 1_000_000)
            .expect("valid cylinder STL");
    assert_eq!(stl_stats.triangles, 4);
    reset_shared_state().await;
}

#[tokio::test]
async fn invalid_typed_parameters_are_refused_before_admission() {
    let _slot = routes::LEDGER_TEST_GATE.lock().await;
    reset_shared_state().await;
    let dir = tmp_dir("invalid");
    let binary = fake_openscad(&dir, false);
    install_engine(binary, true).await;
    let app = server(app_with(Some(dir.clone()))).await;

    let mut cases = Vec::new();
    for (field, value) in [("width_mm", json!(0.0)), ("depth_mm", json!(1000.1))] {
        let mut request = box_request();
        request["prop"][field] = value;
        cases.push((request, "openscad_parameter_invalid"));
    }
    let mut wrong_type = box_request();
    wrong_type["prop"]["height_mm"] = json!(null);
    cases.push((wrong_type, "openscad_request_invalid"));
    for segments in [2, 257] {
        let mut request = cylinder_request();
        request["prop"]["segments"] = json!(segments);
        cases.push((request, "openscad_parameter_invalid"));
    }
    let mut timeout = box_request();
    timeout["timeout_secs"] = json!(601);
    cases.push((timeout, "openscad_parameter_invalid"));
    let mut output = box_request();
    output["output"]["max_bytes"] = json!(67_108_865);
    cases.push((output, "openscad_output_invalid"));
    let mut manifest = box_request();
    manifest["manifest"] = json!(2);
    cases.push((manifest, "openscad_manifest_version"));
    let mut raw = box_request();
    raw["scad"] = json!("cube(10);");
    cases.push((raw, "openscad_request_invalid"));
    let mut argv = box_request();
    argv["argv"] = json!(["--danger"]);
    cases.push((argv, "openscad_request_invalid"));

    for (request, code) in cases {
        let (status, body, headers) = post_job(app.clone(), request, None).await;
        assert_rejected(status, &body, &headers, StatusCode::BAD_REQUEST, code);
    }
    let long_key = "x".repeat(129);
    for key in ["", long_key.as_str()] {
        let (status, body, headers) = post_job(app.clone(), box_request(), Some(key)).await;
        assert_rejected(
            status,
            &body,
            &headers,
            StatusCode::BAD_REQUEST,
            "openscad_idempotency_key_invalid",
        );
    }
    assert_eq!(call_count(&dir), 0);
    assert!(!dir.join("jobs").exists());
    let jobs = get_json(app, "/v1/jobs").await;
    assert_eq!(jobs["data"].as_array().map(Vec::len), Some(0));
    reset_shared_state().await;
}

#[tokio::test]
async fn a_missing_engine_is_a_named_501_without_a_job() {
    let _slot = routes::LEDGER_TEST_GATE.lock().await;
    reset_shared_state().await;
    let dir = tmp_dir("missing");
    install_engine(dir.join("not-installed"), false).await;
    let app = server(app_with(Some(dir.clone()))).await;
    let (status, body, headers) = post_job(app.clone(), box_request(), None).await;
    assert_rejected(
        status,
        &body,
        &headers,
        StatusCode::NOT_IMPLEMENTED,
        "openscad_unavailable",
    );
    let jobs = get_json(app, "/v1/jobs").await;
    assert_eq!(jobs["data"].as_array().map(Vec::len), Some(0));
    assert!(!dir.join("jobs").exists());
    reset_shared_state().await;
}

#[tokio::test]
async fn an_exact_engine_version_mismatch_is_a_409_before_admission() {
    let _slot = routes::LEDGER_TEST_GATE.lock().await;
    reset_shared_state().await;
    let dir = tmp_dir("version");
    let binary = fake_openscad(&dir, false);
    install_engine(binary, true).await;
    let app = server(app_with(Some(dir.clone()))).await;
    let mut request = box_request();
    request["engine"]["openscad_version"] = json!("2024.01");
    let (status, body, headers) = post_job(app.clone(), request, None).await;
    assert_rejected(
        status,
        &body,
        &headers,
        StatusCode::CONFLICT,
        "openscad_version_mismatch",
    );
    assert_eq!(call_count(&dir), 0);
    let jobs = get_json(app, "/v1/jobs").await;
    assert_eq!(jobs["data"].as_array().map(Vec::len), Some(0));
    reset_shared_state().await;
}

#[tokio::test]
async fn identical_idempotent_submissions_execute_once_and_changed_requests_conflict() {
    let _slot = routes::LEDGER_TEST_GATE.lock().await;
    reset_shared_state().await;
    let dir = tmp_dir("idempotent");
    let binary = fake_openscad(&dir, false);
    install_engine(binary, true).await;
    let app = server(app_with(Some(dir.clone()))).await;
    let key = "openscad-test-replay";

    let (first, second) = tokio::join!(
        post_job(app.clone(), box_request(), Some(key)),
        post_job(app.clone(), box_request(), Some(key)),
    );
    for (status, accepted, headers) in [&first, &second] {
        assert_eq!(*status, StatusCode::ACCEPTED, "{accepted}");
        assert_eq!(accepted["status"], "queued");
        assert!(headers.get("x-job-id").is_some());
    }
    assert_eq!(
        first.1, second.1,
        "same submission replays the same admission"
    );
    assert_eq!(first.2["x-job-id"], second.2["x-job-id"]);
    let bundle = first.1["bundle"].as_str().expect("bundle");
    assert_eq!(wait_terminal(&app, bundle).await["status"], "done");
    wait_idle(&app).await;
    assert_eq!(call_count(&dir), 1, "single flight executes once");

    let (status, replay, headers) = post_job(app.clone(), box_request(), Some(key)).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{replay}");
    assert_eq!(replay, first.1);
    assert_eq!(headers["x-job-id"], first.2["x-job-id"]);
    assert_eq!(call_count(&dir), 1, "settled replay does not re-execute");

    let mut changed = cylinder_request();
    changed["prop"]["segments"] = json!(48);
    let (status, body, headers) = post_job(app.clone(), changed, Some(key)).await;
    assert_rejected(
        status,
        &body,
        &headers,
        StatusCode::CONFLICT,
        "openscad_idempotency_conflict",
    );
    assert_eq!(call_count(&dir), 1);
    reset_shared_state().await;
}

#[tokio::test]
async fn a_replayed_failure_is_forgotten_so_the_next_retry_can_execute() {
    let _slot = routes::LEDGER_TEST_GATE.lock().await;
    reset_shared_state().await;
    let dir = tmp_dir("replayed-failure");
    let binary = fake_openscad(&dir, false);
    install_engine(binary.clone(), true).await;
    let config = app_with(Some(dir.clone()));
    let app = server(config.clone()).await;
    let key = "openscad-test-replayed-failure";

    let held = honkbox_residency::global()
        .try_acquire(honkbox_residency::ResourceKind::ThreeD)
        .expect("hold the 3d slot");
    admission::configure(Duration::from_secs(5));
    let pending = tokio::spawn(post_job(app.clone(), box_request(), Some(key)));
    for _ in 0..100 {
        if honkbox_residency::global()
            .stats(honkbox_residency::ResourceKind::ThreeD)
            .queue_depth
            == 1
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    assert_eq!(
        honkbox_residency::global()
            .stats(honkbox_residency::ResourceKind::ThreeD)
            .queue_depth,
        1,
        "the first request reserved its key and queued for admission"
    );
    pending.abort();
    assert!(pending.await.expect_err("aborted request").is_cancelled());
    Arc::try_unwrap(app)
        .unwrap_or_else(|_| panic!("sole server"))
        .shutdown()
        .await;
    drop(held);

    install_engine(dir.join("not-installed"), false).await;
    let app = server(config).await;
    let (status, body, headers) = post_job(&app, box_request(), Some(key)).await;
    assert_rejected(
        status,
        &body,
        &headers,
        StatusCode::NOT_IMPLEMENTED,
        "openscad_unavailable",
    );

    install_engine(binary, true).await;
    let (status, accepted, _) = post_job(app.clone(), box_request(), Some(key)).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{accepted}");
    let bundle = accepted["bundle"].as_str().expect("bundle");
    assert_eq!(wait_terminal(&app, bundle).await["status"], "done");
    wait_idle(&app).await;
    assert_eq!(call_count(&dir), 1);
    reset_shared_state().await;
}

#[tokio::test]
async fn a_failed_tool_leaves_a_terminal_record_but_no_success_artifact_or_manifest() {
    let _slot = routes::LEDGER_TEST_GATE.lock().await;
    reset_shared_state().await;
    let dir = tmp_dir("failed");
    let binary = fake_openscad(&dir, true);
    install_engine(binary, true).await;
    let app = server(app_with(Some(dir.clone()))).await;
    let (status, accepted, _) = post_job(app.clone(), box_request(), None).await;
    assert_eq!(status, StatusCode::ACCEPTED, "{accepted}");
    let bundle = accepted["bundle"].as_str().expect("bundle");

    let terminal = wait_terminal(&app, bundle).await;
    assert_eq!(terminal["status"], "failed", "{terminal}");
    assert!(
        terminal["error"]
            .as_str()
            .is_some_and(|error| !error.is_empty()),
        "{terminal}"
    );
    wait_idle(&app).await;
    assert_eq!(
        content(&app, bundle, "manifest.json").await.0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        content(&app, bundle, "output.stl").await.0,
        StatusCode::NOT_FOUND
    );
    let digest = artifacts::hex_lower(&Sha256::digest(fixture_stl()));
    assert_eq!(
        get(app.clone(), &format!("/v1/artifacts/{digest}/bytes"))
            .await
            .0,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        get(app, &format!("/v1/jobs/{bundle}/bundle.zip")).await.0,
        StatusCode::OK
    );
    reset_shared_state().await;
}

#[tokio::test]
async fn capabilities_advertise_the_route_limits_and_probed_tool_honestly() {
    let _slot = routes::LEDGER_TEST_GATE.lock().await;
    reset_shared_state().await;
    let dir = tmp_dir("capabilities");
    let app = server(app_with(Some(dir.clone()))).await;

    let doc = get_json(app.clone(), "/v1/capabilities").await;
    assert_eq!(doc["features"]["openscad"], false);
    let row = doc["queue"]["kinds"]
        .as_array()
        .expect("queue kinds")
        .iter()
        .find(|row| row["kind"] == "3d")
        .expect("3d queue row");
    assert_eq!(row["reserved"], false);
    let limits = doc["openscad_limits"].as_object().expect("openscad limits");
    assert_eq!(limits["max_output_bytes"], 67_108_864);
    assert_eq!(limits["default_timeout_secs"], 120);
    assert_eq!(limits["max_timeout_secs"], 600);
    assert_eq!(limits["min_dimension_mm"], 0.1);
    assert_eq!(limits["max_dimension_mm"], 1000.0);
    assert_eq!(limits["min_segments"], 3);
    assert_eq!(limits["max_segments"], 256);
    let missing = doc["external_tools"]["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .find(|tool| tool["id"] == "openscad")
        .expect("OpenSCAD tool row");
    assert_eq!(missing["available"], false);
    assert_eq!(missing["unavailable"], "not installed");
    assert_eq!(missing["capabilities"], json!([]));

    let binary = fake_openscad(&dir, false);
    install_engine(binary, true).await;
    let doc = get_json(app.clone(), "/v1/capabilities").await;
    assert_eq!(doc["features"]["openscad"], true);
    let available = doc["external_tools"]["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .find(|tool| tool["id"] == "openscad")
        .expect("OpenSCAD tool row");
    assert_eq!(available["available"], true);
    assert_eq!(available["version"], ENGINE_VERSION);
    assert_eq!(available["capabilities"], json!(["parametric_mesh"]));
    assert_eq!(available["unavailable"], Value::Null);
    let (status, _, body) = get(
        app,
        "/v1/external-tools/openscad?capability=parametric_mesh",
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    reset_shared_state().await;
}
