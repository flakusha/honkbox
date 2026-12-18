//! `POST /v1/jobs/comfyui` first slice (FEAT-comfyui-workflow-pipeline):
//! bounded template admission, local class preflight, typed slot execution
//! against a fake ComfyUI server, targeted cancel, and bounded event replay.
//!
//! No real external process and no shared port: every test owns its data
//! dir, registry, artifact store and loopback listener.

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
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use honkbox_api_types::{JobEventType, ModelCatalog};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use jobs_registry::{JobKind, Registry};
use reqwest::StatusCode;
use salvo::http::ResBody;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

/// One pre-cleaned data dir per test name and pid.
fn tmp_dir(name: &str) -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-comfy-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create test data dir");
    dir
}

/// No GPU slot, no engine: only the typed job seam is under test.
fn app_config(data_dir: Option<PathBuf>) -> AppConfig {
    AppConfig {
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(std::sync::RwLock::new(Arc::new(ModelCatalog {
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
            config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
    }
}

/// Operator-authored immutable template fixture; forbidden classes are
/// operator-enumerated and must be disjoint from the required graph classes.
fn template_manifest(forbidden: Vec<&str>) -> Value {
    json!({
        "runtime_policy": {
            "auto_install": false,
            "runtime_fetch": false
        },
        "class_types": ["CLIPTextEncode", "KSampler", "SaveImage"],
        "templates": [{
            "id": "txt2img-basic",
            "version": "1",
            "required_class_types": ["CLIPTextEncode", "KSampler", "SaveImage"],
            "forbidden_class_types": forbidden,
            "api_graph": {
                "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "unchanged"}},
                "9": {"class_type": "KSampler", "inputs": {"seed": 0, "text_input": ["7", 0]}},
                "12": {"class_type": "SaveImage", "inputs": {"images": ["9", 0]}}
            },
            "slots": [
                {"name": "prompt", "node": "7", "input": "text", "kind": "text", "required": true},
                {"name": "seed", "node": "9", "input": "seed", "kind": "u64", "required": true}
            ],
            "outputs": [{"node": "12", "media_key": "images", "ext": "png"}]
        }]
    })
}

fn write_manifest(root: &PathBuf, manifest: Value) {
    let dir = root.join("comfy_workflows");
    std::fs::create_dir_all(&dir).expect("template dir");
    std::fs::write(
        dir.join("templates.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .expect("write template");
}

fn write_template(root: &PathBuf) {
    write_manifest(root, template_manifest(Vec::new()));
}

fn job_request() -> Value {
    json!({
        "template_id": "txt2img-basic",
        "template_version": "1",
        "slots": {
            "prompt": {"kind": "text", "value": "a lighthouse"},
            "seed": {"kind": "u64", "value": 42}
        }
    })
}

/// Fake `/object_info/{class}` catalog response. `Missing` models a partial
/// catalog where one class is absent (`{}`), while `Empty` models a whole
/// empty catalog.
#[derive(Clone, Copy)]
enum ObjectInfo {
    Present,
    Missing(&'static str),
    Empty,
    HttpError,
    Truncated,
    WrongType,
    WrongValue,
    WrongKey,
}

fn http_response(status: &str, content_type: &str, body: &[u8]) -> Vec<u8> {
    let mut out = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    out.extend_from_slice(body);
    out
}

fn head_end(buffer: &[u8]) -> Option<usize> {
    buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|at| at + 4)
}

/// One bounded request/response on a fake loopback connection.
async fn serve_one(
    mut socket: tokio::net::TcpStream,
    requests: Arc<Mutex<Vec<String>>>,
    script: &Script,
    history_delay_ms: u64,
    catalog: ObjectInfo,
) {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    let mut scratch = [0u8; 4096];
    let mut buffer = Vec::new();
    let end = loop {
        match socket.read(&mut scratch).await {
            Ok(0) | Err(_) => return,
            Ok(count) => {
                buffer.extend_from_slice(&scratch[..count]);
                if let Some(end) = head_end(&buffer) {
                    break end;
                }
                if buffer.len() > 128 * 1024 {
                    return;
                }
            }
        }
    };
    let head = String::from_utf8_lossy(&buffer[..end]).into_owned();
    let mut lines = head.lines();
    let first = lines.next().unwrap_or_default();
    let mut words = first.split_whitespace();
    let method = words.next().unwrap_or("").to_owned();
    let target = words.next().unwrap_or("").to_owned();
    let length = lines
        .filter_map(|line| line.split_once(':'))
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = buffer[end..].to_vec();
    while body.len() < length && body.len() < 16 * 1024 * 1024 {
        match socket.read(&mut scratch).await {
            Ok(0) | Err(_) => break,
            Ok(count) => body.extend_from_slice(&scratch[..count]),
        }
    }
    // A submitted graph is logged whole: tests assert on what was sent.
    let shown = if target == "/prompt" {
        body.len()
    } else {
        body.len().min(512)
    };
    let excerpt = String::from_utf8_lossy(&body[..shown]);
    requests
        .lock()
        .expect("request log")
        .push(format!("{method} {target} {excerpt}"));
    let path = target.split('?').next().unwrap_or("");
    let response = if method == "POST" && path == "/prompt" {
        http_response(
            "200 OK",
            "application/json",
            br#"{"prompt_id":"fake","number":1}"#,
        )
    } else if method == "GET" && path.starts_with("/object_info/") {
        let class = path["/object_info/".len()..].to_owned();
        match catalog {
            ObjectInfo::Present => http_response(
                "200 OK",
                "application/json",
                &serde_json::to_vec(&json!({ (class): {"input": {}} })).unwrap(),
            ),
            ObjectInfo::Missing(absent) if class == absent => {
                http_response("200 OK", "application/json", b"{}")
            }
            ObjectInfo::Missing(_) => http_response(
                "200 OK",
                "application/json",
                &serde_json::to_vec(&json!({ (class): {"input": {}} })).unwrap(),
            ),
            ObjectInfo::Empty => http_response("200 OK", "application/json", b"{}"),
            ObjectInfo::HttpError => {
                http_response("500 Internal Server Error", "text/plain", b"bad catalog")
            }
            ObjectInfo::Truncated => {
                http_response("200 OK", "application/json", br#"{"CLIPTextEncode:"#)
            }
            ObjectInfo::WrongType => http_response("200 OK", "application/json", b"[]"),
            ObjectInfo::WrongValue => {
                http_response("200 OK", "application/json", br#"{"CLIPTextEncode": null}"#)
            }
            ObjectInfo::WrongKey => http_response(
                "200 OK",
                "application/json",
                br#"{"OtherClass": {"input": {}}}"#,
            ),
        }
    } else if method == "GET" && path.starts_with("/history/") {
        tokio::time::sleep(Duration::from_millis(history_delay_ms)).await;
        let id = &path["/history/".len()..];
        let value = json!({
            id: {
                "status": {"status_str": "success", "completed": true},
                "outputs": script.outputs
            }
        });
        http_response(
            "200 OK",
            "application/json",
            &serde_json::to_vec(&value).unwrap(),
        )
    } else if method == "GET" && path == "/view" {
        let filename = target
            .split_once('?')
            .map_or("", |(_, query)| query)
            .split('&')
            .find_map(|pair| pair.strip_prefix("filename="))
            .unwrap_or_default();
        let bytes = (script.views)(filename);
        http_response("200 OK", "image/png", &bytes)
    } else if method == "POST" && path == "/upload/image" {
        let text = String::from_utf8_lossy(&body);
        let name = text
            .split("filename=\"")
            .nth(1)
            .and_then(|part| part.split('"').next())
            .unwrap_or("comfy_unknown.png")
            .to_owned();
        let value = json!({"name": name, "subfolder": "", "type": "input"});
        http_response(
            "200 OK",
            "application/json",
            &serde_json::to_vec(&value).unwrap(),
        )
    } else if method == "POST" && (path == "/queue" || path == "/interrupt") {
        http_response("200 OK", "application/json", b"{}")
    } else {
        http_response("404 Not Found", "text/plain", b"not found")
    };
    let _ = socket.write_all(&response).await;
}

/// `/view` reply for one requested file name.
type View = Arc<dyn Fn(&str) -> Vec<u8> + Send + Sync>;

/// What the fake reports under `/history/{id}` and serves under `/view`.
/// Map-set templates declare one output node per map and need distinct
/// files, so the reply is scripted instead of one fixed body.
#[derive(Clone)]
struct Script {
    outputs: Value,
    views: View,
}

impl Script {
    /// The first-slice fixture: one image under node `12`, one fixed body.
    fn single() -> Self {
        Self {
            outputs: json!({"12": {"images": [
                {"filename": "render.png", "subfolder": "", "type": "output"}
            ]}}),
            views: Arc::new(|_| b"known-output".to_vec()),
        }
    }
}

/// Loopback fake ComfyUI: one OS-assigned port, owned task, deterministic
/// Drop. No bind-then-release, no detached infinite fixture thread.
struct FakeComfy {
    addr: std::net::SocketAddr,
    requests: Arc<Mutex<Vec<String>>>,
    task: tokio::task::JoinHandle<()>,
}

impl FakeComfy {
    async fn start(script: Script, history_delay_ms: u64, catalog: ObjectInfo) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("fake comfy listener");
        let addr = listener.local_addr().expect("fake comfy addr");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = requests.clone();
        let task = tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    break;
                };
                let seen = seen.clone();
                let script = script.clone();
                tokio::spawn(async move {
                    serve_one(socket, seen, &script, history_delay_ms, catalog).await;
                });
            }
        });
        Self {
            addr,
            requests,
            task,
        }
    }

    fn base(&self) -> String {
        format!("http://{}", self.addr)
    }

    fn requests(&self) -> Vec<String> {
        self.requests.lock().expect("request log").clone()
    }
}

impl Drop for FakeComfy {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct Fixture {
    config: AppConfig,
    registry: Registry,
    artifacts: artifacts::Registry,
    client: reqwest::Client,
    fake: FakeComfy,
    data_dir: PathBuf,
}

async fn fixture(name: &str, history_delay_ms: u64, catalog: ObjectInfo) -> Fixture {
    fixture_with_manifest(
        name,
        history_delay_ms,
        catalog,
        template_manifest(Vec::new()),
    )
    .await
}

async fn fixture_with_manifest(
    name: &str,
    history_delay_ms: u64,
    catalog: ObjectInfo,
    manifest: Value,
) -> Fixture {
    fixture_with_script(name, history_delay_ms, catalog, manifest, Script::single()).await
}

/// A fixture whose fake answers `/history` and `/view` from `script`.
async fn fixture_with_script(
    name: &str,
    history_delay_ms: u64,
    catalog: ObjectInfo,
    manifest: Value,
    script: Script,
) -> Fixture {
    let data_dir = tmp_dir(name);
    write_manifest(&data_dir, manifest);
    let config = app_config(Some(data_dir.clone()));
    let artifacts =
        artifacts::Registry::new(Some(data_dir.clone()), config::DEFAULT_ARTIFACT_MAX_BYTES);
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("http client");
    let fake = FakeComfy::start(script, history_delay_ms, catalog).await;
    Fixture {
        config,
        registry: Registry::default(),
        artifacts,
        client,
        fake,
        data_dir,
    }
}

fn deps<'a>(fixture: &'a Fixture) -> routes::apps::ComfyWorkflowDeps<'a> {
    routes::apps::ComfyWorkflowDeps {
        config: &fixture.config,
        registry: &fixture.registry,
        artifacts: &fixture.artifacts,
        client: &fixture.client,
        upstream: fixture.fake.base(),
    }
}

fn body_of(response: salvo::http::Response) -> (StatusCode, String, String) {
    let status = StatusCode::from_u16(
        response
            .status_code
            .map(|code| code.as_u16())
            .unwrap_or(500),
    )
    .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
    let job_id = response
        .headers()
        .get("x-job-id")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_owned();
    let bytes = match response.body {
        ResBody::Once(bytes) => bytes.to_vec(),
        _ => Vec::new(),
    };
    (status, String::from_utf8_lossy(&bytes).into_owned(), job_id)
}

/// The apps/comfy error contract is the documented OpenAI JSON envelope:
/// parse the body and return the inner `error` object after asserting the
/// envelope shape (`error` key with `message` and `type` present).
fn error_envelope(text: &str) -> Value {
    let body: Value =
        serde_json::from_str(text).expect("error body parses as the JSON OpenAI envelope");
    let error = body
        .get("error")
        .expect("envelope carries the `error` object");
    assert!(
        error.get("message").is_some(),
        "envelope carries `error.message`: {text}"
    );
    assert!(
        error.get("type").is_some(),
        "envelope carries `error.type`: {text}"
    );
    error.clone()
}

/// Accepted template: 202, one prompt, an artifact, an atomic bundle and
/// the full lifecycle event vocabulary with the `comfy_workflow` label.
#[tokio::test]
async fn accepted_template_completes() {
    let fixture = fixture("accepted", 0, ObjectInfo::Present).await;
    let mut live = fixture.registry.subscribe();
    let body = serde_json::to_vec(&job_request()).unwrap();
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, job_id) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED, "accepted workflow: {text}");
    assert!(job_id.starts_with("job_"), "X-Job-Id: {job_id}");
    let accepted: Value = serde_json::from_str(&text).expect("accepted body");
    assert_eq!(accepted["status"], "ready");
    let bundle = accepted["bundle"].as_str().expect("bundle id");
    assert_ne!(bundle.len(), 0);
    let requests = fixture.fake.requests();
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.starts_with("POST /prompt"))
            .count(),
        1
    );
    for class in ["CLIPTextEncode", "KSampler", "SaveImage"] {
        assert!(
            requests
                .iter()
                .any(|request| request.starts_with(&format!("GET /object_info/{class}"))),
            "targeted object_info preflight for {class}"
        );
    }
    assert!(
        !requests
            .iter()
            .any(|request| request.starts_with("GET /object_info "))
    );
    assert!(
        requests
            .iter()
            .any(|request| request.starts_with("GET /view"))
    );
    assert!(
        !requests
            .iter()
            .any(|request| request.starts_with("POST /queue"))
    );
    for forbidden_path in [
        "pip", "git", "manager", "install", "registry", "download", "fetch",
    ] {
        assert!(
            !requests
                .iter()
                .any(|request| request.to_ascii_lowercase().contains(forbidden_path)),
            "request log must never hit {forbidden_path}: {requests:?}"
        );
    }

    let sha = jobs::determinism::sha256_hex(b"known-output");
    assert!(
        fixture.artifacts.stored_blob(&sha).is_some(),
        "artifact committed"
    );
    let manifest_path = fixture
        .data_dir
        .join("jobs")
        .join(bundle)
        .join("manifest.json");
    let manifest = std::fs::read(&manifest_path).expect("manifest last");
    let text = String::from_utf8_lossy(&manifest);
    let value: Value = serde_json::from_str(&text).expect("manifest JSON");
    assert!(value.get("graph").is_none(), "no raw graph in manifest");
    assert!(!text.contains("127.0.0.1"), "no upstream path in manifest");
    let visibility = value["class_visibility"]
        .as_array()
        .expect("visibility only");
    assert_eq!(visibility.len(), 3);
    assert!(visibility.iter().all(|entry| entry["visible"] == true));
    assert!(
        value
            .as_object()
            .expect("manifest object")
            .keys()
            .all(|key| {
                !key.contains("pack") && !key.contains("provenance") && !key.contains("approval")
            })
    );
    assert!(!text.contains("provenance"), "no provenance claim");
    assert!(
        fixture
            .data_dir
            .join("jobs")
            .join(bundle)
            .join("comfy_12_0.png")
            .exists()
    );

    let mut events = Vec::new();
    while let Ok(event) = live.try_recv() {
        events.push(event);
    }
    let kinds: Vec<&str> = events.iter().map(|event| event.event.label()).collect();
    assert!(kinds.contains(&"job_registered"));
    assert!(kinds.contains(&"job_progress"));
    assert!(kinds.contains(&"job_result"));
    assert!(kinds.contains(&"job_finished"));
    assert!(events.iter().all(|event| event.kind == "comfy_workflow"));
    assert!(
        fixture.registry.list().is_empty(),
        "guard dropped on every return path"
    );
}

/// Honest absence: `{}` from a targeted lookup names the missing class in a
/// 501 before `/prompt`, with no job and no bundle.
async fn assert_honest_absence(name: &str, catalog: ObjectInfo, expected_class: &str) {
    let fixture = fixture(name, 0, catalog).await;
    let body = serde_json::to_vec(&job_request()).unwrap();
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, job_id) = body_of(response);
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert!(
        text.contains(expected_class),
        "501 must name the absent class {expected_class}: {text}"
    );
    assert!(job_id.is_empty(), "rejected request has no X-Job-Id");
    let requests = fixture.fake.requests();
    assert!(
        requests
            .iter()
            .any(|request| request.starts_with(&format!("GET /object_info/{expected_class}")))
    );
    assert!(
        !requests
            .iter()
            .any(|request| request.starts_with("POST /prompt"))
    );
    assert_eq!(fixture.registry.list().len(), 0);
    assert!(!fixture.data_dir.join("jobs").exists());
}

#[tokio::test]
async fn absent_class_is_named_501_before_prompt() {
    assert_honest_absence("absent-class", ObjectInfo::Missing("KSampler"), "KSampler").await;
}

#[tokio::test]
async fn empty_catalog_is_named_501_before_prompt() {
    assert_honest_absence("empty-catalog", ObjectInfo::Empty, "CLIPTextEncode").await;
}

/// Faulty catalogs (non-200, truncated JSON, wrong type/value) are 502, not
/// a claim that the class is absent, and never reach `/prompt`.
async fn assert_faulty_catalog(name: &str, catalog: ObjectInfo) {
    let fixture = fixture(name, 0, catalog).await;
    let body = serde_json::to_vec(&job_request()).unwrap();
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, job_id) = body_of(response);
    assert_eq!(status, StatusCode::BAD_GATEWAY, "faulty catalog: {text}");
    assert!(job_id.is_empty(), "rejected request has no X-Job-Id");
    let requests = fixture.fake.requests();
    assert!(
        requests
            .iter()
            .any(|request| request.starts_with("GET /object_info/"))
    );
    assert!(
        !requests
            .iter()
            .any(|request| request.starts_with("POST /prompt"))
    );
    assert_eq!(fixture.registry.list().len(), 0);
    assert!(!fixture.data_dir.join("jobs").exists());
}

#[tokio::test]
async fn faulty_catalogs_are_502_before_prompt() {
    for (name, catalog) in [
        ("http-error", ObjectInfo::HttpError),
        ("truncated-json", ObjectInfo::Truncated),
        ("wrong-type", ObjectInfo::WrongType),
        ("wrong-value-type", ObjectInfo::WrongValue),
        ("wrong-key", ObjectInfo::WrongKey),
    ] {
        assert_faulty_catalog(name, catalog).await;
    }
}

/// A class visible upstream but forbidden by the operator is rejected at
/// load; visibility never grants policy approval.
#[tokio::test]
async fn forbidden_class_is_rejected_at_load() {
    let fixture = fixture_with_manifest(
        "forbidden",
        0,
        ObjectInfo::Present,
        template_manifest(vec!["KSampler"]),
    )
    .await;
    let body = serde_json::to_vec(&job_request()).unwrap();
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, job_id) = body_of(response);
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(text.contains("KSampler"), "forbidden class named: {text}");
    assert_eq!(job_id.len(), 0);
    assert!(
        fixture.fake.requests().is_empty(),
        "no upstream before load check"
    );
}

/// Cancel during execution: only the exact prompt id is targeted.
#[tokio::test]
async fn cancelled_job_sends_targeted_requests() {
    let fixture = Arc::new(fixture("cancel", 250, ObjectInfo::Present).await);
    let runner = fixture.clone();
    let task = tokio::spawn(async move {
        let deps = deps(&runner);
        let body = serde_json::to_vec(&job_request()).unwrap();
        routes::apps::run_comfy_workflow(&deps, &body).await
    });
    let mut job_id = String::new();
    for _ in 0..100 {
        if let Some(entry) = fixture.registry.list().first() {
            job_id = entry.id.clone();
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(!job_id.is_empty(), "job registered before upstream work");
    assert!(fixture.registry.cancel(&job_id).is_some());
    let response = tokio::time::timeout(Duration::from_secs(10), task)
        .await
        .expect("worker finishes")
        .expect("worker task");
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED);
    assert!(text.contains("cancelled"), "honest terminal status: {text}");
    let requests = fixture.fake.requests();
    assert!(
        requests
            .iter()
            .any(|request| request.starts_with("POST /queue") && request.contains("\"delete\""))
    );
    assert!(
        requests
            .iter()
            .any(|request| request.starts_with("POST /interrupt")
                && request.contains("\"prompt_id\""))
    );
    assert!(!requests.iter().any(|request| request.contains("/free")));
    let events = fixture.registry.replay_since(0).expect("replay window");
    assert!(
        events
            .iter()
            .any(|event| event.event == JobEventType::Cancelled && event.cancelled)
    );
    assert!(
        events
            .iter()
            .any(|event| event.event == JobEventType::Finished && event.cancelled)
    );
}

/// Bounded replay: a stale cursor gets an honest gap marker, a fresh
/// cursor replays only the tail; no unbounded history is retained.
#[test]
fn bounded_event_replay() {
    let registry = Registry::default();
    let mut guards = Vec::new();
    for _ in 0..20 {
        guards.push(registry.register(JobKind::ComfyUiWorkflow, None, true));
    }
    let cursor = registry
        .replay_since(0)
        .expect("small history is retained")
        .last()
        .expect("events exist")
        .seq;
    for _ in 0..320 {
        guards.push(registry.register(JobKind::ComfyUiWorkflow, None, true));
    }
    drop(guards);
    assert!(
        registry.replay_since(cursor).is_err(),
        "stale cursor must not replay silently"
    );
    let tail = registry.replay_since(638).expect("fresh cursor");
    assert!(
        !tail.is_empty() && tail.len() <= 256,
        "bounded tail: {}",
        tail.len()
    );
    assert!(tail.iter().all(|event| event.kind == "comfy_workflow"));
    assert!(
        tail.iter()
            .any(|event| event.event == JobEventType::Finished)
    );
}

/// Deterministic validation: required sets must equal the graph, forbidden
/// sets must be disjoint, and every named rejection fails at load.
#[test]
fn template_validation_is_deterministic_and_named() {
    let root = tmp_dir("validation");
    write_template(&root);
    let bytes = std::fs::read(root.join("comfy_workflows/templates.json")).unwrap();
    let one = routes::apps::WorkflowTemplates::parse(&bytes).expect("valid template");
    let two = routes::apps::WorkflowTemplates::parse(&bytes).expect("valid template");
    let first = one.get("txt2img-basic", "1").expect("template");
    let second = two.get("txt2img-basic", "1").expect("template");
    assert_eq!(first.graph_sha256(), second.graph_sha256());
    assert_eq!(first.class_count(), 3);

    let mut undeclared = template_manifest(Vec::new());
    undeclared["class_types"] = json!(["KSampler", "SaveImage"]);
    let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&undeclared).unwrap())
        .expect_err("undeclared required class at load");
    assert!(format!("{error:?}").contains("CLIPTextEncode"));

    let mut mismatch = template_manifest(Vec::new());
    mismatch["templates"][0]["required_class_types"] = json!(["CLIPTextEncode", "KSampler"]);
    let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&mismatch).unwrap())
        .expect_err("required set mismatch at load");
    assert!(format!("{error:?}").contains("do not match"));

    let forbidden = template_manifest(vec!["KSampler"]);
    let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&forbidden).unwrap())
        .expect_err("forbidden class at load");
    assert!(format!("{error:?}").contains("KSampler"));

    let mut empty_class = template_manifest(Vec::new());
    empty_class["templates"][0]["api_graph"]["7"]["class_type"] = json!("");
    let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&empty_class).unwrap())
        .expect_err("empty class_type at load");
    assert!(format!("{error:?}").contains("MalformedClass"));
}

/// Runtime policy must assert `auto_install: false` and `runtime_fetch: false`,
/// and slot schemas must reject URL/path kinds before any template can load.
#[test]
fn runtime_policy_and_slot_kinds_fail_closed_at_load() {
    let mut missing_policy = template_manifest(Vec::new());
    missing_policy
        .as_object_mut()
        .expect("manifest object")
        .remove("runtime_policy");
    let error =
        routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&missing_policy).unwrap())
            .expect_err("missing runtime_policy must fail load");
    assert!(format!("{error:?}").contains("Invalid"), "{error:?}");

    for (auto_install, runtime_fetch) in [(true, false), (false, true), (true, true)] {
        let mut manifest = template_manifest(Vec::new());
        manifest["runtime_policy"] = json!({
            "auto_install": auto_install,
            "runtime_fetch": runtime_fetch
        });
        let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&manifest).unwrap())
            .expect_err("non-false runtime_policy must fail load");
        assert!(
            format!("{error:?}").contains("DisallowedRuntimePolicy"),
            "{error:?}"
        );
    }

    for disallowed_kind in ["url", "path"] {
        let mut manifest = template_manifest(Vec::new());
        manifest["templates"][0]["slots"][0]["kind"] = json!(disallowed_kind);
        let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&manifest).unwrap())
            .expect_err("url/path slot kinds must fail load");
        assert!(
            format!("{error:?}").contains("unknown slot kind"),
            "{error:?}"
        );
    }
}

/// Runtime policy rejection happens before any upstream call or job creation.
#[tokio::test]
async fn disallowed_runtime_policy_is_rejected_before_upstream() {
    let mut manifest = template_manifest(Vec::new());
    manifest["runtime_policy"]["runtime_fetch"] = json!(true);
    let fixture = fixture_with_manifest("bad-policy", 0, ObjectInfo::Present, manifest).await;
    let body = serde_json::to_vec(&job_request()).unwrap();
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, job_id) = body_of(response);
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        text.contains("runtime_policy"),
        "error names runtime_policy: {text}"
    );
    assert_eq!(job_id.len(), 0);
    assert!(
        fixture.fake.requests().is_empty(),
        "no upstream request when runtime_policy fails closed"
    );
}

/// Operator-install curated manifest: offline parse, five id/version pairs,
/// image-only outputs and an `UNKNOWN` marker only where a third-party node
/// is still unverified.
#[test]
fn curated_manifest_shard_is_valid_offline() {
    const MANIFEST: &[u8] = include_bytes!("../assets/comfy_workflows/templates.json");
    let registry =
        routes::apps::WorkflowTemplates::parse(MANIFEST).expect("curated manifest parses");

    let mut unknown = Vec::new();
    for (id, version) in [
        ("ambient-loop", "1"),
        ("sfx-spot", "1"),
        ("image-to-pbr-marigold", "1"),
        ("texture-tileable-pbr", "1"),
        ("texture-image-to-pbr", "1"),
    ] {
        let template = registry
            .get(id, version)
            .unwrap_or_else(|| panic!("missing curated template {id}/{version}"));
        assert!(
            !template.outputs.is_empty(),
            "{id}/{version} has no outputs"
        );
        for output in &template.outputs {
            let audio = id == "ambient-loop" || id == "sfx-spot";
            assert_eq!(
                (output.media_key.as_str(), output.ext.as_str()),
                if audio {
                    ("audio", "flac")
                } else {
                    ("images", "png")
                },
                "{id}/{version} output"
            );
        }
        for class in &template.required {
            if class.starts_with("UNKNOWN_") {
                unknown.push(format!("{id}/{class}"));
            }
        }
    }
    assert!(
        unknown.is_empty(),
        "no placeholder class names ship: {unknown:?}"
    );
}

/// A structurally valid PNG header: signature, `IHDR` with its 13 data
/// bytes and a zeroed CRC. Enough for a header probe; nothing decodes here.
fn png_header(width: u32, height: u32, depth: u8) -> Vec<u8> {
    let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13];
    bytes.extend_from_slice(b"IHDR");
    bytes.extend_from_slice(&width.to_be_bytes());
    bytes.extend_from_slice(&height.to_be_bytes());
    bytes.extend_from_slice(&[depth, 2, 0, 0, 0, 0, 0, 0, 0]);
    bytes
}

/// The two curated texture templates are pinned map sets: the shipped lock
/// names each template's canonical graph digest, every output carries a
/// distinct PBR role, and both pass the landed map-set rules at load.
#[test]
fn texture_templates_are_pinned_map_sets() {
    const MANIFEST: &[u8] = include_bytes!("../assets/comfy_workflows/templates.json");
    const LOCK: &[u8] = include_bytes!("../assets/comfy_workflows/templates.lock.json");
    let registry =
        routes::apps::WorkflowTemplates::parse(MANIFEST).expect("curated manifest parses");
    let lock: Value = serde_json::from_slice(LOCK).expect("lock JSON");
    let mut pinned = Vec::new();
    for entry in lock["templates"].as_array().expect("pinned templates") {
        let id = entry["id"].as_str().expect("template id");
        let template = registry
            .get(id, entry["version"].as_str().expect("version"))
            .unwrap_or_else(|| panic!("{id} is not shipped"));
        assert_eq!(
            template.graph_sha256(),
            entry["graph_sha256"].as_str().expect("digest"),
            "{id}: the lock digest is stale"
        );
        if !id.starts_with("texture-") {
            continue;
        }
        let roles: Vec<&str> = template
            .map_set
            .as_ref()
            .unwrap_or_else(|| panic!("{id} is not a map set"))
            .iter()
            .copied()
            .map(honkbox_external_tools::MapRole::as_str)
            .collect();
        assert_eq!(
            roles,
            ["albedo", "normal", "rough", "metal", "height"],
            "{id} map roles"
        );
        pinned.push(id.to_owned());
    }
    pinned.sort();
    assert_eq!(pinned, ["texture-image-to-pbr", "texture-tileable-pbr"]);
}

/// Map roles are a load-time contract: a role must be known, must cover
/// every output, may not be listed twice, and a map output is always PNG.
#[test]
fn map_roles_must_be_known_complete_and_distinct() {
    let mut unknown = template_manifest(Vec::new());
    unknown["templates"][0]["outputs"] =
        json!([{"node": "12", "media_key": "images", "ext": "png", "role": "specular"}]);
    let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&unknown).unwrap())
        .expect_err("unknown role at load");
    assert!(
        format!("{error:?}").contains("unknown map role"),
        "{error:?}"
    );

    let mut partial = template_manifest(Vec::new());
    partial["templates"][0]["outputs"] = json!([
        {"node": "12", "media_key": "images", "ext": "png", "role": "albedo"},
        {"node": "9", "media_key": "images", "ext": "png"}
    ]);
    let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&partial).unwrap())
        .expect_err("partial tagging at load");
    assert!(
        format!("{error:?}").contains("map roles must cover every output"),
        "{error:?}"
    );

    let mut duplicate = template_manifest(Vec::new());
    duplicate["templates"][0]["outputs"] = json!([
        {"node": "12", "media_key": "images", "ext": "png", "role": "albedo"},
        {"node": "9", "media_key": "images", "ext": "png", "role": "albedo"}
    ]);
    let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&duplicate).unwrap())
        .expect_err("duplicate role at load");
    assert!(
        format!("{error:?}").contains("duplicate map role"),
        "{error:?}"
    );

    let mut jpeg = template_manifest(Vec::new());
    jpeg["templates"][0]["outputs"] = json!([
        {"node": "12", "media_key": "images", "ext": "jpg", "role": "albedo"}
    ]);
    assert!(
        routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&jpeg).unwrap()).is_err(),
        "a map output is always PNG"
    );
}

/// The shipped `texture-image-to-pbr` manifest against a fake that reports
/// one PNG per declared map node (`4`, `5`, `6`, `7`, `9`), each served by
/// `/view` under its own file name.
async fn map_set_fixture(
    name: &str,
    view: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static,
) -> Fixture {
    const MANIFEST: &[u8] = include_bytes!("../assets/comfy_workflows/templates.json");
    let mut manifest: Value = serde_json::from_slice(MANIFEST).expect("curated manifest JSON");
    // The shipped checkpoint name is a placeholder: stage a fixture weight
    // and name it, so the CHORD template pins instead of staying open.
    let checkpoint = safetensors_fixture("fixture-chord", b"chord-weights");
    let stage_dir = tmp_dir(&format!("{name}-stage"));
    stage(
        &stage_dir,
        &[("checkpoints/fixture-chord.safetensors", &checkpoint)],
    );
    for template in manifest["templates"].as_array_mut().expect("templates") {
        if template["id"] == "texture-image-to-pbr" {
            template["api_graph"]["2"]["inputs"]["ckpt_name"] =
                json!("checkpoints/fixture-chord.safetensors");
        }
    }
    let outputs: serde_json::Map<String, Value> = ["4", "5", "6", "7", "9"]
        .into_iter()
        .enumerate()
        .map(|(index, node)| {
            (
                node.to_owned(),
                json!({"images": [
                    {"filename": format!("map{index}.png"), "subfolder": "", "type": "output"}
                ]}),
            )
        })
        .collect();
    let mut fixture = fixture_with_script(
        name,
        0,
        ObjectInfo::Present,
        manifest,
        Script {
            outputs: Value::Object(outputs),
            views: Arc::new(view),
        },
    )
    .await;
    fixture.config.roots.comfyui_dirs = vec![stage_dir];
    fixture
}

/// The request for the CHORD map set: pinned to the shipped digest, driven
/// by one uploaded image artifact.
fn map_set_request(fixture: &Fixture, artifact: &[u8]) -> Vec<u8> {
    let templates =
        routes::apps::WorkflowTemplates::load(Some(&fixture.data_dir), &fixture.config.roots)
            .expect("pinned CHORD template");
    let pin = templates
        .get("texture-image-to-pbr", "1")
        .expect("texture-image-to-pbr")
        .graph_sha256()
        .to_owned();
    let sha = jobs::determinism::sha256_hex(artifact);
    serde_json::to_vec(&json!({
        "template_id": "texture-image-to-pbr",
        "template_version": "1",
        "template_sha256": pin,
        "slots": {"image": {"kind": "artifact", "value": {"sha256": sha}}}
    }))
    .expect("request JSON")
}

/// A map-set template is held to the landed PBR rules before the manifest:
/// every map is a PNG of one size, and the bundle records each map's role,
/// colorspace, dimensions and hash plus the AO map neither node estimates.
#[tokio::test]
async fn map_set_outputs_pass_pbr_validation_into_the_bundle() {
    let fixture = map_set_fixture("map-set-pass", |_| png_header(16, 16, 8)).await;
    let source = png_header(16, 16, 8);
    fixture
        .artifacts
        .put_bytes(&source, "image/png")
        .expect("source artifact");
    let body = map_set_request(&fixture, &source);
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED, "map set accepted: {text}");
    let accepted: Value = serde_json::from_str(&text).expect("accepted body");
    assert_eq!(accepted["status"], "ready");
    let bundle = fixture
        .data_dir
        .join("jobs")
        .join(accepted["bundle"].as_str().expect("bundle id"));
    let manifest: Value = serde_json::from_slice(
        &std::fs::read(bundle.join("manifest.json")).expect("manifest last"),
    )
    .expect("manifest JSON");
    assert_eq!(
        manifest["pbr_map_set"]["missing_required_maps"],
        json!(["ao"]),
        "AO is not estimated: reported, never claimed"
    );
    assert_eq!(
        manifest["pbr_map_set"]["bit_depth_unvalidated"],
        json!([]),
        "PNG depths were read from the headers"
    );
    let rows = manifest["outputs"].as_array().expect("output rows");
    assert_eq!(rows.len(), 5);
    let roles: Vec<&str> = rows
        .iter()
        .map(|row| row["role"].as_str().expect("tagged role"))
        .collect();
    assert_eq!(roles, ["albedo", "normal", "rough", "metal", "height"]);
    for row in rows {
        assert_eq!(row["width"], 16);
        assert_eq!(row["height"], 16);
        let expected = if row["role"] == "albedo" {
            "srgb"
        } else {
            "linear"
        };
        assert_eq!(row["colorspace"], expected);
        assert_eq!(row["sha256"].as_str().map(str::len), Some(64));
    }
    assert_eq!(
        rows[0]["sha256"],
        jobs::determinism::sha256_hex(&png_header(16, 16, 8)),
        "per-map hash is the stored map's own digest"
    );
    let requests = fixture.fake.requests();
    assert!(
        requests
            .iter()
            .any(|request| request.starts_with("POST /upload/image")),
        "the image slot is uploaded"
    );
    for index in 0..5 {
        assert!(
            requests
                .iter()
                .any(|request| request.starts_with(&format!("GET /view?filename=map{index}.png"))),
            "map {index} fetched"
        );
    }
}

/// A map series whose dimensions disagree fails with the named mismatch and
/// publishes nothing: the files stay on disk but no manifest names them.
#[tokio::test]
async fn mismatched_map_dimensions_never_publish_a_bundle() {
    let fixture = map_set_fixture("map-set-mismatch", |name| {
        png_header(if name == "map1.png" { 32 } else { 16 }, 16, 8)
    })
    .await;
    let source = png_header(16, 16, 8);
    fixture
        .artifacts
        .put_bytes(&source, "image/png")
        .expect("source artifact");
    let body = map_set_request(&fixture, &source);
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{text}");
    let error: Value = serde_json::from_str(&text).expect("error envelope");
    assert_eq!(error["error"]["code"], "pbr_map_set_mismatch");
    assert!(
        text.contains("normal map is 32x16 but albedo is 16x16"),
        "{text}"
    );
    let bundles: Vec<_> = std::fs::read_dir(fixture.data_dir.join("jobs"))
        .expect("bundle root")
        .map(|entry| entry.expect("bundle entry").path())
        .collect();
    assert_eq!(bundles.len(), 1, "one bundle directory");
    assert!(
        bundles[0].join("comfy_5_0.png").is_file(),
        "the maps stay on disk"
    );
    assert!(
        !bundles[0].join("manifest.json").exists(),
        "no manifest: never a published result"
    );
}

/// A real, decodable PNG: a live ComfyUI decodes the input, so a bare header
/// is not enough.
fn real_png(width: u32, height: u32) -> Vec<u8> {
    let pixels = image::RgbImage::from_pixel(width, height, image::Rgb([128, 96, 64]));
    let mut out = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(pixels)
        .write_to(&mut out, image::ImageFormat::Png)
        .expect("encode png");
    out.into_inner()
}

/// Opt-in live run against a real ComfyUI: set `HONKBOX_COMFYUI_LIVE_URL`
/// (loopback base URL), `HONKBOX_COMFYUI_CHORD_CKPT` (the checkpoint file
/// name the installed node pack lists) and `HONKBOX_COMFYUI_MODELS_DIR` (that
/// instance's `models` directory, where the checkpoint is staged and pinned).
/// The shipped CHORD template is
/// installed with that checkpoint and pinned by its installed digest. The
/// billed Patina upstream is never driven from a test.
#[tokio::test]
#[ignore = "needs a live ComfyUI with the CHORD node pack; opt in with HONKBOX_COMFYUI_LIVE_URL"]
async fn live_chord_map_set_passes_pbr_validation() {
    let upstream = std::env::var("HONKBOX_COMFYUI_LIVE_URL").expect("HONKBOX_COMFYUI_LIVE_URL");
    let ckpt = std::env::var("HONKBOX_COMFYUI_CHORD_CKPT").expect("HONKBOX_COMFYUI_CHORD_CKPT");
    let parsed = reqwest::Url::parse(&upstream).expect("live base URL");
    assert!(
        matches!(parsed.host_str(), Some("127.0.0.1" | "localhost" | "[::1]")),
        "the live upstream is loopback-only"
    );
    const MANIFEST: &[u8] = include_bytes!("../assets/comfy_workflows/templates.json");
    let mut manifest: Value = serde_json::from_slice(MANIFEST).expect("curated manifest JSON");
    let installed = {
        let template = manifest
            .get_mut("templates")
            .and_then(Value::as_array_mut)
            .expect("templates")
            .iter_mut()
            .find(|template| template["id"] == "texture-image-to-pbr")
            .expect("texture-image-to-pbr");
        template["api_graph"]["2"]["inputs"]["ckpt_name"] = json!(ckpt);
        jobs::determinism::canonical_hash(&template["api_graph"])
    };
    let mut fixture = fixture_with_script(
        "map-set-live",
        0,
        ObjectInfo::Present,
        manifest,
        Script::single(),
    )
    .await;
    // `ChordLoadModel.ckpt_name` is pinned against the live model store.
    fixture.config.roots.comfyui_dirs = vec![PathBuf::from(
        std::env::var("HONKBOX_COMFYUI_MODELS_DIR").expect("HONKBOX_COMFYUI_MODELS_DIR"),
    )];
    let source = real_png(64, 64);
    fixture
        .artifacts
        .put_bytes(&source, "image/png")
        .expect("source artifact");
    let sha = jobs::determinism::sha256_hex(&source);
    let body = serde_json::to_vec(&json!({
        "template_id": "texture-image-to-pbr",
        "template_version": "1",
        "template_sha256": installed,
        "slots": {"image": {"kind": "artifact", "value": {"sha256": sha}}}
    }))
    .expect("request JSON");
    let live = routes::apps::ComfyWorkflowDeps {
        upstream,
        ..deps(&fixture)
    };
    let response = routes::apps::run_comfy_workflow(&live, &body).await;
    let (status, text, _) = body_of(response);
    assert_eq!(
        status,
        StatusCode::ACCEPTED,
        "live map set accepted: {text}"
    );
    let accepted: Value = serde_json::from_str(&text).expect("accepted body");
    assert_eq!(accepted["status"], "ready");
    let bundle = fixture
        .data_dir
        .join("jobs")
        .join(accepted["bundle"].as_str().expect("bundle id"));
    let manifest: Value = serde_json::from_slice(
        &std::fs::read(bundle.join("manifest.json")).expect("manifest last"),
    )
    .expect("manifest JSON");
    assert_eq!(
        manifest["pbr_map_set"]["missing_required_maps"],
        json!(["ao"])
    );
    assert_eq!(manifest["pbr_map_set"]["bit_depth_unvalidated"], json!([]));
    let rows = manifest["outputs"].as_array().expect("output rows");
    assert_eq!(rows.len(), 5);
    for row in rows {
        assert!(
            row["width"].as_u64().is_some_and(|width| width > 0),
            "probed width: {row}"
        );
        let expected = if row["role"] == "albedo" {
            "srgb"
        } else {
            "linear"
        };
        assert_eq!(row["colorspace"], expected);
    }
}

/// A documented placeholder never blocks the other templates: its own template
/// loads unprobed and unpinned, and a run names the input to set.
#[tokio::test]
async fn placeholder_weight_loads_unpinned_and_runs_are_refused() {
    let (stage_dir, checkpoint) = staged_store("weight-placeholder");
    let mut manifest = loader_manifest("checkpoints/fixture-checkpoint.safetensors");
    let mut placeholder = manifest["templates"][0].clone();
    placeholder["id"] = json!("placeholder-loaders");
    placeholder["api_graph"]["1"]["inputs"]["ckpt_name"] = json!("operator-set-audio-checkpoint");
    manifest["templates"]
        .as_array_mut()
        .expect("templates")
        .push(placeholder);
    let mut fixture =
        fixture_with_manifest("weight-placeholder", 0, ObjectInfo::Present, manifest).await;
    fixture.config.roots.comfyui_dirs = vec![stage_dir.clone()];
    let roots = staged_roots(&stage_dir);
    let templates = routes::apps::WorkflowTemplates::load(Some(&fixture.data_dir), &roots)
        .expect("a placeholder never fails the load");
    let pinned = templates
        .get("txt2img-loaders", "1")
        .expect("pinned template");
    assert_eq!(pin_rows(pinned), expected_rows(&checkpoint));
    assert!(pinned.placeholder.is_none());
    let open = templates
        .get("placeholder-loaders", "1")
        .expect("placeholder");
    assert!(
        open.pins.is_empty(),
        "a placeholder is never probed or pinned"
    );
    let unset = open.placeholder.clone().expect("placeholder state");
    assert_eq!(
        (unset.node.as_str(), unset.input.as_str()),
        ("1", "ckpt_name")
    );
    assert_eq!(unset.name, "operator-set-audio-checkpoint");
    let lock = written_lock(&fixture.data_dir);
    let entries = lock["templates"].as_array().expect("entries");
    assert_eq!(entries.len(), 1, "only pinned templates are recorded");
    assert_eq!(entries[0]["id"], "txt2img-loaders");

    let mut body: Value = serde_json::from_slice(&loader_request()).unwrap();
    body["template_id"] = json!("placeholder-loaders");
    let response =
        routes::apps::run_comfy_workflow(&deps(&fixture), &serde_json::to_vec(&body).unwrap())
            .await;
    let (status, text, job_id) = body_of(response);
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{text}");
    assert!(
        text.contains(
            "template weight is a placeholder: node 1 input ckpt_name names operator-set-audio-checkpoint"
        ),
        "{text}"
    );
    assert_eq!(job_id.len(), 0);
    assert!(fixture.fake.requests().is_empty(), "no upstream call");
}

// ── Template weight pinning (TASK-comfy-template-weight-pinning) ─────────

/// A real, tiny safetensors file: the 8-byte length prefix, a one-tensor
/// JSON header and its payload. Enough for a header probe; nothing loads it.
fn safetensors_fixture(name: &str, payload: &[u8]) -> Vec<u8> {
    let header = json!({
        "weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, payload.len()]},
        "__metadata__": {"general.name": name}
    });
    let text = header.to_string();
    let mut bytes = (text.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(text.as_bytes());
    bytes.extend_from_slice(payload);
    bytes
}

/// Stage weight files under one `ComfyUI` base folder.
fn stage(root: &PathBuf, files: &[(&str, &[u8])]) {
    for &(relative, bytes) in files {
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().expect("parent dir")).expect("staged folder");
        std::fs::write(&path, bytes).expect("stage weight");
    }
}

/// The staged folder as the operator's only `ComfyUI` model root.
fn staged_roots(stage: &PathBuf) -> honkbox_registry::ModelRoots {
    honkbox_registry::ModelRoots {
        llm_dirs: Vec::new(),
        comfyui_dirs: vec![stage.clone()],
        stt_dirs: Vec::new(),
        tts_dirs: Vec::new(),
        ocr_dirs: Vec::new(),
    }
}

/// Every weight `loader_manifest` can name, staged under one root. Returns
/// the root and the checkpoint bytes (a real safetensors header).
fn staged_store(name: &str) -> (PathBuf, Vec<u8>) {
    let root = tmp_dir(&format!("{name}-stage"));
    let checkpoint = safetensors_fixture("fixture-checkpoint", b"checkpoint-weights");
    stage(
        &root,
        &[
            ("checkpoints/fixture-checkpoint.safetensors", &checkpoint),
            (
                "checkpoints/fixture-second.safetensors",
                b"second-checkpoint-bytes",
            ),
            (
                "diffusion_models/fixture-unet.safetensors",
                &safetensors_fixture("fixture-unet", b"unet-weights"),
            ),
            ("text_encoders/fixture-clip.safetensors", b"clip-weights"),
            ("vae/fixture-vae.safetensors", b"vae-weights"),
            ("loras/fixture-lora.safetensors", b"lora-weights"),
        ],
    );
    (root, checkpoint)
}

/// A template over the five named loader classes: one staged checkpoint,
/// UNet, CLIP, VAE and LoRA, sampled into the fake's single image output.
fn loader_manifest(ckpt: &str) -> Value {
    let classes = [
        "CheckpointLoaderSimple",
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "LoraLoader",
        "CLIPTextEncode",
        "EmptyLatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
    ];
    json!({
        "runtime_policy": {
            "auto_install": false,
            "runtime_fetch": false
        },
        "class_types": classes,
        "templates": [{
            "id": "txt2img-loaders",
            "version": "1",
            "required_class_types": classes,
            "forbidden_class_types": [],
            "api_graph": {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
                "2": {"class_type": "UNETLoader", "inputs": {
                    "unet_name": "unet/fixture-unet.safetensors", "weight_dtype": "default"
                }},
                "3": {"class_type": "CLIPLoader", "inputs": {
                    "clip_name": "fixture-clip.safetensors", "type": "stable_diffusion"
                }},
                "4": {"class_type": "VAELoader", "inputs": {"vae_name": "fixture-vae.safetensors"}},
                "5": {"class_type": "LoraLoader", "inputs": {
                    "model": ["2", 0], "clip": ["3", 0], "lora_name": "fixture-lora.safetensors",
                    "strength_model": 1.0, "strength_clip": 1.0
                }},
                "6": {"class_type": "CLIPTextEncode", "inputs": {
                    "text": "a lighthouse", "clip": ["5", 1]
                }},
                "7": {"class_type": "EmptyLatentImage", "inputs": {
                    "width": 64, "height": 64, "batch_size": 1
                }},
                "8": {"class_type": "KSampler", "inputs": {
                    "model": ["5", 0], "positive": ["6", 0], "negative": ["6", 0],
                    "latent_image": ["7", 0], "seed": 0, "steps": 1, "cfg": 1.0,
                    "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0
                }},
                "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["4", 0]}},
                "12": {"class_type": "SaveImage", "inputs": {
                    "images": ["9", 0], "filename_prefix": "honkbox_fixture"
                }}
            },
            "slots": [
                {"name": "prompt", "node": "6", "input": "text", "kind": "text", "required": true},
                {"name": "seed", "node": "8", "input": "seed", "kind": "u64", "required": true}
            ],
            "outputs": [{"node": "12", "media_key": "images", "ext": "png"}]
        }]
    })
}

fn loader_request() -> Vec<u8> {
    serde_json::to_vec(&json!({
        "template_id": "txt2img-loaders",
        "template_version": "1",
        "slots": {
            "prompt": {"kind": "text", "value": "a lighthouse"},
            "seed": {"kind": "u64", "value": 42}
        }
    }))
    .unwrap()
}

/// `(node, slug, sha256, bytes)` of one probed weight, as a manifest row.
fn pin_row(node: &str, slug: &str, bytes: &[u8]) -> (String, String, String, u64) {
    (
        node.to_owned(),
        slug.to_owned(),
        jobs::determinism::sha256_hex(bytes),
        bytes.len() as u64,
    )
}

/// A template's pins in graph node order.
fn pin_rows(template: &routes::apps::WorkflowTemplate) -> Vec<(String, String, String, u64)> {
    template
        .pins
        .iter()
        .map(|pin| {
            (
                pin.node.clone(),
                pin.slug.clone(),
                pin.sha256.clone(),
                pin.bytes,
            )
        })
        .collect()
}

/// The pins a template should hold for `staged_store`: the five named loader
/// classes in node order, each under the folder upstream registers first.
fn expected_rows(checkpoint: &[u8]) -> Vec<(String, String, String, u64)> {
    vec![
        pin_row(
            "1",
            "comfy:checkpoints/fixture-checkpoint.safetensors",
            checkpoint,
        ),
        pin_row(
            "2",
            "comfy:diffusion_models/fixture-unet.safetensors",
            &safetensors_fixture("fixture-unet", b"unet-weights"),
        ),
        pin_row(
            "3",
            "comfy:text_encoders/fixture-clip.safetensors",
            b"clip-weights",
        ),
        pin_row("4", "comfy:vae/fixture-vae.safetensors", b"vae-weights"),
        pin_row("5", "comfy:loras/fixture-lora.safetensors", b"lora-weights"),
    ]
}

/// The pin record honkbox wrote beside the templates.
fn written_lock(data_dir: &PathBuf) -> Value {
    let path = data_dir.join("comfy_workflows").join("weights.lock.json");
    serde_json::from_slice(&std::fs::read(path).expect("pin record")).expect("lock JSON")
}

/// A fixture template loads with a complete node → digest map: every
/// enumerated loader resolves against the staged roots, is probed, and is
/// recorded with its registry slug and the digest of its bytes.
#[test]
fn loader_weights_are_pinned_at_load() {
    let data_dir = tmp_dir("weight-pin-load");
    let (stage_dir, checkpoint) = staged_store("weight-pin-load");
    write_manifest(
        &data_dir,
        loader_manifest("checkpoints/fixture-checkpoint.safetensors"),
    );
    let roots = staged_roots(&stage_dir);
    let templates =
        routes::apps::WorkflowTemplates::load(Some(&data_dir), &roots).expect("pinned load");
    let template = templates.get("txt2img-loaders", "1").expect("template");
    assert_eq!(pin_rows(template), expected_rows(&checkpoint));
    assert_eq!(template.pins.len(), template.weights.len());
    let probe = honkbox_registry::probe_model_file(
        &stage_dir.join("checkpoints/fixture-checkpoint.safetensors"),
    )
    .expect("safetensors header");
    assert_eq!(template.pins[0].header, Some(probe), "header probed once");
    assert_eq!(
        template.pins[4].header, None,
        "no header for unprobed bytes"
    );

    // The first pin is recorded with the graph it belongs to.
    let lock = written_lock(&data_dir);
    assert_eq!(lock["schema"], "honkbox.comfy-weight-pins.v1");
    assert_eq!(lock["templates"][0]["id"], "txt2img-loaders");
    assert_eq!(
        lock["templates"][0]["graph_sha256"],
        template.graph_sha256()
    );
    let recorded: Vec<&str> = lock["templates"][0]["weights"]
        .as_array()
        .expect("rows")
        .iter()
        .map(|row| row["sha256"].as_str().expect("digest"))
        .collect();
    let probed: Vec<&str> = template
        .pins
        .iter()
        .map(|pin| pin.sha256.as_str())
        .collect();
    assert_eq!(recorded, probed);
}

/// Swapping one weight file makes reload fail with the digest mismatch
/// named, before any upstream call or job, and the swap is never adopted.
#[tokio::test]
async fn swapped_weight_fails_reload_with_the_digest_mismatch_named() {
    let (stage_dir, checkpoint) = staged_store("weight-swap");
    let mut fixture = fixture_with_manifest(
        "weight-swap",
        0,
        ObjectInfo::Present,
        loader_manifest("checkpoints/fixture-checkpoint.safetensors"),
    )
    .await;
    fixture.config.roots.comfyui_dirs = vec![stage_dir.clone()];
    let roots = staged_roots(&stage_dir);
    let first = routes::apps::WorkflowTemplates::load(Some(&fixture.data_dir), &roots)
        .expect("first load pins");
    assert_eq!(
        pin_rows(first.get("txt2img-loaders", "1").expect("template")),
        expected_rows(&checkpoint)
    );

    let swapped = b"other-bytes-of-another-length";
    std::fs::write(
        stage_dir.join("checkpoints/fixture-checkpoint.safetensors"),
        swapped,
    )
    .expect("swap the weight");
    let error = routes::apps::WorkflowTemplates::load(Some(&fixture.data_dir), &roots)
        .expect_err("a swapped weight never loads");
    assert_eq!(
        error,
        routes::apps::TemplateError::WeightDigestMismatch {
            node: "1".to_owned(),
            slug: "comfy:checkpoints/fixture-checkpoint.safetensors".to_owned(),
            locked: jobs::determinism::sha256_hex(&checkpoint),
            found: jobs::determinism::sha256_hex(swapped),
        }
    );
    assert!(
        error.message().contains(
            "weight digest mismatch: node 1 comfy:checkpoints/fixture-checkpoint.safetensors"
        ),
        "{}",
        error.message()
    );

    let body = loader_request();
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, job_id) = body_of(response);
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{text}");
    assert!(
        text.contains("weight digest mismatch: node 1"),
        "the route names the mismatch: {text}"
    );
    assert!(job_id.is_empty(), "no job for an unpinnable template");
    assert!(
        fixture.fake.requests().is_empty(),
        "no upstream call before the pins hold"
    );
    assert_eq!(fixture.registry.list().len(), 0);
    assert_eq!(
        written_lock(&fixture.data_dir)["templates"][0]["weights"][0]["sha256"],
        jobs::determinism::sha256_hex(&checkpoint),
        "the record keeps the first digest"
    );
}

/// Job manifests cite the pinned digests: node, input, registry slug, size
/// and container header, and never a host path.
#[tokio::test]
async fn job_manifest_cites_pinned_weights() {
    let (stage_dir, checkpoint) = staged_store("weight-manifest");
    let mut fixture = fixture_with_manifest(
        "weight-manifest",
        0,
        ObjectInfo::Present,
        loader_manifest("checkpoints/fixture-checkpoint.safetensors"),
    )
    .await;
    fixture.config.roots.comfyui_dirs = vec![stage_dir.clone()];
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &loader_request()).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED, "{text}");
    let accepted: Value = serde_json::from_str(&text).expect("accepted body");
    assert_eq!(accepted["status"], "ready");
    let path = fixture
        .data_dir
        .join("jobs")
        .join(accepted["bundle"].as_str().expect("bundle id"))
        .join("manifest.json");
    let raw = std::fs::read_to_string(&path).expect("manifest last");
    let manifest: Value = serde_json::from_str(&raw).expect("manifest JSON");
    let weights = manifest["weights"].as_array().expect("pinned weights");
    assert_eq!(weights.len(), 5);
    let expected = expected_rows(&checkpoint);
    assert_eq!(weights.len(), expected.len());
    for (row, expected) in weights.iter().zip(&expected) {
        assert_eq!(row["node"], expected.0);
        assert_eq!(row["slug"], expected.1);
        assert_eq!(row["sha256"], expected.2);
        assert_eq!(row["bytes"], expected.3);
    }
    assert_eq!(weights[0]["input"], "ckpt_name");
    assert_eq!(weights[0]["header"]["format"], "safetensors");
    assert_eq!(weights[0]["header"]["identity_name"], "fixture-checkpoint");
    assert_eq!(
        weights[4]["header"],
        Value::Null,
        "unprobed bytes stay null"
    );
    for row in weights {
        assert!(row.get("path").is_none(), "no host path in a manifest row");
        assert_eq!(row.as_object().expect("row").keys().count(), 6);
    }
    assert!(
        !raw.contains(&stage_dir.display().to_string()),
        "no staged root in the manifest: {raw}"
    );
    assert_eq!(
        manifest["graph_sha256"],
        written_lock(&fixture.data_dir)["templates"][0]["graph_sha256"],
        "the manifest's weights belong to the graph it cites"
    );
}

/// A class named like a loader that honkbox has not enumerated is refused
/// by name at load: it would otherwise load its weights unpinned.
#[tokio::test]
async fn unenumerated_loader_classes_are_refused_by_name() {
    for (name, class) in [
        ("unknown-loader", "PackUpscaleLoader"),
        ("diffusers-loader", "DiffusersLoader"),
        ("load-model", "PackLoadModel"),
    ] {
        let mut manifest = loader_manifest("checkpoints/fixture-checkpoint.safetensors");
        manifest["class_types"]
            .as_array_mut()
            .expect("classes")
            .push(json!(class));
        let template = &mut manifest["templates"][0];
        template["required_class_types"]
            .as_array_mut()
            .expect("required")
            .push(json!(class));
        template["api_graph"]["20"] = json!({
            "class_type": class,
            "inputs": {"model_name": "fixture.pth", "model_path": "tree"}
        });
        let fixture = fixture_with_manifest(name, 0, ObjectInfo::Present, manifest).await;
        let response = routes::apps::run_comfy_workflow(&deps(&fixture), &loader_request()).await;
        let (status, text, job_id) = body_of(response);
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{class}: {text}");
        assert!(
            text.contains(&format!(
                "loader class {class} is not enumerated for weight pinning"
            )),
            "{class} is named: {text}"
        );
        assert_eq!(job_id.len(), 0);
        assert!(fixture.fake.requests().is_empty(), "no upstream call");
    }
}

/// A weight no root holds is a named miss; a weight name that could leave
/// the staged folder, or a loader input fed by a link, never parses.
#[test]
fn unstaged_and_unsafe_weights_fail_closed() {
    let data_dir = tmp_dir("weight-missing");
    write_manifest(&data_dir, loader_manifest("checkpoints/absent.safetensors"));
    let stage_dir = tmp_dir("weight-missing-stage");
    stage(&stage_dir, &[("checkpoints/other.safetensors", b"other")]);
    let error = routes::apps::WorkflowTemplates::load(Some(&data_dir), &staged_roots(&stage_dir))
        .expect_err("unstaged weight");
    assert_eq!(
        error,
        routes::apps::TemplateError::WeightMissing {
            node: "1".to_owned(),
            input: "ckpt_name".to_owned(),
            slug: "comfy:checkpoints/absent.safetensors".to_owned(),
        }
    );
    assert!(
        error.message().starts_with(
            "weight not staged: node 1 input ckpt_name names comfy:checkpoints/absent.safetensors"
        ),
        "{}",
        error.message()
    );
    assert!(
        !data_dir.join("comfy_workflows/weights.lock.json").exists(),
        "a failing template writes no pin record"
    );

    for name in [
        "../escape.safetensors",
        "/absolute.safetensors",
        "a\\b.safetensors",
        "",
    ] {
        let error = routes::apps::WorkflowTemplates::parse(
            &serde_json::to_vec(&loader_manifest(name)).unwrap(),
        )
        .expect_err("unsafe weight name");
        assert!(
            format!("{error:?}").contains("loader input must name a staged file"),
            "{name:?}: {error:?}"
        );
    }
    let mut linked = loader_manifest("checkpoints/fixture-checkpoint.safetensors");
    linked["templates"][0]["api_graph"]["1"]["inputs"]["ckpt_name"] = json!(["8", 0]);
    let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&linked).unwrap())
        .expect_err("a link never names a staged file");
    assert!(
        format!("{error:?}").contains("loader input must name a staged file"),
        "{error:?}"
    );
}

/// Slots still cannot choose models: a slot that targets a loader's weight
/// input is refused at parse, whatever its kind.
#[test]
fn slots_cannot_target_pinned_weight_inputs() {
    for kind in ["text", "u64", "bool", "artifact"] {
        let mut manifest = loader_manifest("checkpoints/fixture-checkpoint.safetensors");
        manifest["templates"][0]["slots"]
            .as_array_mut()
            .expect("slots")
            .push(json!({
                "name": "ckpt", "node": "1", "input": "ckpt_name", "kind": kind
            }));
        let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&manifest).unwrap())
            .expect_err("a slot on a weight input");
        assert!(
            format!("{error:?}").contains("slot targets a pinned weight input"),
            "{kind}: {error:?}"
        );
    }
}

/// Unchanged inputs reuse the loaded registry; an edited graph is a new pin
/// set under the same id and version and is recorded as such.
#[test]
fn edited_graph_is_pinned_afresh_while_unchanged_inputs_are_reused() {
    let data_dir = tmp_dir("weight-edit");
    let (stage_dir, _checkpoint) = staged_store("weight-edit");
    write_manifest(
        &data_dir,
        loader_manifest("checkpoints/fixture-checkpoint.safetensors"),
    );
    let roots = staged_roots(&stage_dir);
    let first = routes::apps::WorkflowTemplates::load(Some(&data_dir), &roots).expect("pinned");
    let again = routes::apps::WorkflowTemplates::load(Some(&data_dir), &roots).expect("cached");
    assert!(
        Arc::ptr_eq(&first, &again),
        "nothing changed: the same registry is served"
    );
    let before = written_lock(&data_dir);

    write_manifest(
        &data_dir,
        loader_manifest("checkpoints/fixture-second.safetensors"),
    );
    let edited = routes::apps::WorkflowTemplates::load(Some(&data_dir), &roots).expect("re-pinned");
    assert!(!Arc::ptr_eq(&first, &edited), "an edited manifest reloads");
    let template = edited.get("txt2img-loaders", "1").expect("template");
    assert_eq!(
        template.pins[0].slug,
        "comfy:checkpoints/fixture-second.safetensors"
    );
    assert_eq!(
        template.pins[0].sha256,
        jobs::determinism::sha256_hex(b"second-checkpoint-bytes")
    );
    let after = written_lock(&data_dir);
    assert_ne!(
        after["templates"][0]["graph_sha256"],
        before["templates"][0]["graph_sha256"]
    );
    assert_eq!(
        after["templates"][0]["weights"][0]["slug"],
        "comfy:checkpoints/fixture-second.safetensors"
    );
    assert_eq!(
        pin_rows(template)[1..],
        pin_rows(first.get("txt2img-loaders", "1").expect("template"))[1..],
        "the untouched weights pin identically"
    );
}

/// A pin record that cannot be read as honkbox's own is an error, never a
/// fresh start: re-pinning past a damaged record would adopt any bytes.
#[test]
fn malformed_pin_record_never_restarts_pinning() {
    let data_dir = tmp_dir("weight-lock");
    let (stage_dir, _checkpoint) = staged_store("weight-lock");
    write_manifest(
        &data_dir,
        loader_manifest("checkpoints/fixture-checkpoint.safetensors"),
    );
    let roots = staged_roots(&stage_dir);
    let lock = data_dir.join("comfy_workflows").join("weights.lock.json");
    for &(bytes, reason) in &[
        (&b"{not json"[..], "weights.lock.json malformed"),
        (
            &b"{\"schema\":\"other.v1\",\"templates\":[]}"[..],
            "weights.lock.json schema",
        ),
    ] {
        std::fs::write(&lock, bytes).expect("damage the pin record");
        let error = routes::apps::WorkflowTemplates::load(Some(&data_dir), &roots)
            .expect_err("a damaged pin record never loads");
        assert_eq!(
            error,
            routes::apps::TemplateError::Invalid(reason),
            "{bytes:?}"
        );
    }
}

/// The shipped audio template with its two placeholders replaced by staged
/// fixture weights, and a fake that reports one audio file for node `8`.
async fn audio_fixture(name: &str, bytes: &[u8]) -> Fixture {
    const MANIFEST: &[u8] = include_bytes!("../assets/comfy_workflows/templates.json");
    let mut manifest: Value = serde_json::from_slice(MANIFEST).expect("curated manifest JSON");
    let checkpoint = safetensors_fixture("fixture-stable-audio", b"stable-audio-bytes");
    let encoder = safetensors_fixture("fixture-t5", b"t5-bytes");
    let stage_dir = tmp_dir(&format!("{name}-stage"));
    stage(
        &stage_dir,
        &[
            ("checkpoints/fixture-stable-audio.safetensors", &checkpoint),
            ("text_encoders/fixture-t5.safetensors", &encoder),
        ],
    );
    for template in manifest["templates"].as_array_mut().expect("templates") {
        if template["id"] == "sfx-spot" {
            template["api_graph"]["1"]["inputs"]["ckpt_name"] =
                json!("checkpoints/fixture-stable-audio.safetensors");
            template["api_graph"]["2"]["inputs"]["clip_name"] = json!("fixture-t5.safetensors");
        }
    }
    let audio = Arc::new(bytes.to_vec());
    let mut fixture = fixture_with_script(
        name,
        0,
        ObjectInfo::Present,
        manifest,
        Script {
            outputs: Value::Object(
                [(
                    "8".to_owned(),
                    json!({"audio": [
                        {"filename": "clip.flac", "subfolder": "", "type": "output"}
                    ]}),
                )]
                .into_iter()
                .collect(),
            ),
            views: Arc::new(move |_| (*audio).clone()),
        },
    )
    .await;
    fixture.config.roots.comfyui_dirs = vec![stage_dir];
    fixture
}
fn sfx_request(seconds: u64) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "template_id": "sfx-spot",
        "template_version": "1",
        "slots": {
            "prompt": {"kind": "text", "value": "glass shattering"},
            "seconds": {"kind": "u64", "value": seconds}
        }
    }))
    .unwrap()
}

/// An audio template pins both weights and lands a FLAC in the bundle with
/// the audio media key and content type.
#[tokio::test]
async fn audio_output_is_pinned_stored_and_recorded() {
    let mut flac = b"fLaC".to_vec();
    flac.extend_from_slice(&[0x00, 0x00, 0x00, 0x22]);
    let fixture = audio_fixture("audio-pass", &flac).await;
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &sfx_request(6)).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED, "{text}");
    let accepted: Value = serde_json::from_str(&text).expect("accepted body");
    let bundle = fixture
        .data_dir
        .join("jobs")
        .join(accepted["bundle"].as_str().expect("bundle id"));
    assert_eq!(
        std::fs::read(bundle.join("comfy_8_0.flac")).expect("audio in bundle"),
        flac
    );
    let manifest: Value = serde_json::from_slice(
        &std::fs::read(bundle.join("manifest.json")).expect("manifest last"),
    )
    .expect("manifest JSON");
    assert_eq!(manifest["outputs"][0]["media_key"], "audio");
    let slugs: Vec<&str> = manifest["weights"]
        .as_array()
        .expect("pins")
        .iter()
        .map(|row| row["slug"].as_str().expect("slug"))
        .collect();
    assert_eq!(
        slugs,
        [
            "comfy:checkpoints/fixture-stable-audio.safetensors",
            "comfy:text_encoders/fixture-t5.safetensors"
        ]
    );
    let sha = manifest["outputs"][0]["sha256"].as_str().expect("digest");
    assert!(
        fixture.artifacts.stored_blob(sha).is_some(),
        "artifact stored"
    );
}

/// Bytes without their container magic are never published as audio.
#[tokio::test]
async fn audio_without_container_magic_never_publishes() {
    let fixture = audio_fixture("audio-bad-magic", b"<html>error</html>").await;
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &sfx_request(4)).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{text}");
    let error = error_envelope(&text);
    assert_eq!(
        error["message"],
        "output does not match its declared container"
    );
    assert_eq!(error["type"], "server_error");
    assert!(
        std::fs::read_dir(fixture.data_dir.join("jobs"))
            .map_or(true, |entries| entries.count() <= 1),
        "no bundle published for a bad audio container"
    );
    assert!(
        fixture.registry.list().is_empty(),
        "nothing is recorded as an artifact"
    );
}

/// Only lossless audio declared under the audio media key parses.
#[test]
fn audio_outputs_are_lossless_audio_only() {
    for (media_key, ext, ok) in [
        ("audio", "flac", true),
        ("audio", "wav", true),
        ("audio", "mp3", false),
        ("audio", "png", false),
        ("images", "flac", false),
        ("video", "flac", false),
    ] {
        let mut manifest = template_manifest(Vec::new());
        manifest["templates"][0]["outputs"] =
            json!([{ "node": "12", "media_key": media_key, "ext": ext }]);
        let parsed =
            routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&manifest).unwrap());
        assert_eq!(parsed.is_ok(), ok, "{media_key}/{ext}: {parsed:?}");
    }
}

// ── Video and audio templates (FEAT-comfy-video-audio-templates and
// FEAT-video-source-audio-reuse) ────────────────────────────────────────

const CURATED: &[u8] = include_bytes!("../assets/comfy_workflows/templates.json");
const CURATED_LOCK: &[u8] = include_bytes!("../assets/comfy_workflows/templates.lock.json");

fn curated() -> Value {
    serde_json::from_slice(CURATED).expect("curated manifest JSON")
}

fn curated_template<'a>(manifest: &'a Value, id: &str) -> &'a Value {
    manifest["templates"]
        .as_array()
        .expect("templates")
        .iter()
        .find(|template| template["id"] == id)
        .unwrap_or_else(|| panic!("{id} is not shipped"))
}

/// The shipped manifest with one template's placeholder weights set to
/// staged fixture files, and the root they are staged under.
fn with_staged_weights(name: &str, id: &str) -> (Value, PathBuf) {
    let mut manifest = curated();
    let stage_root = tmp_dir(&format!("{name}-stage"));
    let loaders = [
        ("UNETLoader", "diffusion_models", "unet_name"),
        ("VAELoader", "vae", "vae_name"),
        ("CLIPLoader", "text_encoders", "clip_name"),
    ];
    let template = manifest["templates"]
        .as_array_mut()
        .expect("templates")
        .iter_mut()
        .find(|template| template["id"] == id)
        .expect("shipped template");
    for (node_id, node) in template["api_graph"].as_object_mut().expect("graph") {
        let class = node["class_type"].as_str().expect("class");
        let Some((_, folder, input)) = loaders.iter().find(|(kind, _, _)| *kind == class) else {
            continue;
        };
        let file = format!("fixture-{node_id}.safetensors");
        stage(
            &stage_root,
            &[(
                &format!("{folder}/{file}"),
                &safetensors_fixture(&file, b"video-weights"),
            )],
        );
        node["inputs"][*input] = json!(file);
    }
    (manifest, stage_root)
}

fn mp4_box(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut bytes = (payload.len() as u32 + 8).to_be_bytes().to_vec();
    bytes.extend_from_slice(kind);
    bytes.extend_from_slice(payload);
    bytes
}

/// A structurally valid, undecodable MP4: `ftyp`, `mdat` and a `moov` whose
/// tracks are a video track and, optionally, one audio track.
fn mp4_bytes(audio: bool) -> Vec<u8> {
    let track = |handler: &[u8; 4]| {
        let handler_box = [&[0u8; 8][..], handler, &[0u8; 12][..]].concat();
        mp4_box(b"trak", &mp4_box(b"mdia", &mp4_box(b"hdlr", &handler_box)))
    };
    let mut moov = track(b"vide");
    if audio {
        moov.extend(track(b"soun"));
    }
    [
        mp4_box(b"ftyp", b"isom\0\0\0\0"),
        mp4_box(b"mdat", b"x"),
        mp4_box(b"moov", &moov),
    ]
    .concat()
}

/// A shipped video template with staged weights, whose fake answers the
/// first declared output with `bytes`.
async fn video_fixture(name: &str, id: &str, bytes: Vec<u8>) -> Fixture {
    let output = curated_template(&curated(), id)["outputs"][0].clone();
    let (manifest, stage) = with_staged_weights(name, id);
    let filename = format!("clip.{}", output["ext"].as_str().expect("ext"));
    let outputs = json!({ (output["node"].as_str().expect("node")): {
        (output["media_key"].as_str().expect("media key")): [
            {"filename": filename, "subfolder": "", "type": "output"}
        ]
    }});
    let mut fixture = fixture_with_script(
        name,
        0,
        ObjectInfo::Present,
        manifest,
        Script {
            outputs,
            views: Arc::new(move |_| bytes.clone()),
        },
    )
    .await;
    fixture.config.roots.comfyui_dirs = vec![stage];
    fixture
}

fn video_request(id: &str, extra: Value) -> Vec<u8> {
    let mut slots = json!({
        "prompt": {"kind": "text", "value": "a lighthouse in fog"},
        "seed": {"kind": "u64", "value": 42}
    });
    slots
        .as_object_mut()
        .expect("slots")
        .extend(extra.as_object().expect("slot object").clone());
    serde_json::to_vec(&json!({
        "template_id": id,
        "template_version": "1",
        "slots": slots
    }))
    .expect("request JSON")
}

fn manifest_of(fixture: &Fixture, text: &str) -> Value {
    let accepted: Value = serde_json::from_str(text).expect("accepted body");
    let bundle = fixture
        .data_dir
        .join("jobs")
        .join(accepted["bundle"].as_str().expect("bundle id"));
    serde_json::from_slice(&std::fs::read(bundle.join("manifest.json")).expect("manifest last"))
        .expect("manifest JSON")
}

fn preflighted(fixture: &Fixture) -> Vec<String> {
    fixture
        .fake
        .requests()
        .iter()
        .filter_map(|request| request.strip_prefix("GET /object_info/"))
        .map(str::trim_end)
        .map(str::to_owned)
        .collect()
}

/// The shipped lock names every shipped template's canonical graph digest,
/// and the video templates are closed: one muxed output tagged `video`, a
/// `video` sidecar, and every loader left on its documented placeholder.
#[test]
fn video_templates_ship_pinned_and_closed() {
    let registry = routes::apps::WorkflowTemplates::parse(CURATED).expect("curated manifest");
    let lock: Value = serde_json::from_slice(CURATED_LOCK).expect("lock JSON");
    for entry in lock["templates"].as_array().expect("pinned templates") {
        let id = entry["id"].as_str().expect("id");
        let template = registry
            .get(id, entry["version"].as_str().expect("version"))
            .unwrap_or_else(|| panic!("{id} is not shipped"));
        assert_eq!(template.graph_sha256(), entry["graph_sha256"], "{id}");
    }
    for (id, classes) in [("ltx25-t2v", 18), ("ltx25-i2v", 22), ("h3-t2v", 13)] {
        let template = registry.get(id, "1").unwrap_or_else(|| panic!("{id}"));
        assert_eq!(template.required.len(), classes, "{id} required classes");
        assert_eq!(template.outputs.len(), 1, "{id}: one output");
        assert_eq!(template.outputs[0].kind.as_deref(), Some("video"), "{id}");
        assert_eq!(template.outputs[0].ext, "mp4", "{id}");
        assert_eq!(template.sidecar.as_deref(), Some("video"), "{id}");
        assert!(
            template
                .weights
                .iter()
                .all(|weight| weight.name.starts_with("operator-set-")),
            "{id}: no real weight file name ships"
        );
        assert!(template.weights.len() >= 3, "{id}: its loaders are pinned");
        assert!(template.bindings.is_empty(), "{id} has no modes");
    }
    let sources = lock["sources"].as_array().expect("sources");
    for id in ["ltx25-t2v", "ltx25-i2v", "h3-t2v"] {
        assert!(
            sources
                .iter()
                .any(|source| source["templates"] == json!([id])),
            "{id} cites its upstream template"
        );
    }
    for (class, path) in [
        ("LTXVEmptyLatentAudio", "comfy_extras/nodes_lt_audio.py"),
        ("MiniMaxH3ImageToVideo", "comfy_extras/nodes_minimax_h3.py"),
        ("SaveVideo", "comfy_extras/nodes_video.py"),
        ("LTXVDualCFGGuider", "comfy_extras/nodes_lt.py"),
    ] {
        assert!(
            sources.iter().any(|source| {
                source["path"] == path
                    && source["class_types"]
                        .as_array()
                        .is_some_and(|classes| classes.contains(&json!(class)))
            }),
            "{class} cites {path}"
        );
    }
}

/// A video template runs through the typed seam: its weights are pinned, the
/// exact required set is preflighted, one prompt is submitted without any
/// placeholder, and the bundle holds a muxed MP4 that is never called
/// lossless plus a sidecar of the typed parameters and recorded graph inputs.
#[tokio::test]
async fn video_template_renders_a_muxed_master() {
    let bytes = mp4_bytes(false);
    let fixture = video_fixture("ltx25-t2v", "ltx25-t2v", bytes.clone()).await;
    let response =
        routes::apps::run_comfy_workflow(&deps(&fixture), &video_request("ltx25-t2v", json!({})))
            .await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED, "{text}");
    let manifest = manifest_of(&fixture, &text);
    let rows = manifest["outputs"].as_array().expect("output rows");
    assert_eq!(rows.len(), 1, "a SaveVideo graph yields one muxed master");
    assert_eq!(rows[0]["kind"], "video");
    assert_eq!(
        rows[0]["lossless"], false,
        "an MP4 is never called lossless"
    );
    assert_eq!(rows[0]["bundle_name"], "comfy_20_0.mp4");
    assert_eq!(rows[0]["sha256"], jobs::determinism::sha256_hex(&bytes));
    assert_eq!(manifest["weights"].as_array().expect("pins").len(), 4);
    let sidecar = &manifest["video"];
    assert_eq!(sidecar["parameters"]["seed"], 42);
    assert_eq!(sidecar["parameters"]["prompt"], "a lighthouse in fog");
    assert_eq!(sidecar["graph_inputs"]["frames"], 97);
    assert_eq!(sidecar["graph_inputs"]["fps"], 24.0);
    assert_eq!(sidecar["graph_inputs"]["width"], 640);
    assert_eq!(sidecar["outputs"][0]["sha256"], rows[0]["sha256"]);
    let templates = routes::apps::WorkflowTemplates::parse(CURATED).expect("curated manifest");
    let template = templates.get("ltx25-t2v", "1").expect("template");
    let visibility = manifest["class_visibility"].as_array().expect("visibility");
    assert_eq!(
        visibility.len(),
        template.required.len(),
        "the exact required set"
    );
    let preflighted = preflighted(&fixture);
    assert!(preflighted.contains(&"LTXVDualCFGGuider".to_owned()));
    assert!(preflighted.contains(&"LTXVAudioVAEDecode".to_owned()));
    for absent in [
        "LatentUpscaleModelLoader",
        "TextGenerateLTX2Prompt",
        "LoraLoaderModelOnly",
    ] {
        assert!(
            !preflighted.iter().any(|class| class.contains(absent)),
            "a pruned branch is absent from the preflight: {absent}"
        );
    }
    let requests = fixture.fake.requests();
    let prompts: Vec<&String> = requests
        .iter()
        .filter(|request| request.starts_with("POST /prompt"))
        .collect();
    assert_eq!(prompts.len(), 1);
    assert!(
        !prompts[0].contains("operator-set-"),
        "staged names replace every placeholder: {}",
        prompts[0]
    );
    let accepted: Value = serde_json::from_str(&text).expect("accepted body");
    let bundle = fixture
        .data_dir
        .join("jobs")
        .join(accepted["bundle"].as_str().expect("bundle id"));
    let mut files: Vec<String> = std::fs::read_dir(&bundle)
        .expect("bundle")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    files.sort();
    assert_eq!(
        files,
        ["comfy_20_0.mp4", "manifest.json"],
        "no WAV/FLAC is fabricated from a muxed master"
    );
}

/// An image slot drives the I2V template: the artifact is uploaded under a
/// generated name and `LoadImage` receives it as a list.
#[tokio::test]
async fn image_to_video_template_uploads_its_keyframe() {
    let bytes = mp4_bytes(false);
    let fixture = video_fixture("ltx25-i2v", "ltx25-i2v", bytes).await;
    let source = real_png(16, 16);
    fixture
        .artifacts
        .put_bytes(&source, "image/png")
        .expect("source artifact");
    let sha = jobs::determinism::sha256_hex(&source);
    let body = video_request(
        "ltx25-i2v",
        json!({"image": {"kind": "artifact", "value": {"sha256": sha}}}),
    );
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED, "{text}");
    let requests = fixture.fake.requests();
    let uploaded = format!("comfy_{}.png", &sha[..16]);
    assert!(
            requests
                .iter()
                .any(|request| request.starts_with("POST /upload/image")
                    && request.contains(&uploaded)),
            "the keyframe is uploaded under a generated name"
        );
    let prompts: Vec<&String> = requests
        .iter()
        .filter(|request| request.starts_with("POST /prompt"))
        .collect();
    assert!(
        prompts[0].contains(&format!("[\"{uploaded}\"]")),
        "LoadImage takes the uploaded name as a list: {}",
        prompts[0]
    );
    assert!(preflighted(&fixture).contains(&"LTXVImgToVideoInplace".to_owned()));
}

/// Bytes without their declared container are never published as video.
#[tokio::test]
async fn video_without_container_magic_never_publishes() {
    let fixture = video_fixture("video-bad-magic", "h3-t2v", b"<html>error</html>".to_vec()).await;
    let body = video_request("h3-t2v", json!({}));
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::BAD_GATEWAY, "{text}");
    let error = error_envelope(&text);
    assert_eq!(
        error["message"],
        "output does not match its declared container"
    );
    assert_eq!(error["type"], "server_error");
    if let Ok(entries) = std::fs::read_dir(fixture.data_dir.join("jobs")) {
        for entry in entries.flatten() {
            assert!(
                !entry.path().join("manifest.json").exists(),
                "nothing published"
            );
        }
    }
}

/// A video template's declarations fail closed at load, each by name: an
/// enum slot needs closed choices, a binding needs an enum slot and one of
/// its values, a target is mandatory unless the slot is an enum, an upload
/// needs its extension, an output needs a known container and tag, and the
/// sidecar's rows and name must be safe.
#[test]
fn video_template_declarations_fail_closed_by_name() {
    let refused = |id: &str, edit: &dyn Fn(&mut Value)| -> String {
        let mut manifest = curated();
        edit(
            manifest["templates"]
                .as_array_mut()
                .expect("templates")
                .iter_mut()
                .find(|template| template["id"] == id)
                .expect("shipped template"),
        );
        let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&manifest).unwrap())
            .expect_err("the declaration must fail at load");
        error.message()
    };
    assert!(
        refused("ltx25-t2v", &|template| {
            template["slots"]
                .as_array_mut()
                .expect("slots")
                .push(json!({"name": "mode", "kind": "enum"}));
        })
        .contains("invalid template: enum choices")
    );
    assert!(
        refused("ltx25-t2v", &|template| {
            template["bindings"] = json!([{"slot": "prompt", "value": "a", "set": []}]);
        })
        .contains("binding on a non-enum slot")
    );
    assert!(
        refused("ltx25-t2v", &|template| {
            template["slots"]
                .as_array_mut()
                .expect("slots")
                .push(json!({"name": "mode", "kind": "enum", "choices": ["a", "b"]}));
            template["bindings"] = json!([{"slot": "mode", "value": "c", "set": []}]);
        })
        .contains("binding value outside the enum choices")
    );
    assert!(
        refused("ltx25-t2v", &|template| {
            template["slots"]
                .as_array_mut()
                .expect("slots")
                .push(json!({"name": "mode", "kind": "enum", "choices": ["a", "b"]}));
            template["bindings"] = json!([
                {"slot": "mode", "value": "a", "set": [{"node": "19", "input": "absent", "value": 1}]}
            ]);
        })
        .contains("binding target absent")
    );
    assert!(
        refused("ltx25-t2v", &|template| {
            template["slots"][0]
                .as_object_mut()
                .expect("slot")
                .remove("node");
            template["slots"][0]
                .as_object_mut()
                .expect("slot")
                .remove("input");
        })
        .contains("a slot without a target must be an enum")
    );
    assert!(
        refused("ltx25-i2v", &|template| {
            template["slots"][0]["kind"] = json!("artifact_name");
        })
        .contains("artifact_name upload extension")
    );
    assert!(
        refused("ltx25-i2v", &|template| {
            template["slots"][0]["kind"] = json!("artifact_name");
            template["slots"][0]["ext"] = json!("../etc/passwd");
        })
        .contains("artifact_name upload extension")
    );
    assert!(
        refused("ltx25-t2v", &|template| {
            template["required_class_types"]
                .as_array_mut()
                .expect("required")
                .pop();
        })
        .contains("required_class_types do not match graph")
    );
    assert!(
        refused("ltx25-t2v", &|template| {
            template["outputs"][0]["ext"] = json!("avi");
        })
        .contains("invalid output declaration")
    );
    assert!(
        refused("ltx25-t2v", &|template| {
            template["outputs"][0]["kind"] = json!("../video");
        })
        .contains("invalid output kind")
    );
    assert!(
        refused("ltx25-t2v", &|template| {
            template["record"][0]["input"] = json!("absent");
        })
        .contains("invalid sidecar record")
    );
    assert!(
        refused("ltx25-t2v", &|template| {
            template["sidecar"] = json!("../video");
        })
        .contains("invalid sidecar name")
    );
}

/// MP4 audio tracks are read from the box structure alone: one index per
/// `soun` track in track order, and nothing for bytes that are not MP4.
#[test]
fn mp4_audio_tracks_are_found_from_the_box_structure() {
    assert_eq!(
        routes::apps::mp4_audio_streams(&mp4_bytes(false)),
        Some(Vec::new())
    );
    assert_eq!(
        routes::apps::mp4_audio_streams(&mp4_bytes(true)),
        Some(vec![1])
    );
    assert_eq!(routes::apps::mp4_audio_streams(b"<html>error"), None);
    assert_eq!(routes::apps::mp4_audio_streams(&mp4_bytes(true)[4..]), None);
    assert!(
        routes::apps::output_container_ok("mp4", &mp4_bytes(false)),
        "an MP4 carries its ftyp box"
    );
    assert!(
        routes::apps::output_container_ok("webm", &[0x1a, 0x45, 0xdf, 0xa3, 0]),
        "a WebM carries its EBML header"
    );
    assert!(
        !routes::apps::output_container_ok("mp4", b"\0\0\0\x18styp"),
        "another box type is not an MP4"
    );
}

/// The shipped LTX-2.5 V2A template with staged weights. The fake serves an
/// MP4 for the video output and FLAC bytes for the audio output.
async fn v2a_fixture(name: &str, with_audio: bool) -> Fixture {
    let (manifest, stage) = with_staged_weights(name, "ltx25-v2a-audio-source");
    let mut fixture = fixture_with_script(
        name,
        0,
        ObjectInfo::Present,
        manifest,
        Script {
            outputs: json!({
                "29": {"images": [
                    {"filename": "clip.mp4", "subfolder": "", "type": "output"}
                ]},
                "30": {"audio": [
                    {"filename": "mix.flac", "subfolder": "", "type": "output"}
                ]}
            }),
            views: Arc::new(move |filename| {
                if filename.ends_with(".flac") {
                    b"fLaCgenerated-audio".to_vec()
                } else {
                    mp4_bytes(with_audio)
                }
            }),
        },
    )
    .await;
    fixture.config.roots.comfyui_dirs = vec![stage];
    let source = mp4_bytes(with_audio);
    fixture
        .artifacts
        .put_bytes(&source, "video/mp4")
        .expect("source artifact");
    fixture
}

fn v2a_request(source: &str, extra: Value) -> Vec<u8> {
    let mut slots = json!({
        "prompt": {"kind": "text", "value": "rain on a tin roof"},
        "seed": {"kind": "u64", "value": 7},
        "video": {"kind": "artifact_name", "value": {"sha256": source}}
    });
    slots
        .as_object_mut()
        .expect("slots")
        .extend(extra.as_object().expect("slot object").clone());
    serde_json::to_vec(&json!({
        "template_id": "ltx25-v2a-audio-source",
        "template_version": "1",
        "slots": slots
    }))
    .expect("request JSON")
}

/// The graph the fake received under `/prompt`, whole.
fn submitted_graph(fixture: &Fixture) -> Value {
    let request = fixture
        .fake
        .requests()
        .iter()
        .find(|request| request.starts_with("POST /prompt "))
        .expect("one prompt")
        .clone();
    let submitted: Value =
        serde_json::from_str(request.strip_prefix("POST /prompt ").expect("prompt"))
            .expect("submitted JSON");
    submitted["prompt"].clone()
}

/// `generate`: the original audio is untouched. The mix and reference
/// branches leave the graph, so their classes are never preflighted, and the
/// sidecar records the uploaded video and the audio track honkbox found in
/// its MP4 box structure.
#[tokio::test]
async fn generate_leaves_the_original_audio_out_of_the_graph() {
    let fixture = v2a_fixture("v2a-generate", true).await;
    let source = jobs::determinism::sha256_hex(&mp4_bytes(true));
    let body = v2a_request(&source, json!({}));
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED, "{text}");
    let graph = submitted_graph(&fixture);
    for gone in ["23", "24", "25", "26", "27"] {
        assert!(graph.get(gone).is_none(), "node {gone} left the graph");
    }
    assert_eq!(graph["28"]["inputs"]["audio"], json!(["22", 0]));
    assert_eq!(
        graph["7"]["inputs"]["file"],
        json!(format!("comfy_{}.mp4", &source[..16])),
        "the video slot takes the uploaded file's name"
    );
    let preflighted = preflighted(&fixture);
    for absent in [
        "AudioMerge",
        "AudioAdjustVolume",
        "LTXVReferenceAudio",
        "TrimAudioDuration",
    ] {
        assert!(!preflighted.iter().any(|class| class == absent), "{absent}");
    }
    let manifest = manifest_of(&fixture, &text);
    let sidecar = &manifest["audio_source"];
    assert!(sidecar["parameters"].get("audio_source").is_none());
    assert_eq!(sidecar["artifact_inputs"][0]["sha256"], source);
    assert_eq!(sidecar["artifact_inputs"][0]["ext"], "mp4");
    assert_eq!(
        sidecar["artifact_inputs"][0]["audio_streams"],
        json!([1]),
        "the audio track index is read from the MP4 boxes"
    );
    let kinds: Vec<&str> = manifest["outputs"]
        .as_array()
        .expect("rows")
        .iter()
        .map(|row| row["kind"].as_str().expect("kind"))
        .collect();
    assert_eq!(kinds, ["video", "audio"]);
    assert_eq!(sidecar["outputs"].as_array().expect("rows").len(), 2);
}

/// A video without an audio track is reported as none: honkbox never guesses
/// a stream index.
#[tokio::test]
async fn silent_source_reports_no_audio_stream() {
    let fixture = v2a_fixture("v2a-silent", false).await;
    let source = jobs::determinism::sha256_hex(&mp4_bytes(false));
    let response =
        routes::apps::run_comfy_workflow(&deps(&fixture), &v2a_request(&source, json!({}))).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED, "{text}");
    let sidecar = &manifest_of(&fixture, &text)["audio_source"];
    assert_eq!(sidecar["artifact_inputs"][0]["audio_streams"], json!([]));
}

/// `mix_original`: the original waveform and the generated track are both
/// inputs of the core `AudioMerge`, each behind a bounded-dB
/// `AudioAdjustVolume`; the merged track becomes the video's audio and the
/// separate audio artifact, and the sidecar records mode, method and gains.
#[tokio::test]
async fn mix_original_merges_both_tracks_under_bounded_gains() {
    let fixture = v2a_fixture("v2a-mix", true).await;
    let source = jobs::determinism::sha256_hex(&mp4_bytes(true));
    let extra = json!({
        "audio_source": {"kind": "enum", "value": "mix_original"},
        "merge_method": {"kind": "enum", "value": "mean"},
        "original_gain_db": {"kind": "i64", "value": 3},
        "generated_gain_db": {"kind": "i64", "value": -4}
    });
    let response =
        routes::apps::run_comfy_workflow(&deps(&fixture), &v2a_request(&source, extra)).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED, "{text}");
    let graph = submitted_graph(&fixture);
    for gone in ["26", "27"] {
        assert!(graph.get(gone).is_none(), "node {gone} left the graph");
    }
    assert_eq!(graph["25"]["inputs"]["merge_method"], "mean");
    assert_eq!(
        graph["23"]["inputs"],
        json!({"audio": ["8", 1], "volume": 3})
    );
    assert_eq!(
        graph["24"]["inputs"],
        json!({"audio": ["22", 0], "volume": -4})
    );
    assert_eq!(graph["28"]["inputs"]["audio"], json!(["25", 0]));
    assert_eq!(graph["30"]["inputs"]["audio"], json!(["25", 0]));
    let preflighted = preflighted(&fixture);
    for present in ["AudioMerge", "AudioAdjustVolume"] {
        assert!(
            preflighted.iter().any(|class| class == present),
            "{present}"
        );
    }
    for absent in ["LTXVReferenceAudio", "TrimAudioDuration"] {
        assert!(!preflighted.iter().any(|class| class == absent), "{absent}");
    }
    let manifest = manifest_of(&fixture, &text);
    let sidecar = &manifest["audio_source"];
    assert_eq!(sidecar["parameters"]["audio_source"], "mix_original");
    assert_eq!(sidecar["graph_inputs"]["merge_method"], "mean");
    assert_eq!(sidecar["graph_inputs"]["original_gain_db"], 3);
    assert_eq!(sidecar["graph_inputs"]["generated_gain_db"], -4);
    let rows = manifest["outputs"].as_array().expect("rows");
    assert_eq!(rows[1]["kind"], "audio");
    assert_eq!(rows[1]["lossless"], true, "FLAC is lossless");
    let pins = manifest["weights"].as_array().expect("pins");
    assert_eq!(pins.len(), 4, "the weights stay user-staged and pinned");
}

/// `reference_original`: a bounded 3 s trim of the original audio conditions
/// the sampler through `LTXVReferenceAudio`; the source audio track is never
/// substituted for the generated one, and the mix branch is absent.
#[tokio::test]
async fn reference_original_conditions_without_replacing_the_track() {
    let fixture = v2a_fixture("v2a-reference", true).await;
    let source = jobs::determinism::sha256_hex(&mp4_bytes(true));
    let extra = json!({"audio_source": {"kind": "enum", "value": "reference_original"}});
    let response =
        routes::apps::run_comfy_workflow(&deps(&fixture), &v2a_request(&source, extra)).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED, "{text}");
    let graph = submitted_graph(&fixture);
    for gone in ["23", "24", "25"] {
        assert!(graph.get(gone).is_none(), "node {gone} left the graph");
    }
    let guider = &graph["18"]["inputs"];
    assert_eq!(guider["model"], json!(["26", 0]));
    assert_eq!(guider["positive"], json!(["26", 1]));
    assert_eq!(guider["negative"], json!(["26", 2]));
    assert_eq!(graph["27"]["inputs"]["duration"], 3.0);
    assert_eq!(graph["28"]["inputs"]["audio"], json!(["22", 0]));
    assert_eq!(graph["30"]["inputs"]["audio"], json!(["22", 0]));
    let preflighted = preflighted(&fixture);
    for present in ["LTXVReferenceAudio", "TrimAudioDuration"] {
        assert!(
            preflighted.iter().any(|class| class == present),
            "{present}"
        );
    }
    assert!(!preflighted.iter().any(|class| class == "AudioMerge"));
    let sidecar = &manifest_of(&fixture, &text)["audio_source"];
    assert_eq!(sidecar["parameters"]["audio_source"], "reference_original");
    assert_eq!(sidecar["graph_inputs"]["reference_seconds"], 3.0);
}

/// A typed mode parameter is validated before any upstream call: an unknown
/// enum value, a wrong kind and an out-of-bounds gain are named 400s.
#[tokio::test]
async fn invalid_audio_source_parameters_are_named_400s() {
    for (name, extra, expected) in [
        (
            "v2a-bad-mode",
            json!({"audio_source": {"kind": "enum", "value": "duck"}}),
            "slot audio_source rejects value \"duck\"",
        ),
        (
            "v2a-bad-kind",
            json!({"audio_source": {"kind": "text", "value": "mix_original"}}),
            "slot audio_source expects enum",
        ),
        (
            "v2a-bad-method",
            json!({"merge_method": {"kind": "enum", "value": "sidechain"}}),
            "slot merge_method rejects value \"sidechain\"",
        ),
        (
            "v2a-bad-gain",
            json!({"original_gain_db": {"kind": "i64", "value": 101}}),
            "slot original_gain_db outside its bounds",
        ),
        (
            "v2a-bad-gain-type",
            json!({"generated_gain_db": {"kind": "i64", "value": "loud"}}),
            "slot generated_gain_db expects i64",
        ),
    ] {
        let fixture = v2a_fixture(name, true).await;
        let source = jobs::determinism::sha256_hex(&mp4_bytes(true));
        let response =
            routes::apps::run_comfy_workflow(&deps(&fixture), &v2a_request(&source, extra)).await;
        let (status, text, job_id) = body_of(response);
        assert_eq!(status, StatusCode::BAD_REQUEST, "{name}: {text}");
        let error = error_envelope(&text);
        assert_eq!(error["message"], expected, "{name}");
        assert_eq!(error["type"], "invalid_request_error", "{name}");
        assert!(job_id.is_empty(), "{name}: no job for a rejected request");
        assert!(
            fixture.fake.requests().is_empty(),
            "{name}: rejected before any upstream call"
        );
    }
}

/// An artifact slot that names no stored artifact is a 404 before preflight
/// work is trusted; a template whose modes leave a node unreachable, bind one
/// value twice, or misstate its required set fails at load by name.
#[test]
fn audio_source_template_declarations_fail_closed_by_name() {
    let refused = |edit: &dyn Fn(&mut Value)| -> String {
        let mut manifest = curated();
        edit(
            manifest["templates"]
                .as_array_mut()
                .expect("templates")
                .iter_mut()
                .find(|template| template["id"] == "ltx25-v2a-audio-source")
                .expect("shipped template"),
        );
        let error = routes::apps::WorkflowTemplates::parse(&serde_json::to_vec(&manifest).unwrap())
            .expect_err("the declaration must fail at load");
        error.message()
    };
    assert!(
        refused(&|template| {
            template["bindings"]
                .as_array_mut()
                .expect("bindings")
                .remove(0);
        })
        .contains("graph node unreachable in every mode")
    );
    assert!(
        refused(&|template| {
            let binding = template["bindings"][0].clone();
            template["bindings"]
                .as_array_mut()
                .expect("bindings")
                .push(binding);
        })
        .contains("duplicate binding")
    );
    assert!(
        refused(&|template| {
            template["required_class_types"]
                .as_array_mut()
                .expect("required")
                .push(json!("AudioMerge"));
        })
        .contains("required_class_types do not match graph")
    );
    assert!(
        refused(&|template| {
            let slot = template["slots"]
                .as_array_mut()
                .expect("slots")
                .iter_mut()
                .find(|slot| slot["name"] == "merge_method")
                .expect("slot");
            slot["choices"] = json!(["add", "add"]);
        })
        .contains("invalid template: enum choices")
    );
    assert!(
        refused(&|template| {
            template["slots"][0]["choices"] = json!(["a"]);
        })
        .contains("choices on a non-enum slot")
    );
    assert!(
        refused(&|template| {
            let slot = template["slots"]
                .as_array_mut()
                .expect("slots")
                .iter_mut()
                .find(|slot| slot["name"] == "original_gain_db")
                .expect("slot");
            slot["min"] = json!(5);
            slot["max"] = json!(-5);
        })
        .contains("invalid template: i64 bounds")
    );
    assert!(
        refused(&|template| {
            template["slots"][0]["min"] = json!(0);
        })
        .contains("bounds on a non-i64 slot")
    );
    // An empty choice set is never a closed enum.
    assert!(
        refused(&|template| {
            let slot = template["slots"]
                .as_array_mut()
                .expect("slots")
                .iter_mut()
                .find(|slot| slot["name"] == "merge_method")
                .expect("slot");
            slot["choices"] = json!([]);
        })
        .contains("invalid template: enum choices")
    );
}

/// The Wan 2.1 1.3B T2V template with staged weights. The fake answers the
/// muxed output with an MP4 and the frame output with two PNGs.
async fn wan_fixture(name: &str) -> Fixture {
    let (manifest, stage) = with_staged_weights(name, "wan21-t2v-1_3b");
    let mut fixture = fixture_with_script(
        name,
        0,
        ObjectInfo::Present,
        manifest,
        Script {
            outputs: json!({
                "11": {"images": [
                    {"filename": "clip.mp4", "subfolder": "", "type": "output"}
                ]},
                "12": {"images": [
                    {"filename": "frame0.png", "subfolder": "", "type": "output"},
                    {"filename": "frame1.png", "subfolder": "", "type": "output"}
                ]}
            }),
            views: Arc::new(|filename| {
                if filename.ends_with(".mp4") {
                    mp4_bytes(false)
                } else {
                    real_png(8, 8)
                }
            }),
        },
    )
    .await;
    fixture.config.roots.comfyui_dirs = vec![stage];
    fixture
}

/// Wan 2.1 1.3B T2V: one muxed MP4 and its frame sequence land in the job
/// bundle beside a `video` sidecar (frames, fps, size, seed, steps), with
/// the three staged weights pinned.
#[tokio::test]
async fn wan_template_puts_frames_and_sidecar_in_the_bundle() {
    let fixture = wan_fixture("wan-frames").await;
    let body = video_request("wan21-t2v-1_3b", json!({}));
    let response = routes::apps::run_comfy_workflow(&deps(&fixture), &body).await;
    let (status, text, _) = body_of(response);
    assert_eq!(status, StatusCode::ACCEPTED, "{text}");
    let manifest = manifest_of(&fixture, &text);
    let rows = manifest["outputs"].as_array().expect("output rows");
    let kinds: Vec<&str> = rows
        .iter()
        .map(|row| row["kind"].as_str().expect("kind"))
        .collect();
    assert_eq!(kinds, ["video", "frames", "frames"]);
    assert_eq!(rows[0]["lossless"], false);
    assert_eq!(rows[1]["lossless"], true);
    assert_eq!(
        rows[1]["sha256"],
        jobs::determinism::sha256_hex(&real_png(8, 8))
    );
    let sidecar = &manifest["video"];
    assert_eq!(sidecar["graph_inputs"]["frames"], 33);
    assert_eq!(sidecar["graph_inputs"]["fps"], 16.0);
    assert_eq!(sidecar["graph_inputs"]["width"], 832);
    assert_eq!(sidecar["graph_inputs"]["height"], 480);
    assert_eq!(sidecar["graph_inputs"]["steps"], 30);
    assert_eq!(sidecar["parameters"]["seed"], 42);
    assert_eq!(manifest["weights"].as_array().expect("pins").len(), 3);
    let graph = submitted_graph(&fixture);
    assert_eq!(graph["2"]["inputs"]["type"], "wan");
    assert_eq!(graph["8"]["inputs"]["sampler_name"], "uni_pc");
    assert_eq!(graph["12"]["inputs"]["images"], json!(["9", 0]));
    let preflighted = preflighted(&fixture);
    for present in ["ModelSamplingSD3", "EmptyHunyuanLatentVideo", "SaveImage"] {
        assert!(
            preflighted.iter().any(|class| class == present),
            "{present}"
        );
    }
    assert!(preflighted.iter().all(|class| !class.starts_with("LTXV")));
    let accepted: Value = serde_json::from_str(&text).expect("accepted body");
    let bundle = fixture
        .data_dir
        .join("jobs")
        .join(accepted["bundle"].as_str().expect("bundle id"));
    let mut files: Vec<String> = std::fs::read_dir(&bundle)
        .expect("bundle")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    files.sort();
    assert_eq!(
        files,
        [
            "comfy_11_0.mp4",
            "comfy_12_0.png",
            "comfy_12_1.png",
            "manifest.json"
        ],
        "frames and sidecar are bundle members"
    );
    for view in [
        "view?filename=clip.mp4",
        "view?filename=frame0.png",
        "view?filename=frame1.png",
    ] {
        assert!(
            fixture
                .fake
                .requests()
                .iter()
                .any(|request| request.starts_with("GET ") && request.contains(view)),
            "{view} fetched"
        );
    }
}
