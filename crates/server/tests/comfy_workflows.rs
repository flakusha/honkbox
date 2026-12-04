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
    let dir = std::env::temp_dir().join(format!("honkbox-comfy-{}-{name}", std::process::id()));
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
    let excerpt = String::from_utf8_lossy(&body[..body.len().min(512)]);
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
    assert!(!bundle.is_empty());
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
    assert!(fixture.registry.list().is_empty());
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
    assert!(fixture.registry.list().is_empty());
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
    assert!(job_id.is_empty());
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
    assert!(job_id.is_empty());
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
            assert_eq!(output.media_key, "images", "{id}/{version} output");
            assert_eq!(output.ext, "png", "{id}/{version} output");
        }
        for class in &template.required {
            if class.starts_with("UNKNOWN_") {
                unknown.push(format!("{id}/{class}"));
            }
        }
    }
    unknown.sort();
    assert_eq!(
        unknown,
        vec![
            "ambient-loop/UNKNOWN_MUSICGEN".to_owned(),
            "sfx-spot/UNKNOWN_MUSICGEN".to_owned(),
        ]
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
    let manifest: Value = serde_json::from_slice(MANIFEST).expect("curated manifest JSON");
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
    fixture_with_script(
        name,
        0,
        ObjectInfo::Present,
        manifest,
        Script {
            outputs: Value::Object(outputs),
            views: Arc::new(view),
        },
    )
    .await
}

/// The request for the CHORD map set: pinned to the shipped digest, driven
/// by one uploaded image artifact.
fn map_set_request(artifact: &[u8]) -> Vec<u8> {
    const LOCK: &[u8] = include_bytes!("../assets/comfy_workflows/templates.lock.json");
    let lock: Value = serde_json::from_slice(LOCK).expect("lock JSON");
    let pin = lock["templates"]
        .as_array()
        .expect("pinned templates")
        .iter()
        .find(|entry| entry["id"] == "texture-image-to-pbr")
        .expect("texture-image-to-pbr pin")["graph_sha256"]
        .as_str()
        .expect("digest")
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
    let body = map_set_request(&source);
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
    let body = map_set_request(&source);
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
/// (loopback base URL) and `HONKBOX_COMFYUI_CHORD_CKPT` (the checkpoint file
/// name the installed node pack lists). The shipped CHORD template is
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
    let fixture = fixture_with_script(
        "map-set-live",
        0,
        ObjectInfo::Present,
        manifest,
        Script::single(),
    )
    .await;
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
