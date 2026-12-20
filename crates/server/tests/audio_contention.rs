//! Audio/LLM slot contention (TASK-audio-residency-contention-policy):
//! STT and TTS reserve capacity in the shared `llm` ledger kind, so a busy
//! slot makes an audio request wait (bounded depth-1 queue) and a further
//! concurrent request gets the immediate `gpu_slot_busy` 429 — and the
//! time each audio route spent from admission start to the lease grant is
//! observable as the route-labeled
//! `honkbox_audio_admission_wait_seconds` histogram. Stub backends only:
//! no audio hardware, checkpoint, download, or new dependency.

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
#[path = "../src/salvo_app.rs"]
mod salvo_app;
#[allow(dead_code)]
#[path = "../src/salvo_middleware.rs"]
mod salvo_middleware;
#[allow(dead_code)]
#[path = "../src/salvo_routes/mod.rs"]
mod salvo_routes;
#[allow(dead_code)]
#[path = "../src/salvo_support.rs"]
mod salvo_support;
#[allow(dead_code)]
#[path = "../src/salvo_version.rs"]
mod salvo_version;
#[allow(dead_code)]
#[path = "../src/svg.rs"]
mod svg;
#[allow(dead_code)]
#[path = "../src/swap.rs"]
mod swap;
#[allow(dead_code)]
#[path = "../src/texture_postprocess.rs"]
mod texture_postprocess;

#[path = "support/listener.rs"]
mod listener;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, RwLock};
use std::time::{Duration, Instant};

use honkbox_api_types::{ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::{
    ChatRequest as WorkerChatRequest, ChatResponse, LlmError, LlmPipeline, StubLlm,
};
use listener::TestServer;
use reqwest::StatusCode;
use reqwest::header::HeaderMap;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

/// Serializes the process-global GPU slot (and the admission global this
/// binary reconfigures) across the tests; metric counters are process-wide
/// too, so assertions compare `>=`, never exact totals.
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// Park/notify pair the "generation" waits on until the test says go.
struct Gate {
    open: Mutex<bool>,
    signal: Condvar,
}

impl Gate {
    fn new() -> Self {
        Self {
            open: Mutex::new(false),
            signal: Condvar::new(),
        }
    }

    fn open(&self) {
        let mut open = self.open.lock().expect("gate lock");
        *open = true;
        self.signal.notify_all();
    }

    fn wait(&self) {
        let mut open = self.open.lock().expect("gate lock");
        while !*open {
            open = self.signal.wait(open).expect("gate wait");
        }
    }
}

/// Chat double: the FIRST call parks on the gate (a long "generation"
/// holding the shared `llm` slot), every later call returns immediately.
/// `parked` is set on entry to the gate wait, so it doubles as the test's
/// "slot is busy" signal.
struct ParkOnceLlm {
    gate: Arc<Gate>,
    parked: AtomicBool,
}

impl LlmPipeline for ParkOnceLlm {
    fn complete(&self, _req: &WorkerChatRequest) -> Result<ChatResponse, LlmError> {
        if !self.parked.swap(true, Ordering::SeqCst) {
            self.gate.wait();
        }
        Ok(ChatResponse {
            backend_id: self.backend_id().to_owned(),
            text: "ok".to_owned(),
            tokens: 1,
            prompt_tokens: 0,
            tool_calls: Vec::new(),
            millis: 0,
            ..ChatResponse::default()
        })
    }

    fn complete_stream(
        &self,
        _req: &WorkerChatRequest,
        _sink: &mut dyn FnMut(&str),
    ) -> Result<ChatResponse, LlmError> {
        Ok(ChatResponse {
            backend_id: self.backend_id().to_owned(),
            text: String::new(),
            tokens: 0,
            prompt_tokens: 0,
            tool_calls: Vec::new(),
            millis: 0,
            ..ChatResponse::default()
        })
    }

    fn backend_id(&self) -> &'static str {
        "park-once-test"
    }
}

fn entry(id: &str) -> ModelCatalogEntry {
    ModelCatalogEntry {
        provenance: None,
        aliases: Vec::new(),
        modality: honkbox_api_types::ModelModalities::empty(),
        id: id.to_owned(),
        slug: id.to_owned(),
        kind: ModelKind::Llm,
        owned_by: "local".to_owned(),
        context_length: None,
        max_output: None,
        thinking: false,
        tool_calling: false,
        modalities: vec!["text".to_owned()],
        capabilities: ModelCapabilities::for_kind(ModelKind::Llm),
        category: "root".to_owned(),
        path: format!("/models/{id}"),
        bytes: 1,
        metadata: None,
        components: Vec::new(),
    }
}

/// Config fixture with the chat LLM, the stub STT and the stub TTS all
/// validating against the same catalog: every one of them leases the same
/// `llm` slot.
fn test_app(llm: Arc<dyn LlmPipeline>) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(ModelCatalog {
            object: "list".to_owned(),
            data: vec![
                entry("llm:park.gguf"),
                entry("llm:stt-fake.gguf"),
                entry("llm:tts-fake.gguf"),
            ],
        }))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
        llm_model: Some("llm:park.gguf".to_owned()),
        stt_model: Some("llm:stt-fake.gguf".to_owned()),
        tts_model: Some("llm:tts-fake.gguf".to_owned()),
        llm,
        stt: Arc::new(StubStt),
        tts: Arc::new(StubTts),
        sd: Arc::new(honkbox_sd_core::StubPipeline),
        sd_model: None,
        swap: None,
        embed: Arc::new(swap::stub_embed_cache()),
        swap_max_ttl: Duration::from_hours(24),
        data_dir: None,
        artifacts: std::sync::Arc::new(crate::artifacts::Registry::new(
            None.clone(),
            crate::config::DEFAULT_ARTIFACT_MAX_BYTES,
        )),
        vram_budget: None,
        model_entries: Vec::new(),
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    })
}

/// `POST /v1/chat`; returns (status, headers, body text).
async fn chat(app: Arc<AppConfig>, body: Value) -> (StatusCode, HeaderMap, String) {
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/chat"))
                .json(&body),
        )
        .await;
    let result = (response.status, response.headers.clone(), response.text());
    server.shutdown().await;
    result
}

fn chat_body() -> Value {
    json!({
        "model": "llm:park.gguf",
        "messages": [{"role": "user", "content": "hi"}]
    })
}

/// `POST /v1/audio/speech` (stub TTS); returns (status, headers, body as
/// lossy text — wav bytes on 200, the error envelope on 429).
async fn speech(app: Arc<AppConfig>) -> (StatusCode, HeaderMap, String) {
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/audio/speech"))
                .json(&json!({
                    "model": "llm:tts-fake.gguf",
                    "input": "hello",
                    "voice": "af_heart"
                })),
        )
        .await;
    let result = (response.status, response.headers.clone(), response.text());
    server.shutdown().await;
    result
}

/// Wait (bounded) until the first chat has actually parked inside the slot.
async fn wait_parked(parked: &AtomicBool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !parked.load(Ordering::SeqCst) {
        assert!(Instant::now() < deadline, "first request never parked");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Numeric tail of the first exposition line with the given prefix.
fn series_value(body: &str, prefix: &str) -> u64 {
    body.lines()
        .find(|line| line.starts_with(prefix))
        .unwrap_or_else(|| panic!("missing series line: {prefix}"))
        .rsplit(' ')
        .next()
        .expect("series line has a value")
        .parse()
        .expect("series value parses as u64")
}

/// Wait (bounded) until one waiter is queued on the shared `llm` slot.
async fn wait_queued() {
    let deadline = Instant::now() + Duration::from_secs(5);
    while honkbox_residency::global()
        .stats(honkbox_residency::ResourceKind::Llm)
        .queue_depth
        == 0
    {
        assert!(Instant::now() < deadline, "speech never queued");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Restores the process-global admission bound and releases the parked chat
/// when the test scope ends, even on an assertion panic: the parked chat is a
/// blocking task and the runtime teardown waits for it, so a leak here turns
/// every failure into an indefinite hang that hides the real assertion.
struct ScopeReset {
    gate: Arc<Gate>,
}

impl Drop for ScopeReset {
    fn drop(&mut self) {
        self.gate.open();
        admission::configure(Duration::ZERO);
    }
}

/// The speech admission wait is recorded under the real audio route label
/// (never the `other` bucket), in the new histogram family.
#[allow(clippy::await_holding_lock)] // the lock IS the point: no sibling suite may touch the ledger meanwhile
#[tokio::test]
async fn speech_admission_wait_is_route_labeled() {
    let _slot = SLOT_LOCK.lock().await;
    // Lock order (documented on TEST_LEDGER_LOCK): SLOT_LOCK first, then the
    // ledger lock shared with the idol/admission suites in this binary.
    let _ledger = admission::TEST_LEDGER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let (status, _, body) = speech(test_app(Arc::new(StubLlm::default()))).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let server =
        TestServer::start(salvo_app::router(&test_app(Arc::new(StubLlm::default())))).await;
    let metrics = server.get("/metrics").await;
    assert_eq!(metrics.status, StatusCode::OK);
    let body = metrics.text();
    server.shutdown().await;

    assert!(
        body.contains("# TYPE honkbox_audio_admission_wait_seconds histogram"),
        "audio admission-wait family missing: {body}"
    );
    let count_line = "honkbox_audio_admission_wait_seconds_count{route=\"/v1/audio/speech\"}";
    assert!(series_value(&body, count_line) >= 1, "{body}");
    assert!(
        !body.contains("honkbox_audio_admission_wait_seconds_count{route=\"other\"}"),
        "audio waits must never fall into the other bucket: {body}"
    );
}

/// Contention: a chat holding the shared `llm` slot makes the speech
/// request QUEUE (it completes 200 once the slot frees), while a further
/// concurrent speech request gets the immediate `gpu_slot_busy` 429 with
/// the shared `Retry-After` hint — and the queued waiter's grant records
/// its admission wait on the speech route.
#[allow(clippy::await_holding_lock)] // the lock IS the point: no sibling suite may touch the ledger meanwhile
#[tokio::test]
async fn contended_speech_queues_then_extra_request_gets_gpu_slot_busy() {
    let _slot = SLOT_LOCK.lock().await;
    // Lock order (documented on TEST_LEDGER_LOCK): SLOT_LOCK first, then the
    // ledger lock shared with the idol/admission suites in this binary.
    let _ledger = admission::TEST_LEDGER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    admission::configure(Duration::from_secs(10));

    let gate = Arc::new(Gate::new());
    let _reset = ScopeReset {
        gate: Arc::clone(&gate),
    };
    let llm = Arc::new(ParkOnceLlm {
        gate: Arc::clone(&gate),
        parked: AtomicBool::new(false),
    });
    let app = test_app(llm.clone());

    // A: chat takes the slot and parks.
    let first = tokio::spawn(chat(app.clone(), chat_body()));
    wait_parked(&llm.parked).await;

    // B: speech sees the busy slot → queues (one waiter allowed). Sync on the
    // ledger queue depth, not a sleep.
    let second = tokio::spawn(speech(app.clone()));
    wait_queued().await;

    // C: the queue is full → immediate 429 gpu_slot_busy, no waiting.
    let started = Instant::now();
    let (status, headers, body) = speech(app.clone()).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{body}");
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "queue_full must be immediate"
    );
    assert!(body.contains("gpu_slot_busy"), "{body}");
    assert_eq!(
        headers.get("retry-after").map(|v| v.to_str().unwrap()),
        Some("1")
    );

    // Release A: the queued speech request acquires the freed slot → 200.
    gate.open();
    let (status_a, _, body_a) = tokio::time::timeout(Duration::from_secs(5), first)
        .await
        .expect("first completes")
        .unwrap();
    assert_eq!(status_a, StatusCode::OK, "{body_a}");
    let (status_b, _, body_b) = tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .expect("queued speech acquires within the window")
        .unwrap();
    assert_eq!(status_b, StatusCode::OK, "{body_b}");

    // The queued speech grant recorded its admission wait on the route.
    let server =
        TestServer::start(salvo_app::router(&test_app(Arc::new(StubLlm::default())))).await;
    let metrics = server.get("/metrics").await;
    let body = metrics.text();
    server.shutdown().await;
    // Process-wide counters: never depend on a sibling test having run first.
    // The queued grant must have recorded one observation with a real wait.
    let count_line = "honkbox_audio_admission_wait_seconds_count{route=\"/v1/audio/speech\"}";
    assert!(series_value(&body, count_line) >= 1, "{body}");
    let sum_line = "honkbox_audio_admission_wait_seconds_sum{route=\"/v1/audio/speech\"}";
    assert!(
        body.lines()
            .any(|line| line.starts_with(sum_line) && !line.ends_with(" 0.000000000")),
        "the queued speech grant must record a non-zero wait: {body}"
    );

    admission::configure(Duration::ZERO);
}

/// `POST /v1/transcribe` (stub STT; raw `audio/pcm-s16le` upload, no model
/// param so the default model passes validation); returns (status, headers,
/// body text — transcript JSON on 200, the error text on failure).
async fn transcribe(app: Arc<AppConfig>) -> (StatusCode, HeaderMap, String) {
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/transcribe?sample_rate=8000"))
                .header("content-type", "audio/pcm-s16le")
                .body(vec![0u8, 0]),
        )
        .await;
    let result = (response.status, response.headers.clone(), response.text());
    server.shutdown().await;
    result
}

/// `POST /v1/synthesize` (stub TTS); returns (status, headers, body text —
/// wav bytes on 200, the error text on 429).
async fn synthesize(app: Arc<AppConfig>) -> (StatusCode, HeaderMap, String) {
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/synthesize"))
                .json(&json!({
                    "model": "llm:tts-fake.gguf",
                    "text": "hello"
                })),
        )
        .await;
    let result = (response.status, response.headers.clone(), response.text());
    server.shutdown().await;
    result
}

/// The native `/v1/transcribe` admission wait is recorded under the real
/// route label in the shared histogram family (the handler previously
/// acquired the `llm` slot without recording anything).
#[allow(clippy::await_holding_lock)] // the lock IS the point: no sibling suite may touch the ledger meanwhile
#[tokio::test]
async fn native_transcribe_admission_wait_is_route_labeled() {
    let _slot = SLOT_LOCK.lock().await;
    // Lock order (documented on TEST_LEDGER_LOCK): SLOT_LOCK first, then the
    // ledger lock shared with the idol/admission suites in this binary.
    let _ledger = admission::TEST_LEDGER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let (status, _, body) = transcribe(test_app(Arc::new(StubLlm::default()))).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let server =
        TestServer::start(salvo_app::router(&test_app(Arc::new(StubLlm::default())))).await;
    let metrics = server.get("/metrics").await;
    assert_eq!(metrics.status, StatusCode::OK);
    let body = metrics.text();
    server.shutdown().await;

    let count_line = "honkbox_audio_admission_wait_seconds_count{route=\"/v1/transcribe\"}";
    assert!(series_value(&body, count_line) >= 1, "{body}");
    assert!(
        !body.contains("honkbox_audio_admission_wait_seconds_count{route=\"other\"}"),
        "audio waits must never fall into the other bucket: {body}"
    );
}

/// The native `/v1/synthesize` admission wait is recorded under the real
/// route label in the shared histogram family.
#[allow(clippy::await_holding_lock)] // the lock IS the point: no sibling suite may touch the ledger meanwhile
#[tokio::test]
async fn native_synthesize_admission_wait_is_route_labeled() {
    let _slot = SLOT_LOCK.lock().await;
    let _ledger = admission::TEST_LEDGER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);

    let (status, _, body) = synthesize(test_app(Arc::new(StubLlm::default()))).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let server =
        TestServer::start(salvo_app::router(&test_app(Arc::new(StubLlm::default())))).await;
    let metrics = server.get("/metrics").await;
    let body = metrics.text();
    server.shutdown().await;

    let count_line = "honkbox_audio_admission_wait_seconds_count{route=\"/v1/synthesize\"}";
    assert!(series_value(&body, count_line) >= 1, "{body}");
    assert!(
        !body.contains("honkbox_audio_admission_wait_seconds_count{route=\"other\"}"),
        "audio waits must never fall into the other bucket: {body}"
    );
}

/// Contention: a chat holding the shared `llm` slot makes the native
/// transcribe request QUEUE and, once granted, record a NON-ZERO admission
/// wait on the `/v1/transcribe` label (the busy-slot wait path).
#[allow(clippy::await_holding_lock)] // the lock IS the point: no sibling suite may touch the ledger meanwhile
#[tokio::test]
async fn contended_native_transcribe_records_nonzero_wait() {
    let _slot = SLOT_LOCK.lock().await;
    let _ledger = admission::TEST_LEDGER_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    admission::configure(Duration::from_secs(10));

    let gate = Arc::new(Gate::new());
    let _reset = ScopeReset {
        gate: Arc::clone(&gate),
    };
    let llm = Arc::new(ParkOnceLlm {
        gate: Arc::clone(&gate),
        parked: AtomicBool::new(false),
    });
    let app = test_app(llm.clone());

    // A: chat takes the slot and parks.
    let first = tokio::spawn(chat(app.clone(), chat_body()));
    wait_parked(&llm.parked).await;

    // B: transcribe sees the busy slot and queues; sync on the ledger queue
    // depth, not a sleep.
    let second = tokio::spawn(transcribe(app.clone()));
    wait_queued().await;

    // Release A: the queued transcribe acquires the freed slot → 200, and
    // its grant observed a real wait.
    gate.open();
    let (status_b, _, body_b) = tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .expect("queued transcribe acquires within the window")
        .unwrap();
    assert_eq!(status_b, StatusCode::OK, "{body_b}");
    let (status_a, _, body_a) = tokio::time::timeout(Duration::from_secs(5), first)
        .await
        .expect("first completes")
        .unwrap();
    assert_eq!(status_a, StatusCode::OK, "{body_a}");

    let server =
        TestServer::start(salvo_app::router(&test_app(Arc::new(StubLlm::default())))).await;
    let metrics = server.get("/metrics").await;
    let body = metrics.text();
    server.shutdown().await;
    let count_line = "honkbox_audio_admission_wait_seconds_count{route=\"/v1/transcribe\"}";
    assert!(series_value(&body, count_line) >= 1, "{body}");
    let sum_line = "honkbox_audio_admission_wait_seconds_sum{route=\"/v1/transcribe\"}";
    assert!(
        body.lines()
            .any(|line| line.starts_with(sum_line) && !line.ends_with(" 0.000000000")),
        "the queued transcribe grant must record a non-zero wait: {body}"
    );

    admission::configure(Duration::ZERO);
}
