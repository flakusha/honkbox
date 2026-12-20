//! `/v1/audio/transcriptions` + `/v1/audio/speech` (REQ-9): the `OpenAI`
//! wire shapes over the existing real STT/TTS workers. Covers the
//! acceptance checklist: multipart transcription matching the native
//! `/v1/transcribe` transcript for the same audio, `verbose_json` with the
//! worker's timestamped segments, `audio/wav` speech bytes matching the
//! native `/v1/synthesize` output for the same input, the octet-stream
//! RIFF sniff (the `openai` SDK's file content type), pcm-s16le +
//! `sample_rate`, and the explicit error envelopes. The native routes are
//! exercised only for parity — they are unchanged.

// No lib target on this binary crate, so include the modules directly.
// This binary exercises the audio surfaces of `routes.rs`; every included
// module carries `allow(dead_code)` for the unused rest.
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

use std::sync::{Arc, LazyLock, RwLock};

use honkbox_api_types::{ModelCapabilities, ModelCatalog, ModelCatalogEntry, ModelKind};
use honkbox_audio_worker::{
    KOKORO_BACKEND_ID, KOKORO_VOICES, StubStt, StubTts, SynthesizeRequest, SynthesizedAudio,
    TtsError, TtsPipeline, encode_wav,
};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use serde_json::{Value, json};

use routes::{AppConfig, AuthConfig};

/// Serializes the process-global GPU slot across this binary's tests:
/// parallel requests could otherwise race the one slot into a spurious
/// 429 (same pattern as `completions.rs`/`embeddings.rs`).
static SLOT_LOCK: LazyLock<tokio::sync::Mutex<()>> = LazyLock::new(|| tokio::sync::Mutex::new(()));

/// One fake STT/TTS catalog entry (the audio routes validate against the
/// catalog the same way the native routes do).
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

fn catalog_with(ids: &[&str]) -> ModelCatalog {
    ModelCatalog {
        object: "list".to_owned(),
        data: ids.iter().map(|id| entry(id)).collect(),
    }
}

fn test_app() -> Arc<AppConfig> {
    test_app_with_tts(Arc::new(StubTts))
}

/// Config fixture with an explicit TTS backend for the voices dispatch test.
fn test_app_with_tts(tts: Arc<dyn TtsPipeline>) -> Arc<AppConfig> {
    Arc::new(AppConfig {
        recognition: Arc::new(honkbox_recognition_worker::StubRecognition),
        auth: AuthConfig::default(),
        dev: false,
        web_dist_dir: "web-dist".into(),
        catalog: Arc::new(RwLock::new(Arc::new(catalog_with(&[
            "llm:stt-fake.gguf",
            "llm:tts-fake.gguf",
        ])))),
        roots: honkbox_registry::ModelRoots {
            llm_dirs: Vec::new(),
            comfyui_dirs: Vec::new(),
            stt_dirs: Vec::new(),
            tts_dirs: Vec::new(),
            ocr_dirs: Vec::new(),
        },
        llm_model: None,
        stt_model: Some("llm:stt-fake.gguf".to_owned()),
        tts_model: Some("llm:tts-fake.gguf".to_owned()),
        llm: Arc::new(StubLlm::default()),
        stt: Arc::new(StubStt),
        tts,
        sd: Arc::new(honkbox_sd_core::StubPipeline),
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
        downloads: Arc::new(downloads::DownloadManager::new(None).expect("download manager")),
    })
}

/// One multipart form part.
struct Part {
    name: &'static str,
    filename: Option<&'static str>,
    content_type: Option<&'static str>,
    data: Vec<u8>,
}

fn part(name: &'static str, text: &str) -> Part {
    Part {
        name,
        filename: None,
        content_type: None,
        data: text.as_bytes().to_vec(),
    }
}

/// Encode parts into a multipart/form-data body (boundary included in the
/// returned content-type value).
fn multipart_body(parts: &[Part]) -> (String, Vec<u8>) {
    let boundary = "honkbox-audio-test";
    let mut body = Vec::new();
    for one in parts {
        body.extend_from_slice(
            format!(
                "--{boundary}\r\ncontent-disposition: form-data; name=\"{}\"",
                one.name
            )
            .as_bytes(),
        );
        if let Some(filename) = one.filename {
            body.extend_from_slice(format!("; filename=\"{filename}\"\r\n").as_bytes());
        } else {
            body.extend_from_slice(b"\r\n");
        }
        if let Some(content_type) = one.content_type {
            body.extend_from_slice(format!("content-type: {content_type}\r\n").as_bytes());
        }
        body.extend_from_slice(b"\r\n");
        body.extend_from_slice(&one.data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    (format!("multipart/form-data; boundary={boundary}"), body)
}

/// 100 ms of 16 kHz s16 sine, as a wav container (valid RIFF payload for
/// the STT workers).
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn test_wav() -> Vec<u8> {
    let rate = 16_000.0_f32;
    let pcm: Vec<i16> = (0..1_600)
        .map(|i| {
            let t = i as f32 / rate;
            (0.5 * (2.0 * std::f32::consts::PI * t * 440.0).sin() * f32::from(i16::MAX)) as i16
        })
        .collect();
    encode_wav(16_000, &pcm).expect("encode wav")
}

/// Minimal request spec used by the existing wire assertions. It keeps the
/// tests focused on status/headers/bytes instead of a framework builder.
struct Request {
    method: String,
    uri: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

struct RequestBuilder(Request);

impl Request {
    fn builder() -> RequestBuilder {
        RequestBuilder(Request {
            method: "GET".to_owned(),
            uri: "/".to_owned(),
            headers: Vec::new(),
            body: Vec::new(),
        })
    }
}

impl RequestBuilder {
    fn method(mut self, method: &str) -> Self {
        method.clone_into(&mut self.0.method);
        self
    }

    fn uri(mut self, uri: &str) -> Self {
        uri.clone_into(&mut self.0.uri);
        self
    }

    fn header(mut self, name: &str, value: &str) -> Self {
        self.0.headers.push((name.to_owned(), value.to_owned()));
        self
    }

    fn body(mut self, body: Vec<u8>) -> Request {
        self.0.body = body;
        self.0
    }
}

struct Body;

impl Body {
    fn from<T: Into<Vec<u8>>>(value: T) -> Vec<u8> {
        value.into()
    }

    fn empty() -> Vec<u8> {
        Vec::new()
    }
}

/// Fire a request at the app; returns (status, content-type, body bytes).
async fn send(app: Arc<AppConfig>, request: Request) -> (StatusCode, String, Vec<u8>) {
    let server = TestServer::start(salvo_app::router(&app)).await;
    let mut builder =
        TestServer::client().request(request.method.parse().unwrap(), server.url(&request.uri));
    for (name, value) in request.headers {
        builder = builder.header(name, value);
    }
    let response = server.request(builder.body(request.body)).await;
    let content_type = response
        .headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .to_owned();
    let bytes = response.body;
    let status = response.status;
    server.shutdown().await;
    (status, content_type, bytes)
}

async fn post_json(app: Arc<AppConfig>, uri: &str, body: Value) -> (StatusCode, String, Vec<u8>) {
    send(
        app,
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string())),
    )
    .await
}

/// TASK-speech-input-cap: `input` over the 4096-character cap is a named
/// 400 (`input_too_long`) — rejected, never truncated. The cap is counted
/// in CHARACTERS: a multibyte string of 4097 characters is over the cap
/// even though it is far smaller than any byte-based guess.
#[tokio::test]
async fn speech_input_over_cap_is_rejected_not_clamped() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, _, bytes) = post_json(
        test_app(),
        "/v1/audio/speech",
        json!({"input": "a".repeat(4097)}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&bytes).expect("envelope");
    assert_eq!(parsed["error"]["code"], "input_too_long", "{parsed}");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("4097") && m.contains("cap is 4096")),
        "message names actual and cap: {parsed}"
    );
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("not truncated")),
        "reject-not-clamp is explicit: {parsed}"
    );

    // Multibyte counting: 4097 CJK characters (12 KB of UTF-8) is over the
    // cap — the limit is not a byte limit.
    let (status, _, _) = post_json(
        test_app(),
        "/v1/audio/speech",
        json!({"input": "字".repeat(4097)}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

/// TASK-speech-input-cap: at-cap (4096 characters) requests are unchanged —
/// the stub TTS synthesizes them normally, and whitespace-only handling is
/// untouched (the pre-existing `input is required` 400).
#[tokio::test]
async fn speech_input_at_cap_still_synthesizes() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, content_type, bytes) = post_json(
        test_app(),
        "/v1/audio/speech",
        json!({"input": "h".repeat(4096)}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "audio/wav");
    assert!(bytes.starts_with(b"RIFF"), "wav container intact");
}

/// REQ-9 acceptance: the multipart transcription matches the native
/// `/v1/transcribe` transcript for the same wav bytes.
#[tokio::test]
async fn transcriptions_multipart_matches_native() {
    let _slot = SLOT_LOCK.lock().await;
    let wav = test_wav();
    // Multipart, model named.
    let (content_type, body) = multipart_body(&[
        part("model", "llm:stt-fake.gguf"),
        Part {
            name: "file",
            filename: Some("clip.wav"),
            content_type: Some("audio/wav"),
            data: wav.clone(),
        },
    ]);
    let (status, response_type, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert!(
        response_type.starts_with("application/json"),
        "{response_type}"
    );
    let parsed: Value = serde_json::from_slice(&bytes).expect("JSON");
    assert_eq!(parsed["text"], "stub transcription", "{parsed}");
    assert!(parsed.get("segments").is_none(), "plain shape: {parsed}");

    // Native route, same bytes (plus its required model query), same
    // transcript.
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/transcribe?model=llm%3Astt-fake.gguf")
            .header("content-type", "audio/wav")
            .body(Body::from(wav)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let native: Value = serde_json::from_slice(&bytes).expect("JSON");
    assert_eq!(native["text"], parsed["text"], "{native}");
}

/// REQ-9 acceptance: `response_format=verbose_json` adds the worker's
/// timestamped segments (honkbox ms-integer segment shape).
#[tokio::test]
async fn transcriptions_verbose_json_carries_segments() {
    let _slot = SLOT_LOCK.lock().await;
    let (content_type, body) = multipart_body(&[
        part("response_format", "verbose_json"),
        Part {
            name: "file",
            filename: Some("clip.wav"),
            content_type: Some("audio/wav"),
            data: test_wav(),
        },
    ]);
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let parsed: Value = serde_json::from_slice(&bytes).expect("JSON");
    assert_eq!(parsed["text"], "stub transcription");
    let segments = parsed["segments"].as_array().expect("segments");
    assert_eq!(segments.len(), 1, "{parsed}");
    assert_eq!(segments[0]["start_ms"], 0);
    assert_eq!(segments[0]["end_ms"], 100, "1600 samples @16kHz");
    assert_eq!(segments[0]["text"], "stub transcription");
}

/// The `openai` SDK sends file parts as `application/octet-stream`: the
/// RIFF sniff accepts a real wav container under that content type.
#[tokio::test]
async fn transcriptions_octet_stream_sniffs_riff() {
    let _slot = SLOT_LOCK.lock().await;
    let (content_type, body) = multipart_body(&[Part {
        name: "file",
        filename: Some("clip.bin"),
        content_type: Some("application/octet-stream"),
        data: test_wav(),
    }]);
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let parsed: Value = serde_json::from_slice(&bytes).expect("JSON");
    assert_eq!(parsed["text"], "stub transcription");
}

/// pcm-s16le uploads ride the native contract: `sample_rate` from the
/// form field, or the query param carried over.
#[tokio::test]
async fn transcriptions_pcm_s16le_with_sample_rate() {
    let _slot = SLOT_LOCK.lock().await;
    let pcm: Vec<u8> = [0_i16, 100, -100, 500]
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();
    // Form field.
    let (content_type, body) = multipart_body(&[
        part("sample_rate", "16000"),
        Part {
            name: "file",
            filename: None,
            content_type: Some("audio/pcm-s16le"),
            data: pcm.clone(),
        },
    ]);
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    // Query param carried over.
    let (content_type, body) = multipart_body(&[Part {
        name: "file",
        filename: None,
        content_type: Some("audio/pcm-s16le"),
        data: pcm,
    }]);
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions?sample_rate=8000")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
}

/// Explicit rejections: missing `file`, unknown `model`, unsupported
/// `response_format`, non-audio payload — each an `OpenAI` envelope.
#[tokio::test]
async fn transcriptions_rejections_are_envelopes() {
    let _slot = SLOT_LOCK.lock().await;
    // Missing file.
    let (content_type, body) = multipart_body(&[part("model", "llm:stt-fake.gguf")]);
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&bytes).expect("envelope");
    assert!(parsed["error"]["message"].is_string(), "{parsed}");

    // Unknown model.
    let (content_type, body) = multipart_body(&[
        part("model", "llm:nope.gguf"),
        Part {
            name: "file",
            filename: None,
            content_type: Some("audio/wav"),
            data: test_wav(),
        },
    ]);
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&bytes).expect("envelope");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("unknown model")),
        "{parsed}"
    );

    // Unsupported response_format (`srt`/`vtt` are supported now; an
    // unknown format stays an explicit 400 envelope).
    let (content_type, body) = multipart_body(&[
        part("response_format", "html"),
        Part {
            name: "file",
            filename: None,
            content_type: Some("audio/wav"),
            data: test_wav(),
        },
    ]);
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&bytes).expect("envelope");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("unsupported response_format")),
        "{parsed}"
    );

    // Non-audio payload under octet-stream.
    let (content_type, body) = multipart_body(&[Part {
        name: "file",
        filename: None,
        content_type: Some("application/octet-stream"),
        data: b"definitely not audio".to_vec(),
    }]);
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(status, StatusCode::UNSUPPORTED_MEDIA_TYPE);
    let parsed: Value = serde_json::from_slice(&bytes).expect("envelope");
    assert!(parsed["error"]["message"].is_string(), "{parsed}");
}

/// The native `/v1/synthesize` twin enforces the SAME boundary as
/// `/v1/audio/speech` (TASK-speech-input-cap): same worker, same cap,
/// reject-not-clamp — a route without the check would be the bypass.
#[tokio::test]
async fn synthesize_input_over_cap_is_rejected() {
    let app = test_app();
    let over_cap = "a".repeat(4097);
    // The cap is checked BEFORE the route registers a job or takes the GPU
    // slot: a gated 400 carries no `X-Job-Id`, so this request never reached
    // the ledger and needs no slot lock (the GPU-slot audit requires that
    // pin).
    let server = TestServer::start(salvo_app::router(&app)).await;
    let response = server
        .request(
            TestServer::client()
                .post(server.url("/v1/synthesize"))
                .header("content-type", "application/json")
                .body(
                    json!({
                        "model": "llm:tts-fake.gguf",
                        "text": over_cap,
                        "voice": "af_heart"
                    })
                    .to_string(),
                ),
        )
        .await;
    assert_eq!(response.status, StatusCode::BAD_REQUEST);
    assert!(
        response.headers.get("x-job-id").is_none(),
        "a gated 400 must not reach the GPU slot"
    );
    let body = String::from_utf8(response.body).expect("utf8 error body");
    server.shutdown().await;
    assert!(body.contains("cap is 4096"), "{body}");
    assert!(body.contains("rejected, not truncated"), "{body}");
    // Blank text is rejected on the twin too (speech parity). Full valid
    // shape so deserialization succeeds and the ROUTE boundary runs.
    let (status, _, body) = post_json(
        app,
        "/v1/synthesize",
        json!({"model": "llm:tts-fake.gguf", "text": "   ", "voice": "af_heart"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let body = String::from_utf8(body).expect("utf8 error body");
    assert!(body.contains("text is required"), "{body}");
}

/// REQ-9 acceptance: `/v1/audio/speech` returns `audio/wav` bytes that
/// match the native `/v1/synthesize` output for the same input.
#[tokio::test]
async fn speech_wav_matches_native_synthesize() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, content_type, bytes) = post_json(
        test_app(),
        "/v1/audio/speech",
        json!({
            "model": "llm:tts-fake.gguf",
            "input": "hello honkbox",
            "voice": "af_heart"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "audio/wav", "{content_type}");
    assert!(bytes.starts_with(b"RIFF"), "not a wav container");
    // Native route, same text + voice → byte-identical output.
    let (native_status, native_type, native_bytes) = post_json(
        test_app(),
        "/v1/synthesize",
        json!({
            "model": "llm:tts-fake.gguf",
            "text": "hello honkbox",
            "voice": "af_heart"
        }),
    )
    .await;
    assert_eq!(native_status, StatusCode::OK);
    assert_eq!(native_type, "audio/wav");
    assert_eq!(bytes, native_bytes, "speech bytes must match synthesize");
    // Server-default model (no `model` field) rides the configured default.
    let (status, content_type, bytes) = post_json(
        test_app(),
        "/v1/audio/speech",
        json!({"input": "default model"}),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    assert_eq!(content_type, "audio/wav");
    assert!(bytes.starts_with(b"RIFF"));
}

/// Speech rejections: unknown model, empty input, non-wav `response_format`
/// — each an `OpenAI` envelope.
#[tokio::test]
async fn speech_rejections_are_envelopes() {
    let _slot = SLOT_LOCK.lock().await;
    // Unknown model.
    let (status, _, bytes) = post_json(
        test_app(),
        "/v1/audio/speech",
        json!({"model": "llm:nope.gguf", "input": "hi"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&bytes).expect("envelope");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("unknown model")),
        "{parsed}"
    );

    // Empty input.
    let (status, _, bytes) =
        post_json(test_app(), "/v1/audio/speech", json!({"input": "   "})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&bytes).expect("envelope");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("input is required")),
        "{parsed}"
    );

    // Unsupported response_format.
    let (status, _, bytes) = post_json(
        test_app(),
        "/v1/audio/speech",
        json!({"input": "hi", "response_format": "mp3"}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&bytes).expect("envelope");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("unsupported response_format")),
        "{parsed}"
    );
}

/// Speech `response_format: "pcm"`: raw little-endian s16 mono samples —
/// the exact bytes the wav path wraps, minus the 44-byte RIFF header (`OpenAI`
/// pcm semantics). The stub output is deterministic, so both requests here
/// synthesize identical samples.
#[tokio::test]
async fn speech_pcm_is_raw_s16le() {
    let _slot = SLOT_LOCK.lock().await;
    let (status, ct, pcm) = post_json(
        test_app(),
        "/v1/audio/speech",
        json!({"input": "hi", "response_format": "pcm"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ct, "audio/pcm-s16le");
    assert!(pcm.len() % 2 == 0, "s16le payload must be even");

    let (status, ct, wav) = post_json(test_app(), "/v1/audio/speech", json!({"input": "hi"})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ct, "audio/wav");
    assert!(wav.starts_with(b"RIFF"), "wav path keeps the container");
    assert_eq!(pcm.len() + 44, wav.len(), "44-byte header difference");
    assert_eq!(&wav[44..], &pcm[..], "same samples, container omitted");
}

/// Speech `response_format: "flac"` / `"opus"`: container magic + MIME.
/// Same stub PCM as the wav path — only the container differs, so magic
/// bytes plus the content type are the contract (sample accuracy is pinned
/// in the worker's own round-trip tests).
#[tokio::test]
async fn speech_flac_and_opus_containers() {
    let _slot = SLOT_LOCK.lock().await;
    let cases = [
        ("flac", "audio/flac", b"fLaC".as_slice()),
        ("opus", "audio/ogg", b"OggS".as_slice()),
    ];
    for (format, want_type, magic) in cases {
        let (status, ct, bytes) = post_json(
            test_app(),
            "/v1/audio/speech",
            json!({"input": "hi", "response_format": format}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "({format})");
        assert_eq!(ct, want_type, "({format})");
        assert!(bytes.starts_with(magic), "({format}) wrong magic");
        assert!(!bytes.is_empty(), "({format}) empty payload");
    }
}

/// Test-only TTS backend with a distinct `backend_id`; synthesis delegates to
/// the stub so `/v1/audio/speech` stays cheap and deterministic.
struct NamedTts(&'static str);

impl TtsPipeline for NamedTts {
    fn synthesize(&self, req: &SynthesizeRequest) -> Result<SynthesizedAudio, TtsError> {
        StubTts.synthesize(req)
    }

    fn backend_id(&self) -> &'static str {
        self.0
    }
}

/// Test-only Kokoro-like TTS: records the `voice` the route hands to the
/// worker, then delegates audio to the stub (cheap and deterministic).
/// Unlike `StubTts`, it observes `req.voice`, so the advertised-id round trip
/// is assertable.
struct RecordingTts {
    voices: Arc<std::sync::Mutex<Vec<Option<String>>>>,
}

impl TtsPipeline for RecordingTts {
    fn synthesize(&self, req: &SynthesizeRequest) -> Result<SynthesizedAudio, TtsError> {
        self.voices
            .lock()
            .expect("voice log poisoned")
            .push(req.voice.clone());
        StubTts.synthesize(req)
    }

    fn backend_id(&self) -> &'static str {
        KOKORO_BACKEND_ID
    }
}

async fn get_voices(app: Arc<AppConfig>) -> (StatusCode, String, Value) {
    let (status, ct, bytes) = send(
        app,
        Request::builder()
            .method("GET")
            .uri("/v1/audio/voices")
            .body(Body::empty()),
    )
    .await;
    (
        status,
        ct,
        serde_json::from_slice(&bytes).expect("list envelope"),
    )
}

/// `GET /v1/audio/voices`: the list belongs to the loaded backend. A
/// non-Kokoro backend advertises none, so no Kokoro id leaks; the envelope
/// stays stable.
#[tokio::test]
async fn voices_for_non_kokoro_backends_are_empty() {
    for tts in [
        Arc::new(StubTts) as Arc<dyn TtsPipeline>,
        Arc::new(NamedTts("other-tts")),
        // A Kokoro-like near miss must not inherit the static voice set.
        Arc::new(NamedTts("kokoro-cpu-experimental")),
    ] {
        let (status, ct, parsed) = get_voices(test_app_with_tts(tts)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(ct.starts_with("application/json"), "{ct}");
        assert_eq!(parsed["object"], "list");
        assert_eq!(parsed["data"], json!([]), "{parsed}");
        let data = parsed["data"].as_array().expect("data array");
        assert!(
            data.iter().all(|v| {
                let id = v["id"].as_str().unwrap_or("");
                !KOKORO_VOICES.contains(&id)
            }),
            "a non-Kokoro backend leaked a Kokoro id: {parsed}"
        );
    }
}

/// `GET /v1/audio/voices`: the Kokoro backend advertises exactly its static
/// set, and every advertised id reaches `/v1/audio/speech` as that request's
/// `voice` (proved by a recording fake; `StubTts` ignores `req.voice`).
#[tokio::test]
async fn voices_for_kokoro_backend_are_all_synthesizable() {
    let _slot = SLOT_LOCK.lock().await;
    let voices_seen = Arc::new(std::sync::Mutex::new(Vec::<Option<String>>::new()));
    let app = test_app_with_tts(Arc::new(RecordingTts {
        voices: Arc::clone(&voices_seen),
    }));
    let (status, ct, parsed) = get_voices(app.clone()).await;
    assert_eq!(status, StatusCode::OK);
    assert!(ct.starts_with("application/json"), "{ct}");
    assert_eq!(parsed["object"], "list");
    let data = parsed["data"].as_array().expect("data array");
    let advertised: Vec<&str> = data
        .iter()
        .map(|v| v["id"].as_str().expect("voice id"))
        .collect();
    assert_eq!(advertised.len(), KOKORO_VOICES.len());
    assert!(KOKORO_VOICES.iter().all(|id| advertised.contains(id)));
    assert!(data.iter().all(|v| v["object"] == "voice"), "{parsed}");
    let heart = data
        .iter()
        .find(|v| v["id"] == "af_heart")
        .expect("af_heart in the supported set");
    assert_eq!(heart["language"], "en-US");
    assert_eq!(heart["gender"], "female");

    for id in &advertised {
        let (status, ct, bytes) = post_json(
            app.clone(),
            "/v1/audio/speech",
            json!({"input": "hi", "voice": id}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "voice {id}");
        assert!(ct.starts_with("audio/"), "{id}: {ct}");
        assert!(!bytes.is_empty(), "voice {id}: empty payload");
    }

    // The voices route and synthesis must agree id-for-id: each advertised
    // voice arrived at the worker unchanged, in advertisement order.
    let received = voices_seen.lock().expect("voice log poisoned");
    assert_eq!(received.len(), advertised.len());
    for (want, got) in advertised.iter().zip(received.iter()) {
        assert_eq!(
            got.as_deref(),
            Some(*want),
            "voice {want} not passed through"
        );
    }
}

/// TASK-audiocpp-diarization: a build without the Sortformer family answers
/// the named 501 on `/v1/audio/diarize` — never an empty turn list — and
/// the refusal precedes upload parsing (a request without `file` is
/// refused the same way).
#[cfg(not(feature = "audio-cpp-diarization"))]
#[tokio::test]
async fn diarize_without_the_family_is_a_named_501() {
    let _slot = SLOT_LOCK.lock().await;
    let upload = Part {
        name: "file",
        filename: Some("two-speakers.wav"),
        content_type: Some("audio/wav"),
        data: test_wav(),
    };
    for parts in [vec![upload], Vec::new()] {
        let (content_type, body) = multipart_body(&parts);
        let (status, _, bytes) = send(
            test_app(),
            Request::builder()
                .method("POST")
                .uri("/v1/audio/diarize")
                .header("content-type", content_type.as_str())
                .body(body),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        let text = String::from_utf8_lossy(&bytes);
        assert!(text.contains("diarization_not_compiled"), "{text}");
        assert!(text.contains("audio-cpp-diarization"), "{text}");
        assert!(!text.contains("\"turns\""), "{text}");
    }
}

/// Feature-on, model unset (run with `--features audio-cpp-diarization`):
/// the family is compiled but `HONKBOX_AUDIOCPP_DIAR_MODEL` names nothing,
/// so the route answers the named 503 instead of an empty turn list.
#[cfg(feature = "audio-cpp-diarization")]
#[tokio::test]
async fn diarize_without_a_model_path_is_a_named_503() {
    let _slot = SLOT_LOCK.lock().await;
    if std::env::var_os("HONKBOX_AUDIOCPP_DIAR_MODEL").is_some() {
        return;
    }
    let (content_type, body) = multipart_body(&[Part {
        name: "file",
        filename: Some("two-speakers.wav"),
        content_type: Some("audio/wav"),
        data: test_wav(),
    }]);
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/diarize")
            .header("content-type", content_type.as_str())
            .body(body),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("HONKBOX_AUDIOCPP_DIAR_MODEL"), "{text}");
}

/// Opt-in live check: `--features audio-cpp-diarization`,
/// `HONKBOX_AUDIOCPP_DIAR_MODEL=<sortformer_diar_v2 gguf>` and
/// `HONKBOX_AUDIOCPP_DIAR_WAV=<two-speaker wav>` return at least two
/// speakers whose spans never overlap per speaker.
#[cfg(feature = "audio-cpp-diarization")]
#[tokio::test]
#[ignore = "needs a local Sortformer GGUF and a two-speaker WAV"]
async fn live_diarize_returns_speaker_spans() {
    let _slot = SLOT_LOCK.lock().await;
    let wav = std::fs::read(
        std::env::var_os("HONKBOX_AUDIOCPP_DIAR_WAV").expect("HONKBOX_AUDIOCPP_DIAR_WAV"),
    )
    .expect("read wav");
    let (content_type, body) = multipart_body(&[Part {
        name: "file",
        filename: Some("two-speakers.wav"),
        content_type: Some("audio/wav"),
        data: wav,
    }]);
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/diarize")
            .header("content-type", content_type.as_str())
            .body(body),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let doc: Value = serde_json::from_slice(&bytes).expect("diarization json");
    let turns = doc["turns"].as_array().expect("turns");
    assert!(
        doc["speakers"]
            .as_array()
            .is_some_and(|speakers| speakers.len() >= 2),
        "{doc}"
    );
    let mut previous: Vec<(String, u64)> = Vec::new();
    for turn in turns {
        let speaker = turn["speaker"].as_str().expect("speaker").to_owned();
        let start = turn["start_ms"].as_u64().expect("start_ms");
        let end = turn["end_ms"].as_u64().expect("end_ms");
        assert!(end > start, "{turn}");
        if let Some((_, until)) = previous.iter_mut().find(|(who, _)| *who == speaker) {
            assert!(start >= *until, "overlapping spans for {speaker}");
            *until = end;
        } else {
            previous.push((speaker, end));
        }
    }
}

/// H3 (ReviewedAudio): the served `OpenAPI` document must carry the REQ-9
/// audio routes (translations included), the voices route, and the model
/// deletion route — clients codegen from this document, so unlisted
/// endpoints are undiscoverable.
#[tokio::test]
async fn openapi_documents_audio_and_delete_routes() {
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("GET")
            .uri("/v1/openapi.json")
            .body(Body::empty()),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let doc: Value = serde_json::from_slice(&bytes).expect("openapi json");
    let paths = doc["paths"].as_object().expect("paths");
    for path in [
        "/v1/audio/voices",
        "/v1/audio/speech",
        "/v1/audio/transcriptions",
        "/v1/audio/translations",
        "/v1/audio/diarize",
        "/v1/jobs",
        "/v1/jobs/{id}/cancel",
        "/v1/models/{slug}",
    ] {
        assert!(paths.contains_key(path), "missing {path} in {paths:?}");
    }
    assert!(
        paths["/v1/models/{slug}"]
            .as_object()
            .is_some_and(|ops| ops.contains_key("delete")),
        "DELETE /v1/models/{{slug}} not documented"
    );
}

/// SRT/VTT render deterministically from the same worker segments the
/// `verbose_json` path serves: `HH:MM:SS,mmm` (`SubRip`) vs `HH:MM:SS.mmm`
/// (`WebVTT`, with the `WEBVTT` header). The test wav is 100 ms of 16 kHz,
/// so the stub's single segment spans 0→100 ms.
#[tokio::test]
async fn transcriptions_srt_and_vtt_render_from_segments() {
    let _slot = SLOT_LOCK.lock().await;
    let app = test_app();
    let wav = test_wav();
    let cases = [
        (
            "srt",
            "application/x-subrip",
            "1\n00:00:00,000 --> 00:00:00,100\nstub transcription\n\n".as_bytes(),
        ),
        (
            "vtt",
            "text/vtt; charset=utf-8",
            "WEBVTT\n\n1\n00:00:00.000 --> 00:00:00.100\nstub transcription\n\n".as_bytes(),
        ),
    ];
    for (format, want_type, want_body) in cases {
        let (content_type, body) = multipart_body(&[
            part("model", "llm:stt-fake.gguf"),
            Part {
                name: "file",
                filename: Some("a.wav"),
                content_type: Some("audio/wav"),
                data: wav.clone(),
            },
            part("response_format", format),
        ]);
        let (status, got_type, bytes) = send(
            app.clone(),
            Request::builder()
                .method("POST")
                .uri("/v1/audio/transcriptions")
                .header("content-type", &content_type)
                .body(Body::from(body)),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "({format})");
        assert_eq!(got_type, want_type, "({format})");
        assert_eq!(bytes, want_body, "({format})");
    }

    // An unsupported format stays an explicit OpenAI 400 envelope.
    let (content_type, body) = multipart_body(&[
        part("model", "llm:stt-fake.gguf"),
        Part {
            name: "file",
            filename: Some("a.wav"),
            content_type: Some("audio/wav"),
            data: wav.clone(),
        },
        part("response_format", "html"),
    ]);
    let (status, _, bytes) = send(
        app,
        Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("srt")),
        "{parsed}"
    );
}

/// `POST /v1/audio/translations`: same decode + STT worker, `translate`
/// wired on; the plain shape mirrors `/v1/audio/transcriptions` and the
/// verbose shape carries the timestamped segments.
#[tokio::test]
async fn translations_return_english_json_and_verbose() {
    let _slot = SLOT_LOCK.lock().await;
    let app = test_app();
    let wav = test_wav();

    // Plain json (default format).
    let (content_type, body) = multipart_body(&[
        part("model", "llm:stt-fake.gguf"),
        Part {
            name: "file",
            filename: Some("a.wav"),
            content_type: Some("audio/wav"),
            data: wav.clone(),
        },
    ]);
    let (status, got_type, bytes) = send(
        app.clone(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/translations")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(got_type, "application/json");
    let parsed: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed["text"], "stub transcription");

    // verbose_json carries the segments (same shape as transcriptions).
    let (content_type, body) = multipart_body(&[
        part("model", "llm:stt-fake.gguf"),
        Part {
            name: "file",
            filename: Some("a.wav"),
            content_type: Some("audio/wav"),
            data: wav,
        },
        part("response_format", "verbose_json"),
    ]);
    let (status, _, bytes) = send(
        app,
        Request::builder()
            .method("POST")
            .uri("/v1/audio/translations")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let parsed: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed["text"], "stub transcription");
    let segments = parsed["segments"].as_array().expect("segments");
    assert_eq!(segments.len(), 1);
    assert_eq!(segments[0]["start_ms"], 0);
    assert_eq!(segments[0]["end_ms"], 100);
}

/// Translations rejections: missing file, the transcriptions-only
/// `language` field, and an unsupported `response_format` are explicit
/// `OpenAI` 400 envelopes.
#[tokio::test]
async fn translations_rejections_are_envelopes() {
    let _slot = SLOT_LOCK.lock().await;
    let app = test_app();

    // Missing file.
    let (content_type, body) = multipart_body(&[part("model", "llm:stt-fake.gguf")]);
    let (status, _, bytes) = send(
        app.clone(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/translations")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("file is required")),
        "{parsed}"
    );

    // `language` is not a translations field (output is always English).
    let (content_type, body) = multipart_body(&[
        part("model", "llm:stt-fake.gguf"),
        Part {
            name: "file",
            filename: Some("a.wav"),
            content_type: Some("audio/wav"),
            data: test_wav(),
        },
        part("language", "de"),
    ]);
    let (status, _, bytes) = send(
        app.clone(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/translations")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("always English")),
        "{parsed}"
    );

    // Unsupported response_format.
    let (content_type, body) = multipart_body(&[
        part("model", "llm:stt-fake.gguf"),
        Part {
            name: "file",
            filename: Some("a.wav"),
            content_type: Some("audio/wav"),
            data: test_wav(),
        },
        part("response_format", "tsv"),
    ]);
    let (status, _, bytes) = send(
        app,
        Request::builder()
            .method("POST")
            .uri("/v1/audio/translations")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let parsed: Value = serde_json::from_slice(&bytes).unwrap();
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("response_format")),
        "{parsed}"
    );
}

/// Numeric tail of the first exposition line with the given prefix (same
/// shape as `audio_contention.rs::series_value`; metric counters are
/// process-wide, so assertions compare `>=`).
#[allow(dead_code)] // only caller is the audio-cpp-diarization-gated test below
fn audio_wait_series_value(body: &str, prefix: &str) -> u64 {
    body.lines()
        .find(|line| line.starts_with(prefix))
        .unwrap_or_else(|| panic!("missing series line: {prefix}"))
        .rsplit(' ')
        .next()
        .expect("series line has a value")
        .parse()
        .expect("series value parses as u64")
}

/// TASK-audio-residency-contention-policy: the diarize route records its
/// admission wait on its own `/v1/audio/diarize` label (not the
/// transcriptions bucket). Feature-on stub run (no
/// `HONKBOX_AUDIOCPP_DIAR_MODEL`): admission precedes the engine call, so
/// even the named 503 proves the wait was observed.
#[cfg(feature = "audio-cpp-diarization")]
#[tokio::test]
async fn diarize_admission_wait_is_route_labeled() {
    let _slot = SLOT_LOCK.lock().await;
    if std::env::var_os("HONKBOX_AUDIOCPP_DIAR_MODEL").is_some() {
        return;
    }
    let (content_type, body) = multipart_body(&[Part {
        name: "file",
        filename: Some("two-speakers.wav"),
        content_type: Some("audio/wav"),
        data: test_wav(),
    }]);
    let (status, _, bytes) = send(
        test_app(),
        Request::builder()
            .method("POST")
            .uri("/v1/audio/diarize")
            .header("content-type", &content_type)
            .body(Body::from(body)),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let text = String::from_utf8_lossy(&bytes);
    assert!(text.contains("diarization_unavailable"), "{text}");

    let (_, _, metrics) = send(
        test_app(),
        Request::builder().uri("/metrics").body(Body::empty()),
    )
    .await;
    let metrics = String::from_utf8_lossy(&metrics);
    let count_line = "honkbox_audio_admission_wait_seconds_count{route=\"/v1/audio/diarize\"}";
    assert!(
        audio_wait_series_value(&metrics, count_line) >= 1,
        "{metrics}"
    );
    let sum_line = "honkbox_audio_admission_wait_seconds_sum{route=\"/v1/audio/diarize\"}";
    assert!(
        metrics.lines().any(|line| line.starts_with(sum_line)),
        "{metrics}"
    );
}
