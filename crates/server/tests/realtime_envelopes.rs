//! Realtime envelope contract (TASK-realtime-envelope-contract): the
//! DTOs in `honkbox_api_types` serialize byte-identical to the route
//! frames, `GET /v1/capabilities` advertises the carriers truthfully,
//! and the WS route emits the same payloads as the SSE route for one
//! stub run.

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
#[path = "../src/svg.rs"]
mod svg;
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
#[allow(dead_code)]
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

use honkbox_api_types::{
    ChatStreamError, ChatTokenDelta, DroppedFrameType, EventsDropped, ModelCatalog,
};
use honkbox_audio_worker::{StubStt, StubTts};
use honkbox_llm_worker::StubLlm;
use listener::TestServer;
use reqwest::StatusCode;
use routes::{AppConfig, AuthConfig};
use std::sync::{Arc, RwLock};
use std::time::Duration;

/// Serializes the GPU-slot tests in this binary (the chat stream holds the
/// process-global slot while generating).
static SLOT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Stub-backed app: no catalog entries, no swap manager, no models on
/// disk — the stub pipeline answers every chat request deterministically.
fn stub_app() -> Arc<AppConfig> {
    Arc::new(AppConfig {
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
        swap_max_ttl: Duration::from_secs(86_400),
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
    })
}

/// `data: ` payloads of one SSE body, in order (keep-alive comments and the
/// trailing empty segment excluded).
fn sse_payloads(body: &str) -> Vec<String> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|payload| !payload.is_empty())
        .map(str::to_owned)
        .collect()
}

fn chat_request() -> serde_json::Value {
    serde_json::json!({
        "model": "",
        "messages": [{"role": "user", "content": "hi"}]
    })
}

/// The DTOs render exactly like the route frames: the WS adapter forwards
/// these payloads byte-for-byte, so any drift here breaks parity.
#[test]
fn envelope_dtos_match_route_wire_shapes() {
    let delta = ChatTokenDelta {
        token: "stub ".to_owned(),
    };
    assert_eq!(
        serde_json::to_string(&delta).unwrap(),
        r#"{"token":"stub "}"#
    );
    let error = ChatStreamError {
        error: "chat failed: boom".to_owned(),
    };
    assert_eq!(
        serde_json::to_string(&error).unwrap(),
        r#"{"error":"chat failed: boom"}"#
    );
    // Field order is the wire order — the routes format
    // `{"event":"events_dropped","skipped":N}` by hand.
    let dropped = EventsDropped {
        event: DroppedFrameType::EventsDropped,
        skipped: 7,
    };
    assert_eq!(
        serde_json::to_string(&dropped).unwrap(),
        r#"{"event":"events_dropped","skipped":7}"#
    );
}

/// The SSE stream emits the documented envelopes: token deltas, then the
/// bare `[DONE]` sentinel — never an error frame alongside `[DONE]`.
#[tokio::test]
async fn sse_stream_emits_documented_envelopes() {
    let _slot_guard = SLOT_LOCK.lock().await;
    let server = TestServer::start(salvo_app::router(&stub_app())).await;
    let response = server.post_json("/v1/chat/stream", &chat_request()).await;
    assert_eq!(response.status, StatusCode::OK);
    let payloads = sse_payloads(&response.text());
    assert!(payloads.len() >= 2, "deltas plus terminator: {payloads:?}");
    assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"));
    for payload in &payloads[..payloads.len() - 1] {
        serde_json::from_str::<ChatTokenDelta>(payload)
            .expect("non-terminal payload is a token delta");
        assert!(
            !payload.contains("error"),
            "delta frame carries no error: {payload}"
        );
    }
    server.shutdown().await;
}

/// Same stub run over both carriers: the WS route emits the SSE payloads
/// verbatim (payload equality, not just shape equality).
#[tokio::test]
async fn ws_route_emits_identical_payloads_to_sse() {
    use futures_util::{SinkExt, StreamExt};

    let _slot_guard = SLOT_LOCK.lock().await;
    let server = TestServer::start(salvo_app::router(&stub_app())).await;

    let sse = server.post_json("/v1/chat/stream", &chat_request()).await;
    assert_eq!(sse.status, StatusCode::OK);
    let sse_payloads = sse_payloads(&sse.text());
    assert_eq!(sse_payloads.last().map(String::as_str), Some("[DONE]"));

    let url = format!("ws://{}/v1/chat/websocket", server.addr);
    let (mut ws, _) = tokio_tungstenite::connect_async(&url)
        .await
        .expect("ws connect");
    ws.send(tokio_tungstenite::tungstenite::Message::text(
        serde_json::to_string(&chat_request()).unwrap(),
    ))
    .await
    .expect("ws request frame");

    let mut ws_payloads = Vec::new();
    while let Some(message) = ws.next().await {
        let message = message.expect("ws message");
        if message.is_text() {
            let text = message.into_text().expect("utf8").to_string();
            let is_done = text == "[DONE]";
            ws_payloads.push(text);
            if is_done {
                break;
            }
        } else if message.is_close() {
            break;
        }
    }
    let _ = ws.close(None).await;

    assert_eq!(
        ws_payloads, sse_payloads,
        "WS must forward SSE payloads byte-for-byte"
    );
    server.shutdown().await;
}

/// `features.realtime` is backed by the mounted routes: SSE and WS `true`,
/// the v1 non-goals `false`.
#[tokio::test]
async fn capabilities_advertises_realtime_carriers() {
    let _slot_guard = SLOT_LOCK.lock().await;
    let server = TestServer::start(salvo_app::router(&stub_app())).await;
    let response = server.get("/v1/capabilities").await;
    assert_eq!(response.status, StatusCode::OK);
    let document: serde_json::Value = response.json().expect("capabilities JSON");
    let realtime = &document["features"]["realtime"];
    assert_eq!(realtime["sse"], true);
    assert_eq!(realtime["websocket"], true);
    assert_eq!(realtime["webtransport"], false);
    assert_eq!(realtime["binary_frames"], false);
    assert_eq!(realtime["datagrams"], false);
    server.shutdown().await;
}
