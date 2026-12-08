//! TASK-openai-compat-quirk-contracts: the OpenAI-compat request-shape
//! quirks that are intentional today, pinned so they cannot drift silently.
//! Case names say whether a row is compat leniency (accept or clamp) or a
//! deliberate named reject; the `n`-clamp versus `batch`-reject split is
//! recorded in the ticket and in `docs/guide/openai-compat.md`.

use honkbox_audio_worker::{StubTts, SynthesizeRequest, TtsPipeline};
use serde_json::json;

use super::{SLOT_LOCK, WireRequest, compat_app, listener::TestServer, run_cases, salvo_app, send};

/// One document: the model rule, unknown keys, the image count split and the
/// speech format set.
const FIXTURE: &str = include_str!("../fixtures/compat/openai-quirks.json");

/// Every quirk answers as pinned against the native route.
#[tokio::test]
async fn quirks_answer_as_pinned() {
    let _slot = SLOT_LOCK.lock().await;
    let app = compat_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let mut failures = Vec::new();
    run_cases(&server, FIXTURE, &mut failures).await;
    server.shutdown().await;
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A `POST /v1/audio/speech` request for the stub TTS model.
fn speech(response_format: &str) -> WireRequest {
    serde_json::from_value(json!({
        "method": "POST",
        "path": "/v1/audio/speech",
        "json": {
            "model": "llm:tts-fake.gguf",
            "input": "hello quirks",
            "response_format": response_format
        }
    }))
    .expect("wire request")
}

/// `response_format: "pcm"` is the worker's mono PCM16 as raw little-endian
/// signed 16-bit samples: byte order, width, one channel and no container
/// are all pinned, because "PCM" means something else to some clients. The
/// `wav` container is the 44-byte RIFF header on the same payload.
#[tokio::test]
async fn pcm_is_the_raw_little_endian_s16_mono_master() {
    let _slot = SLOT_LOCK.lock().await;
    let app = compat_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let pcm = send(&server, &speech("pcm")).await;
    let wav = send(&server, &speech("wav")).await;
    assert_eq!(pcm.status, reqwest::StatusCode::OK);
    assert_eq!(wav.status, reqwest::StatusCode::OK);
    assert_eq!(
        pcm.headers
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("audio/pcm-s16le")
    );

    // The route synthesizes exactly this worker request, and the stub is
    // deterministic: the expected bytes are the worker's own PCM16.
    let audio = StubTts
        .synthesize(&SynthesizeRequest {
            model: "llm:tts-fake.gguf".to_owned(),
            text: "hello quirks".to_owned(),
            voice: None,
            sample_rate: None,
        })
        .expect("stub synthesis");
    let raw: Vec<u8> = audio
        .pcm16
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .collect();

    assert_ne!(raw.len(), 0);
    assert!(pcm.body.len().is_multiple_of(2), "two bytes per sample");
    assert!(!pcm.body.starts_with(b"RIFF"), "pcm carries no container");
    assert_eq!(pcm.body, raw, "little-endian s16 mono samples");
    assert!(wav.body.starts_with(b"RIFF"), "wav is the container");
    assert_eq!(wav.body.get(44..), Some(pcm.body.as_slice()));
    server.shutdown().await;
}
