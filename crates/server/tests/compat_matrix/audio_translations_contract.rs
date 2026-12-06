//! TASK-audio-translations-route-contract: the mounted multipart contract of
//! `POST /v1/audio/translations` — accepted fields, the closed
//! `response_format` set, the named `language` rejection, and the translate
//! task. Nothing in a transcript says "translation", so the task is pinned
//! through the worker request the route hands to the STT pipeline.

use std::sync::{Arc, Mutex};

use honkbox_audio_worker::{SttPipeline, StubStt, TranscribeRequest, Transcript};
use serde_json::json;

use super::{SLOT_LOCK, WireRequest, compat_app, listener::TestServer, run_cases, salvo_app, send};

/// One document: accepted fields, the four `response_format` values, the
/// named rejections, and the extras that are ignored.
const FIXTURE: &str = include_str!("../fixtures/compat/audio-translations.json");

/// Every fixture case answers as written against the native route.
#[tokio::test]
async fn translations_keep_their_multipart_contract() {
    let _slot = SLOT_LOCK.lock().await;
    let app = compat_app();
    let server = TestServer::start(salvo_app::router(&app)).await;
    let mut failures = Vec::new();
    run_cases(&server, FIXTURE, &mut failures).await;
    server.shutdown().await;
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// STT stub that records the task flags of every worker request and answers
/// exactly like the shipped stub.
#[derive(Default)]
struct RecordingStt {
    /// `(language, translate)` of each request, in arrival order.
    requests: Mutex<Vec<(Option<String>, bool)>>,
}

impl SttPipeline for RecordingStt {
    fn transcribe(
        &self,
        pcm16: &[i16],
        sample_rate: u32,
        req: &TranscribeRequest,
    ) -> Result<Transcript, honkbox_audio_worker::SttError> {
        self.requests
            .lock()
            .expect("recording lock")
            .push((req.language.clone(), req.translate));
        StubStt.transcribe(pcm16, sample_rate, req)
    }

    fn backend_id(&self) -> &'static str {
        "recording-stt"
    }
}

/// A multipart POST to `path` carrying the WAV fixture plus `fields`.
fn multipart(path: &str, fields: &serde_json::Value) -> WireRequest {
    serde_json::from_value(json!({
        "method": "POST",
        "path": path,
        "multipart": {
            "fields": fields,
            "file_field": "file",
            "file_name": "clip.wav",
            "file_content_type": "audio/wav"
        }
    }))
    .expect("wire request")
}

/// The translations route runs the translate task with no language hint —
/// the output language is fixed by the task, not by prose — while the
/// transcriptions route keeps `translate: false` and forwards its hint.
#[tokio::test]
async fn translations_run_the_translate_task_with_no_language() {
    let _slot = SLOT_LOCK.lock().await;
    let stt = Arc::new(RecordingStt::default());
    let mut config = (*compat_app()).clone();
    config.stt = stt.clone();
    let server = TestServer::start(salvo_app::router(&Arc::new(config))).await;

    let translated = send(&server, &multipart("/v1/audio/translations", &json!({}))).await;
    assert_eq!(translated.status, reqwest::StatusCode::OK);
    let body: serde_json::Value = serde_json::from_slice(&translated.body).expect("JSON body");
    assert_eq!(body["text"], "stub transcription");

    let transcribed = send(
        &server,
        &multipart("/v1/audio/transcriptions", &json!({ "language": "fr" })),
    )
    .await;
    assert_eq!(transcribed.status, reqwest::StatusCode::OK);

    let recorded = stt.requests.lock().expect("recording lock").clone();
    assert_eq!(recorded, vec![(None, true), (Some("fr".to_owned()), false)]);
    server.shutdown().await;
}
