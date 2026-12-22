//! Audio upload routes, extracted from `routes.rs`.
//!
//! The router registrations stay in `routes.rs`: the `OpenAPI` coverage gate
//! scans that file for `.route()` calls. Only the handlers and their helpers
//! live here.

use std::sync::Arc;

use honkbox_api_types::{SynthesizeRequest, Transcript, TranscriptSegment};
use honkbox_audio_worker::{
    SttPipeline, SynthesizeRequest as WorkerSynthRequest, SynthesizedAudio,
    TranscribeRequest as WorkerTranscribeRequest, Transcript as WorkerTranscript, TtsPipeline,
    decode_wav, encode_wav,
};
use salvo::http::{HeaderMap, StatusCode, header};
use salvo::prelude::Response;
use serde::Deserialize;

use super::audio_multipart::{
    bundle_id_for_job, bytes_response, json_response, openai_error, with_bundle_id, with_job_id,
};
use super::chat_prep::{admit_then_register, clamp_ttl_seconds};
// The multipart helpers now live in `audio_multipart`; re-exported so the
// sibling `audio_transcriptions` routes keep a single import path.

use super::{AppConfig, SPEECH_INPUT_MAX_CHARS, validate_model};

/// Native `/v1/transcribe` query, mirrored here so the Salvo adapter owns
/// its own wire type instead of borrowing a framework-shaped helper module.
#[derive(Debug, Deserialize)]
pub(crate) struct AudioTranscribeQuery {
    pub(crate) model: Option<String>,
    pub(crate) language: Option<String>,
    pub(crate) sample_rate: Option<u32>,
    pub(crate) ttl_seconds: Option<u64>,
}

/// `POST /v1/transcribe`: content-type dispatch (`audio/wav` → `decode_wav`,
/// `audio/pcm-s16le` → raw LE bytes + required `?sample_rate=`), then the
/// sync worker call inside `spawn_blocking`.
#[utoipa::path(
    post,
    path = "/v1/transcribe",
    responses(
        (status = 200, description = "Transcription", body = Transcript),
        (status = 400, description = "Unknown model, bad audio, or missing sample_rate"),
        (status = 415, description = "Use audio/wav or audio/pcm-s16le"),
        (status = 429, description = "GPU slot busy"),
        (status = 500, description = "Transcription failed")
    )
)]
pub(crate) async fn post_transcribe(
    config: AppConfig,
    query: AudioTranscribeQuery,
    headers: HeaderMap,
    body: Vec<u8>,
) -> Response {
    match transcribe(config, query, headers, body).await {
        Ok(response) => response,
        Err(err) => error_response(err),
    }
}

/// Render a handler error tuple as the `OpenAI` error envelope
/// (`application/json`; the wire status code and message are unchanged from
/// the previous `text/plain` rendering).
fn error_response((status, message): (StatusCode, String)) -> Response {
    openai_error(status, message, None)
}
/// Content-type dispatch for `/v1/transcribe` (`audio/wav` -> `decode_wav`,
/// `audio/pcm-s16le` -> raw LE bytes + required `?sample_rate=`). Sync so it
/// can run on the blocking pool.
fn decode_transcribe_audio(
    content_type: &str,
    body: &[u8],
    sample_rate_hint: Option<u32>,
) -> Result<(u32, Vec<i16>), (StatusCode, String)> {
    match content_type {
        "audio/wav" | "audio/wave" | "audio/x-wav" => {
            decode_wav(body).map_err(|err| (StatusCode::BAD_REQUEST, format!("invalid wav: {err}")))
        }
        "audio/pcm-s16le" => {
            let sample_rate = sample_rate_hint.ok_or((
                StatusCode::BAD_REQUEST,
                "audio/pcm-s16le requires ?sample_rate=".to_owned(),
            ))?;
            if !body.len().is_multiple_of(2) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "odd audio/pcm-s16le length".to_owned(),
                ));
            }
            let (pairs, _) = body.as_chunks::<2>();
            let pcm = pairs.iter().map(|pair| i16::from_le_bytes(*pair)).collect();
            Ok((sample_rate, pcm))
        }
        other => Err((
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            format!("unsupported content-type {other:?}; use audio/wav or audio/pcm-s16le"),
        )),
    }
}

/// Acquire the shared `llm` residency slot for one of this file's native
/// audio routes, recording the admission wait on that route's label in
/// `honkbox_audio_admission_wait_seconds` when the lease is granted (the
/// same timed-acquire shape as `audio_transcriptions`; unknown labels are
/// ignored by the metric, keeping the series set bounded).
async fn acquire_llm_admission(
    route: &str,
) -> Result<crate::admission::GpuLease, (StatusCode, String)> {
    let admit_start = std::time::Instant::now();
    let admitted = crate::admission::acquire(honkbox_residency::ResourceKind::Llm).await;
    if admitted.is_ok() {
        crate::metrics::note_audio_admission_wait(route, admit_start.elapsed());
    }
    admitted
}

async fn transcribe(
    config: AppConfig,
    query: AudioTranscribeQuery,
    headers: HeaderMap,
    body: Vec<u8>,
) -> Result<Response, (StatusCode, String)> {
    let catalog = config.catalog_snapshot();
    validate_model(
        query.model.as_deref(),
        config.stt_model.as_deref(),
        &catalog,
    )
    .map_err(|msg| (StatusCode::BAD_REQUEST, msg))?;
    let _ttl = clamp_ttl_seconds(config.swap_max_ttl, query.ttl_seconds);
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    // The whole body becomes a PCM buffer: decode off the async runtime.
    let (sample_rate, pcm): (u32, Vec<i16>) = {
        tokio::task::spawn_blocking(move || {
            decode_transcribe_audio(&content_type, &body, query.sample_rate)
        })
        .await
        .map_err(|err| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("audio decode task failed: {err}"),
            )
        })??
    };
    let worker_req = WorkerTranscribeRequest {
        model: query.model.unwrap_or_default(),
        language: query.language,
        translate: false,
    };
    // Admission first, registration second: a rejected request never enters
    // the registry and carries no job id. Audio uses the `llm` bucket (see
    // `run_transcription`); one blocking FFI call, never interruptible.
    let admitted = acquire_llm_admission("/v1/transcribe").await;
    let (lease, job) = admit_then_register(
        crate::jobs_registry::global(),
        admitted,
        crate::jobs_registry::JobKind::Transcribe,
        (!worker_req.model.is_empty()).then_some(worker_req.model.clone()),
        false,
    )
    .map_err(|(code, message)| (status_from(code.as_u16()), message))?;
    let out = run_transcription(config.stt.clone(), worker_req, sample_rate, pcm, lease).await?;
    Ok(with_job_id(
        json_response(
            StatusCode::OK,
            &Transcript {
                backend_id: out.backend_id,
                text: out.text,
                segments: out
                    .segments
                    .into_iter()
                    .map(|segment| TranscriptSegment {
                        start_ms: segment.start_ms,
                        end_ms: segment.end_ms,
                        text: segment.text,
                    })
                    .collect(),
                millis: out.millis,
            },
        ),
        job.id(),
    ))
}

/// Convert a wire status code from a shared helper into Salvo's type.
pub(super) fn status_from(code: u16) -> StatusCode {
    StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR)
}

/// `POST /v1/synthesize`: JSON in, WAV bytes out (`audio/wav`).
#[utoipa::path(
    post,
    path = "/v1/synthesize",
    request_body = SynthesizeRequest,
    responses(
        (status = 200, description = "WAV audio; includes optional additive X-Bundle-Id header when a durable bundle was written"),
        (status = 400, description = "Unknown model slug; blank `text`; `text` over the 4096-character cap (`text_too_long`)"),
        (status = 429, description = "GPU slot busy"),
        (status = 500, description = "Synthesis failed")
    )
)]
pub(crate) async fn post_synthesize(config: AppConfig, req: SynthesizeRequest) -> Response {
    match synthesize(config, req).await {
        Ok(response) => response,
        Err(err) => error_response(err),
    }
}

#[allow(clippy::too_many_lines)]
async fn synthesize(
    config: AppConfig,
    req: SynthesizeRequest,
) -> Result<Response, (StatusCode, String)> {
    // Same boundary as `/v1/audio/speech` (TASK-speech-input-cap): this is
    // the native twin of the OpenAI-shaped route — same worker, same
    // unbounded-PCM risk; reject-not-clamp (no silent truncation).
    if req.text.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "text is required: the text to synthesize".to_owned(),
        ));
    }
    let text_chars = req.text.chars().count();
    if text_chars > SPEECH_INPUT_MAX_CHARS {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "text is {text_chars} characters; the cap is {SPEECH_INPUT_MAX_CHARS} — rejected, not truncated"
            ),
        ));
    }
    let catalog = config.catalog_snapshot();
    validate_model(Some(&req.model), config.tts_model.as_deref(), &catalog)
        .map_err(|msg| (StatusCode::BAD_REQUEST, msg))?;
    let _ttl = clamp_ttl_seconds(config.swap_max_ttl, req.ttl_seconds);
    let input_text = req.text;
    let model_slug = req.model;
    let voice = req.voice;
    let requested_sample_rate = req.sample_rate;
    let resolved_entry = (!model_slug.is_empty())
        .then(|| super::resolve_model_entry(&model_slug, &catalog))
        .flatten();
    if let Some(entry) = &resolved_entry
        && honkbox_registry::artifact_meta::checksum_state(std::path::Path::new(&entry.path))
            == honkbox_registry::artifact_meta::ChecksumState::Mismatch
    {
        return Err((
            StatusCode::CONFLICT,
            format!(
                "model checksum mismatch for {:?}: sha256 sidecar disagrees with bytes; inference refused, bytes kept (code: {})",
                entry.slug,
                honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH,
            ),
        ));
    }
    let model_sha256 = resolved_entry
        .as_ref()
        .and_then(|entry| crate::downloads::artifact_sha256(std::path::Path::new(&entry.path)));
    let backend_id = config.tts.backend_id();
    let worker_req = WorkerSynthRequest {
        model: model_slug.clone(),
        text: input_text.clone(),
        voice: voice.clone(),
        sample_rate: requested_sample_rate,
    };
    // Admission first, registration second: a rejected request never enters
    // the registry and carries no job id. Audio uses the `llm` bucket; one
    // blocking FFI call, never interruptible.
    let admitted = acquire_llm_admission("/v1/synthesize").await;
    let (lease, job) = admit_then_register(
        crate::jobs_registry::global(),
        admitted,
        crate::jobs_registry::JobKind::Synthesize,
        (!worker_req.model.is_empty()).then_some(worker_req.model.clone()),
        false,
    )
    .map_err(|(code, message)| (status_from(code.as_u16()), message))?;
    let audio = run_synthesis(config.tts.clone(), worker_req, lease).await?;
    let wav = encode_wav(audio.sample_rate, &audio.pcm16).map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("wav encode failed: {err}"),
        )
    })?;
    let bundle_id = bundle_id_for_job(job.id());
    let bundle_written = if let Some(data_dir) = config.data_dir.clone() {
        let bundle_job_id = bundle_id.clone();
        let spec = crate::jobs::media_manifest::SpeechBundleSpec {
            input_text,
            model: model_slug,
            model_sha256,
            voice,
            backend_id,
            requested_sample_rate,
            resampled_from_rate: None,
            actual_sample_rate: audio.sample_rate,
            final_format: "wav",
            final_extension: "wav",
            final_lossless: true,
        };
        match tokio::task::spawn_blocking(move || {
            crate::jobs::media_manifest::write_speech_bundle(
                &data_dir,
                &bundle_job_id,
                &spec,
                &audio.pcm16,
                None,
                super::job_content::MAX_CONTENT_BYTES,
            )
        })
        .await
        {
            Ok(Ok(_)) => true,
            Ok(Err(err)) => {
                tracing::warn!(%err, job_id = %job.id(), "synthesize bundle write failed; omitting X-Bundle-Id");
                false
            }
            Err(err) => {
                tracing::warn!(%err, job_id = %job.id(), "synthesize bundle task failed; omitting X-Bundle-Id");
                false
            }
        }
    } else {
        false
    };
    let response = with_job_id(bytes_response(StatusCode::OK, "audio/wav", wav), job.id());
    Ok(if bundle_written {
        with_bundle_id(response, &bundle_id)
    } else {
        response
    })
}

/// Shared STT execution (native `/v1/transcribe` and REQ-9
/// `/v1/audio/transcriptions` are the same worker call under two wire
/// shapes): run the pipeline inside the GPU slot on the blocking pool. The
/// caller acquires the slot and registers the job (admission first, then
/// registration) — one blocking FFI call, never interruptible.
/// Audio pipelines share the `llm` admission bucket: the fixed ledger kind
/// vocabulary has no audio kind, and `llm` is the warm-model-pipeline
/// bucket the audio workers already load alongside (the label is admission
/// topology, not model taxonomy).
pub(super) async fn run_transcription(
    pipe: Arc<dyn SttPipeline>,
    worker_req: WorkerTranscribeRequest,
    sample_rate: u32,
    pcm: Vec<i16>,
    lease: crate::admission::GpuLease,
) -> Result<WorkerTranscript, (StatusCode, String)> {
    tokio::task::spawn_blocking(move || {
        let _lease = lease;
        pipe.transcribe(&pcm, sample_rate, &worker_req)
            .map_err(|err| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("transcribe failed: {err}"),
                )
            })
    })
    .await
    .map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("transcribe task failed: {err}"),
        )
    })?
}

/// Shared diarization execution for `POST /v1/audio/diarize`
/// (TASK-audiocpp-diarization): one blocking engine call under the same
/// `llm` admission bucket as transcription. The third tuple member is the
/// error envelope's `code` (absent where the wire contract has none).
pub(super) async fn run_diarization(
    pcm: Vec<i16>,
    sample_rate: u32,
    lease: crate::admission::GpuLease,
) -> Result<honkbox_audio_worker::Diarization, (StatusCode, String, Option<&'static str>)> {
    use honkbox_audio_worker::DiarizationError;
    tokio::task::spawn_blocking(move || {
        let _lease = lease;
        honkbox_audio_worker::diarize(&pcm, sample_rate).map_err(|err| match &err {
            DiarizationError::Unsupported(_) => (
                StatusCode::SERVICE_UNAVAILABLE,
                format!("{err}"),
                Some("diarization_unavailable"),
            ),
            DiarizationError::Model(_) => (
                StatusCode::SERVICE_UNAVAILABLE,
                format!("{err}"),
                Some("diarization_model_failed"),
            ),
            DiarizationError::Inference(_) => {
                (StatusCode::INTERNAL_SERVER_ERROR, format!("{err}"), None)
            }
            DiarizationError::Empty => (StatusCode::BAD_REQUEST, format!("{err}"), None),
        })
    })
    .await
    .map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("diarize task failed: {err}"),
            None,
        )
    })?
}

/// Shared TTS execution (native `/v1/synthesize` and REQ-9
/// `/v1/audio/speech` are the same worker call under two wire shapes).
/// Audio pipelines share the `llm` admission bucket (see
/// [`run_transcription`] for why).
pub(super) async fn run_synthesis(
    pipe: Arc<dyn TtsPipeline>,
    worker_req: WorkerSynthRequest,
    lease: crate::admission::GpuLease,
) -> Result<SynthesizedAudio, (StatusCode, String)> {
    tokio::task::spawn_blocking(move || {
        let _lease = lease;
        pipe.synthesize(&worker_req).map_err(|err| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("synthesize failed: {err}"),
            )
        })
    })
    .await
    .map_err(|err| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("synthesize task failed: {err}"),
        )
    })?
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn envelope_bytes(response: Response) -> Value {
        assert_eq!(
            response
                .headers
                .get(header::CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some("application/json"),
            "error envelope must be JSON"
        );
        let bytes = match response.body {
            salvo::http::ResBody::Once(bytes) => bytes,
            body => panic!("unexpected error body {body:?}"),
        };
        serde_json::from_slice(&bytes).expect("error envelope parses")
    }

    /// The handler error render path emits the `OpenAI` envelope: JSON
    /// content type, message preserved, `error.type` per status class, and
    /// `param`/`code` unset (wave34 M1).
    #[test]
    fn handler_errors_render_the_openai_envelope() {
        for (status, expected_type) in [
            (StatusCode::BAD_REQUEST, "invalid_request_error"),
            (StatusCode::UNSUPPORTED_MEDIA_TYPE, "server_error"),
        ] {
            let body = envelope_bytes(error_response((status, "audio decode failed".to_owned())));
            assert_eq!(body["error"]["message"], "audio decode failed");
            assert_eq!(body["error"]["type"], expected_type);
            assert_eq!(body["error"]["param"], serde_json::Value::Null);
            assert_eq!(body["error"]["code"], serde_json::Value::Null);
        }
    }
}
