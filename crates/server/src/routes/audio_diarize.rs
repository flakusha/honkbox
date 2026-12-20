//! `POST /v1/audio/diarize` (TASK-audiocpp-diarization): speakers x time
//! spans over one uploaded audio file.
//!
//! Same multipart conventions as `/v1/audio/transcriptions` (`file` is
//! required: `audio/wav`, RIFF-sniffed octet-stream, or `audio/pcm-s16le` +
//! `sample_rate`); `model`, `language` and `response_format` are not fields
//! of this contract and are refused. The router registration stays in
//! `salvo_routes`.

use super::audio_upload::{run_diarization, status_from};
use honkbox_api_types::{Diarization, OpenAiError, SpeakerTurn};
use salvo::http::StatusCode;
use salvo::prelude::{Request, Response};

use super::AppConfig;
use super::audio_multipart::{decode_upload_audio, json_response, openai_error, with_job_id};
use super::audio_transcriptions::{AudioSampleRateQuery, transcription_upload};
use super::chat_prep::admit_then_register;

/// `POST /v1/audio/diarize`: the audio.cpp Sortformer family labels who
/// speaks when. Builds without the family answer a named 501 — never an
/// empty span list; a build with the family but no model path answers a
/// named 503. One blocking engine call under the shared audio admission
/// bucket, recorded as a transcribe job.
#[utoipa::path(
    post,
    path = "/v1/audio/diarize",
    params(
        ("sample_rate" = Option<u32>, Query, description = "Input sample rate in Hz (audio/pcm-s16le uploads only)")
    ),
    request_body(content = String, description = "multipart/form-data: file, sample_rate?"),
    responses(
        (status = 200, description = "Speaker turns over the upload", body = Diarization),
        (status = 400, description = "Missing file, bad audio, a field this route does not take, or missing sample_rate", body = OpenAiError),
        (status = 415, description = "Unsupported audio content type", body = OpenAiError),
        (status = 429, description = "GPU slot busy", body = OpenAiError),
        (status = 501, description = "Diarization family not compiled into this build", body = OpenAiError),
        (status = 503, description = "Diarization model not configured or failed to load", body = OpenAiError)
    )
)]
pub(crate) async fn post_audio_diarize(
    _config: AppConfig,
    query: AudioSampleRateQuery,
    req: &mut Request,
) -> Response {
    if !honkbox_audio_worker::AUDIOCPP_DIAR_COMPILED {
        return openai_error(
            StatusCode::NOT_IMPLEMENTED,
            honkbox_audio_worker::audiocpp_diar_unavailable_message(),
            Some("diarization_not_compiled"),
        );
    }
    let upload = match transcription_upload(req, query.sample_rate).await {
        Ok(upload) => upload,
        Err(response) => return response,
    };
    let Some((content_type, bytes)) = upload.file else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "file is required: attach the audio payload as a `file` form field".to_owned(),
            None,
        );
    };
    if upload.model.is_some() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "model is not a /v1/audio/diarize field: the diarization family is fixed by the build"
                .to_owned(),
            None,
        );
    }
    if upload.response_format.is_some() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "response_format is not a /v1/audio/diarize field: the answer is always the speaker-turn JSON"
                .to_owned(),
            None,
        );
    }
    let (sample_rate, pcm) = match decode_upload_audio(&content_type, &bytes, upload.sample_rate) {
        Ok(pair) => pair,
        Err((code, message)) => return openai_error(code, message, None),
    };
    // Admission first, registration second: a 429/503 carries no job id and
    // never enters the registry (same order as the STT route).
    let admit_start = std::time::Instant::now();
    let admitted = crate::admission::acquire(honkbox_residency::ResourceKind::Llm).await;
    if admitted.is_ok() {
        crate::metrics::note_audio_admission_wait("/v1/audio/diarize", admit_start.elapsed());
    }
    let (lease, job) = match admit_then_register(
        crate::jobs_registry::global(),
        admitted,
        crate::jobs_registry::JobKind::Transcribe,
        None,
        false,
    ) {
        Ok(pair) => pair,
        Err((code, message)) => {
            let code = code.as_u16();
            return openai_error(
                status_from(code),
                message,
                (code == 429).then_some("gpu_slot_busy"),
            );
        }
    };
    let out = match run_diarization(pcm, sample_rate, lease).await {
        Ok(out) => out,
        Err((code, message, error_code)) => return openai_error(code, message, error_code),
    };
    let response = json_response(
        StatusCode::OK,
        &Diarization {
            backend_id: out.backend_id,
            duration_ms: out.duration_ms,
            millis: out.millis,
            speakers: out.speakers,
            turns: out
                .turns
                .into_iter()
                .map(|span| SpeakerTurn {
                    speaker: span.speaker,
                    start_ms: span.start_ms,
                    end_ms: span.end_ms,
                    confidence: span.confidence,
                })
                .collect(),
        },
    );
    with_job_id(response, job.id())
}
