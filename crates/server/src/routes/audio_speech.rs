//! `POST /v1/audio/speech` — the `OpenAI`-shaped TTS route, extracted from
//! `routes.rs`.
//!
//! The router registrations stay in `routes.rs`: the `OpenAPI` coverage
//! gate scans that file for `.route()` calls. Only the handler lives here.

use honkbox_api_types::{OpenAiError, SpeechRequest};
use honkbox_audio_worker::{
    SynthesizeRequest as WorkerSynthRequest, encode_flac, encode_opus, encode_wav,
};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::audio_multipart::{
    bundle_id_for_job, bytes_response, openai_error, with_bundle_id, with_job_id,
};
use super::audio_upload::run_synthesis;
use super::chat_prep::admit_then_register;
use super::{AppConfig, SPEECH_INPUT_MAX_CHARS, validate_model};

/// Output container for `POST /v1/audio/speech`. Every variant encodes the
/// same worker PCM16 — the choice is container only, never a re-synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpeechFormat {
    /// RIFF/WAVE container (default).
    Wav,
    /// Raw little-endian s16 mono, no container (`OpenAI` pcm semantics).
    Pcm,
    /// Lossless FLAC (pure-Rust encoder, any worker rate passes through).
    Flac,
    /// Ogg-encapsulated Opus, RFC 7845 gapless (Opus-native worker rates).
    Opus,
}

/// Resolves `response_format` and validates `input` caps; `Err` is the
/// `(status, message, code)` triple for an OpenAI-style error response.
type SpeechRequestError = (StatusCode, String, Option<&'static str>);

fn parse_speech_request(req: &SpeechRequest) -> Result<SpeechFormat, SpeechRequestError> {
    let format = match req.response_format.as_deref() {
        None | Some("wav") => SpeechFormat::Wav,
        Some("pcm") => SpeechFormat::Pcm,
        Some("flac") => SpeechFormat::Flac,
        Some("opus") => SpeechFormat::Opus,
        Some(other) => {
            return Err((
                StatusCode::BAD_REQUEST,
                format!(
                    "unsupported response_format {other:?}: only \"wav\", \"pcm\", \"flac\" and \"opus\" are produced"
                ),
                None,
            ));
        }
    };
    if req.input.trim().is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "input is required: the text to synthesize".to_owned(),
            None,
        ));
    }
    // TASK-speech-input-cap: unbounded `input` means unbounded PCM growth;
    // reject-not-clamp (no silent truncation, no derived clamp).
    let input_chars = req.input.chars().count();
    if input_chars > SPEECH_INPUT_MAX_CHARS {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "input is {input_chars} characters; the cap is {SPEECH_INPUT_MAX_CHARS} — rejected, not truncated"
            ),
            Some("input_too_long"),
        ));
    }
    Ok(format)
}

/// `POST /v1/audio/speech` (REQ-9): `OpenAI`-shaped TTS. Same worker as
/// `/v1/synthesize`. `model` optional (server default TTS), `voice` passed
/// through; `response_format` is `"wav"` (default, RIFF/WAVE container),
/// `"pcm"` (raw s16le, no container), `"flac"` (lossless), or `"opus"`
/// (Ogg-encapsulated, gapless). Applies to every TTS backend (stub + Kokoro):
/// encoding runs on the worker's PCM16, never in the voice model.
#[utoipa::path(
    post,
    path = "/v1/audio/speech",
    request_body = SpeechRequest,
    responses(
        (status = 200, description = "WAV audio (RIFF container); includes optional additive X-Bundle-Id header when a durable bundle was written", content_type = "audio/wav"),
        (status = 200, description = "Raw s16le mono PCM (pcm response_format; no container); includes optional additive X-Bundle-Id header when a durable bundle was written", content_type = "audio/pcm-s16le"),
        (status = 200, description = "Lossless FLAC (flac response_format); includes optional additive X-Bundle-Id header when a durable bundle was written", content_type = "audio/flac"),
        (status = 200, description = "Ogg-encapsulated Opus, gapless (opus response_format); includes optional additive X-Bundle-Id header when a durable bundle was written", content_type = "audio/ogg"),
        (status = 400, description = "Empty input, oversized input (over 4096 characters), unknown model, or unsupported response_format", body = OpenAiError),
        (status = 429, description = "GPU slot busy", body = OpenAiError),
        (status = 500, description = "Synthesis or audio encoding failed", body = OpenAiError)
    )
)]
#[allow(clippy::too_many_lines)]
pub(crate) async fn post_audio_speech(config: AppConfig, req: SpeechRequest) -> Response {
    let format = match parse_speech_request(&req) {
        Ok(format) => format,
        Err((code, message, err_code)) => {
            return openai_error(code, message, err_code);
        }
    };
    let catalog = config.catalog_snapshot();
    if let Err(message) =
        validate_model(req.model.as_deref(), config.tts_model.as_deref(), &catalog)
    {
        return openai_error(StatusCode::BAD_REQUEST, message, None);
    }
    let input_text = req.input;
    let model_slug = req.model.unwrap_or_default();
    let voice = req.voice;
    let resolved_entry = (!model_slug.is_empty())
        .then(|| super::resolve_model_entry(&model_slug, &catalog))
        .flatten();
    if let Some(entry) = &resolved_entry
        && honkbox_registry::artifact_meta::checksum_state(std::path::Path::new(&entry.path))
            == honkbox_registry::artifact_meta::ChecksumState::Mismatch
    {
        return openai_error(
            StatusCode::CONFLICT,
            format!(
                "model checksum mismatch for {:?}: sha256 sidecar disagrees with bytes; inference refused, bytes kept",
                entry.slug
            ),
            Some(honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH),
        );
    }
    let model_sha256 = resolved_entry
        .as_ref()
        .and_then(|entry| crate::downloads::artifact_sha256(std::path::Path::new(&entry.path)));
    let backend_id = config.tts.backend_id();
    let worker_req = WorkerSynthRequest {
        model: model_slug.clone(),
        text: input_text.clone(),
        voice: voice.clone(),
        sample_rate: None,
    };
    // Admission first, registration second: a 429/503 carries no job id and
    // never enters the registry. Audio uses the `llm` bucket; one blocking
    // FFI call, never interruptible.
    let admit_start = std::time::Instant::now();
    let admitted = crate::admission::acquire(honkbox_residency::ResourceKind::Llm).await;
    if admitted.is_ok() {
        crate::metrics::note_audio_admission_wait("/v1/audio/speech", admit_start.elapsed());
    }
    let (lease, job) = match admit_then_register(
        crate::jobs_registry::global(),
        admitted,
        crate::jobs_registry::JobKind::Synthesize,
        (!worker_req.model.is_empty()).then_some(worker_req.model.clone()),
        false,
    ) {
        Ok(pair) => pair,
        Err((code, message)) => {
            let code = code.as_u16();
            return openai_error(
                StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
                message,
                (code == 429).then_some("gpu_slot_busy"),
            );
        }
    };
    let audio = match run_synthesis(config.tts.clone(), worker_req, lease).await {
        Ok(audio) => audio,
        Err((code, message)) => return openai_error(code, message, None),
    };
    let data_dir = config.data_dir.clone();
    let bundle_job_id = bundle_id_for_job(job.id());
    let bundle_for_header = bundle_job_id.clone();
    let (final_format, final_extension, final_lossless) = match format {
        SpeechFormat::Wav => ("wav", "wav", true),
        SpeechFormat::Pcm => ("pcm", "pcm", true),
        SpeechFormat::Flac => ("flac", "flac", true),
        SpeechFormat::Opus => ("opus", "ogg", false),
    };
    let spec = crate::jobs::media_manifest::SpeechBundleSpec {
        input_text,
        model: model_slug,
        model_sha256,
        voice,
        backend_id,
        requested_sample_rate: None,
        resampled_from_rate: None,
        actual_sample_rate: audio.sample_rate,
        final_format,
        final_extension,
        final_lossless,
    };
    // Encode and best-effort durable bundle write on the blocking pool with
    // zero extra PCM16 or WAV Vec clones.
    let outcome = tokio::task::spawn_blocking(move || {
        let (mime, bytes, derived) = match format {
            SpeechFormat::Pcm => {
                let mut raw = Vec::with_capacity(audio.pcm16.len() * 2);
                for sample in &audio.pcm16 {
                    raw.extend_from_slice(&sample.to_le_bytes());
                }
                ("audio/pcm-s16le", raw, true)
            }
            SpeechFormat::Wav => (
                "audio/wav",
                encode_wav(audio.sample_rate, &audio.pcm16)?,
                false,
            ),
            SpeechFormat::Flac => {
                let flac = encode_flac(audio.sample_rate, &audio.pcm16)?;
                ("audio/flac", flac, true)
            }
            SpeechFormat::Opus => {
                let opus = encode_opus(audio.sample_rate, &audio.pcm16)?;
                ("audio/ogg", opus, true)
            }
        };
        let bundle_written = if let Some(dir) = data_dir {
            let derived_slice = derived.then_some(bytes.as_slice());
            match crate::jobs::media_manifest::write_speech_bundle(
                &dir,
                &bundle_job_id,
                &spec,
                &audio.pcm16,
                derived_slice,
                super::job_content::MAX_CONTENT_BYTES,
            ) {
                Ok(_) => true,
                Err(err) => {
                    tracing::warn!(%err, job_id = %bundle_job_id, "speech bundle write failed; omitting X-Bundle-Id");
                    false
                }
            }
        } else {
            false
        };
        Ok::<_, honkbox_audio_worker::EncodeError>((mime, bytes, bundle_written))
    })
    .await;
    let (mime, bytes, bundle_written) = match outcome {
        Err(err) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("encode task failed: {err}"),
                None,
            );
        }
        Ok(Err(err)) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("encode failed: {err}"),
                None,
            );
        }
        Ok(Ok(triple)) => triple,
    };
    let response = with_job_id(bytes_response(StatusCode::OK, mime, bytes), job.id());
    if bundle_written {
        with_bundle_id(response, &bundle_for_header)
    } else {
        response
    }
}
