//! Multipart audio-upload helpers and Salvo wire responses for this batch.
//!
//! The router registrations stay in `routes.rs`: the `OpenAPI` coverage gate
//! scans that file for `.route()` calls. Only the multipart parsing helpers
//! live here.

use honkbox_api_types::OpenAiError;
use honkbox_audio_worker::decode_wav;
use salvo::http::{HeaderName, HeaderValue, StatusCode, header};
use salvo::prelude::{Request, Response};
use serde::Serialize;

use super::AUDIO_BODY_LIMIT_BYTES;

/// Decode an uploaded audio payload for the REQ-9 transcriptions route:
/// the same formats the native `/v1/transcribe` accepts (`audio/wav`,
/// `audio/pcm-s16le` + `sample_rate`), plus a RIFF sniff for
/// `application/octet-stream` parts (the `openai` SDK's default file
/// content type).
pub(super) fn decode_upload_audio(
    content_type: &str,
    bytes: &[u8],
    sample_rate: Option<u32>,
) -> Result<(u32, Vec<i16>), (StatusCode, String)> {
    let mime = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    match mime.as_str() {
        "audio/wav" | "audio/wave" | "audio/x-wav" => decode_wav(bytes)
            .map_err(|err| (StatusCode::BAD_REQUEST, format!("invalid wav: {err}"))),
        "audio/pcm-s16le" => {
            let sample_rate = sample_rate.ok_or((
                StatusCode::BAD_REQUEST,
                "audio/pcm-s16le requires a `sample_rate` form field or `?sample_rate=` query"
                    .to_owned(),
            ))?;
            if !bytes.len().is_multiple_of(2) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "odd audio/pcm-s16le length".to_owned(),
                ));
            }
            let (pairs, _) = bytes.as_chunks::<2>();
            let pcm = pairs.iter().map(|pair| i16::from_le_bytes(*pair)).collect();
            Ok((sample_rate, pcm))
        }
        "" | "application/octet-stream" | "binary/octet-stream" => {
            if bytes.starts_with(b"RIFF") {
                decode_wav(bytes)
                    .map_err(|err| (StatusCode::BAD_REQUEST, format!("invalid wav: {err}")))
            } else {
                Err((
                    StatusCode::UNSUPPORTED_MEDIA_TYPE,
                    "unrecognized audio payload: send audio/wav (or a RIFF wav under application/octet-stream), or audio/pcm-s16le with a sample_rate".to_owned(),
                ))
            }
        }
        other => Err((
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            format!("unsupported file content-type {other:?}; use audio/wav or audio/pcm-s16le"),
        )),
    }
}

/// One parsed multipart part: wire name, part content type and raw bytes.
pub(super) struct MultipartField {
    pub(super) name: String,
    pub(super) content_type: String,
    pub(super) bytes: Vec<u8>,
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|part| part == needle)
}

/// Read a bounded multipart body and split it into parts. Unlike Salvo's
/// high-level `FormData`, this keeps parts without a `filename` and their
/// per-part `Content-Type` — the `OpenAI` audio wire shape uses both.
pub(super) async fn multipart_fields(req: &mut Request) -> Result<Vec<MultipartField>, String> {
    let raw = req
        .payload_with_max_size(AUDIO_BODY_LIMIT_BYTES)
        .await
        .map_err(|err| format!("invalid multipart body: {err}"))?
        .to_vec();
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("");
    if !content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        return Err("invalid multipart body: expected multipart/form-data".to_owned());
    }
    let boundary = content_type
        .split(';')
        .map(str::trim)
        .find_map(|part| part.strip_prefix("boundary="))
        .map(|value| value.trim_matches('\"'))
        .filter(|value| !value.is_empty())
        .ok_or_else(|| "invalid multipart body: missing boundary".to_owned())?;
    let marker = format!("--{boundary}").into_bytes();
    let mut fields = Vec::new();
    let mut cursor = 0;
    while let Some(found) = find_bytes(&raw[cursor..], &marker) {
        let start = cursor + found + marker.len();
        if raw.get(start..start.saturating_add(2)) == Some(b"--") {
            break; // closing delimiter
        }
        let Some(after) = raw.get(start..).and_then(|rest| {
            if rest.starts_with(b"\r\n") {
                Some(start + 2)
            } else if rest.starts_with(b"\n") {
                Some(start + 1)
            } else {
                None
            }
        }) else {
            break;
        };
        let Some(head_len) = find_bytes(&raw[after..], b"\r\n\r\n") else {
            break;
        };
        let heads = String::from_utf8_lossy(&raw[after..after + head_len]);
        let data_start = after + head_len + 4;
        let Some(next) = find_bytes(&raw[data_start..], &marker) else {
            break;
        };
        let mut data_end = data_start + next;
        if data_end >= 2 && &raw[data_end - 2..data_end] == b"\r\n" {
            data_end -= 2;
        }
        let mut name = None;
        let mut part_type = String::new();
        for line in heads.lines() {
            let (key, value) = line.split_once(':').unwrap_or((line, ""));
            let value = value.trim();
            if key.eq_ignore_ascii_case("content-disposition") {
                if let Some(rest) = value.split_once("name=\"").map(|pair| pair.1) {
                    name = rest.split('\"').next().map(str::to_owned);
                }
            } else if key.eq_ignore_ascii_case("content-type") {
                value.clone_into(&mut part_type);
            }
        }
        if let Some(name) = name {
            fields.push(MultipartField {
                name,
                content_type: part_type,
                bytes: raw[data_start..data_end].to_vec(),
            });
        }
        cursor = data_start + next;
    }
    Ok(fields)
}

/// Collected multipart fields for `/v1/audio/transcriptions`.
pub(super) struct TranscriptionUpload {
    /// `file` part: content type + bytes.
    pub(super) file: Option<(String, Vec<u8>)>,
    /// Optional server-default-overridable STT model.
    pub(super) model: Option<String>,
    /// Optional language hint.
    pub(super) language: Option<String>,
    /// `json` (default) | `verbose_json`.
    pub(super) response_format: Option<String>,
    /// pcm-s16le input rate (form field; query supplies the fallback).
    pub(super) sample_rate: Option<u32>,
}

/// Collect the multipart fields. Unknown fields are ignored (`OpenAI`
/// SDKs add `purpose` and friends). The boxed error is the ready-made
/// `OpenAI` envelope response.
#[allow(clippy::result_large_err)] // Salvo Response Err is the wire contract; boxing changes callers
pub(super) async fn parse_transcription_upload(
    fields: Vec<MultipartField>,
    sample_rate_query: Option<u32>,
) -> Result<TranscriptionUpload, Response> {
    let mut upload = TranscriptionUpload {
        file: None,
        model: None,
        language: None,
        response_format: None,
        sample_rate: sample_rate_query,
    };
    for field in fields {
        let name = field.name;
        match name.as_str() {
            "file" => upload.file = Some((field.content_type, field.bytes)),
            "model" | "language" | "response_format" | "sample_rate" => {
                let text = String::from_utf8_lossy(&field.bytes).into_owned();
                set_upload_field(&mut upload, name.as_str(), text)?;
            }
            _ => {}
        }
    }
    Ok(upload)
}

/// One non-file multipart field, with per-field validation.
#[allow(clippy::result_large_err)] // Salvo Response Err is the wire contract; boxing changes callers
pub(super) fn set_upload_field(
    upload: &mut TranscriptionUpload,
    name: &str,
    text: String,
) -> Result<(), Response> {
    let value = (!text.trim().is_empty()).then_some(text);
    match name {
        "model" => upload.model = value,
        "language" => upload.language = value,
        "response_format" => upload.response_format = value,
        "sample_rate" => {
            match value
                .as_deref()
                .map(str::trim)
                .filter(|text| !text.is_empty())
                .and_then(|text| text.parse::<u32>().ok())
            {
                Some(rate) => upload.sample_rate = Some(rate),
                None if value.is_some() => {
                    return Err(bad_multipart(
                        "sample_rate must be a positive integer (Hz)".to_owned(),
                    ));
                }
                None => {}
            }
        }
        _ => {}
    }
    Ok(())
}

/// Multipart parse failure → `OpenAI` 400 envelope.
pub(super) fn bad_multipart(message: String) -> Response {
    openai_error(StatusCode::BAD_REQUEST, message, None)
}

/// OpenAI-shaped error envelope: exact wire status, headers and body bytes.
pub(super) fn openai_error(status: StatusCode, message: String, code: Option<&str>) -> Response {
    let mut res = Response::new();
    res.status_code = Some(status);
    res.headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    res.body(
        serde_json::to_vec(&OpenAiError::new(
            status.as_u16(),
            message,
            code.map(str::to_owned),
        ))
        .expect("OpenAI error envelope is serializable"),
    );
    res
}

/// JSON body with the exact wire content type (no charset parameter).
pub(super) fn json_response<T: Serialize>(status: StatusCode, value: &T) -> Response {
    let mut res = Response::new();
    res.status_code = Some(status);
    res.headers.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    res.body(serde_json::to_vec(value).expect("response body is serializable"));
    res
}

/// Raw bytes with an explicit content type (WAV/PCM/subtitles/plain errors).
pub(super) fn bytes_response(
    status: StatusCode,
    content_type: &'static str,
    bytes: Vec<u8>,
) -> Response {
    let mut res = Response::new();
    res.status_code = Some(status);
    res.headers
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    res.body(bytes);
    res
}

/// `X-Job-Id` on a GPU-route response.
pub(super) fn with_job_id(mut response: Response, job_id: &str) -> Response {
    if let Ok(value) = HeaderValue::from_str(job_id) {
        response
            .headers
            .insert(HeaderName::from_static("x-job-id"), value);
    }
    response
}

/// Additive `X-Bundle-Id` on a speech/synthesis response when a durable bundle
/// was published under `<data_dir>/jobs/<id>/`.
pub(super) fn with_bundle_id(mut response: Response, bundle_id: &str) -> Response {
    if let Ok(value) = HeaderValue::from_str(bundle_id) {
        response
            .headers
            .insert(HeaderName::from_static("x-bundle-id"), value);
    }
    response
}

/// Bundle directory id for a registry job id: the bare ULID with no `job_`
/// prefix, matching every other bundle kind under `<data_dir>/jobs/<ulid>/`
/// (the commands route strips the same prefix). The registry id itself
/// (`job_<ulid>`) is unchanged and stays the `X-Job-Id`/cancel handle.
pub(super) fn bundle_id_for_job(job_id: &str) -> String {
    job_id.strip_prefix("job_").unwrap_or(job_id).to_owned()
}

#[cfg(test)]
mod tests {
    use super::bundle_id_for_job;

    #[test]
    fn bundle_id_strips_registry_prefix() {
        assert_eq!(
            bundle_id_for_job("job_01ARZ3NDEKTSV4RRFFQ69G5FAZ"),
            "01ARZ3NDEKTSV4RRFFQ69G5FAZ"
        );
        assert_eq!(
            bundle_id_for_job("01ARZ3NDEKTSV4RRFFQ69G5FAZ"),
            "01ARZ3NDEKTSV4RRFFQ69G5FAZ"
        );
    }
}
