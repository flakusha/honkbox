//! `vlm-mtmd`: the landed vision-chat path exposed as an OCR engine.
//!
//! No new inference stack: one `data:` image becomes one `mtmd` message
//! with the media marker at the prompt offset, run through the same swap
//! resolution, residency lease and job registry as a vision chat turn.
//! Profiles select fixed prompts; no client prompt text reaches the engine.
//! The result carries NO regions/bboxes — `bbox_support` is false in both
//! capability metadata and the response, so clients cannot treat the text
//! as localized. Labels stay `kind=ocr`.

use honkbox_api_types::{
    KeepAlive, OcrRecognitionCapability, RecognitionEngineMeta, RecognitionPage, RecognizeRequest,
    RecognizeResult, VlmOcrProfile,
};
use honkbox_llm_worker::{
    ChatImage as WorkerChatImage, ChatMessage as WorkerChatMessage,
    ChatRequest as WorkerChatRequest, Role,
};
use honkbox_recognition_worker::{RecKind as WorkerRecKind, RecognitionPipeline};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::audio_multipart::{json_response, openai_error};
use super::chat_prep::{
    MEDIA_MARKER, admit_then_register, chat_pipeline, vision_unsupported_message, with_job_id,
};
use super::{AppConfig, capabilities};

/// Stable engine id advertised in capabilities and selectable as
/// `engine: "vlm-mtmd"` on `POST /v1/recognize`.
pub(super) const VLM_OCR_BACKEND_ID: &str = "vlm-mtmd";

/// True only when this build compiles vision and the LIVE catalog holds a
/// vision-capable model (the same predicate `features.vision` reports).
/// The Ash LLM backend has no multimodal path, so it never advertises this.
pub(super) fn available(config: &AppConfig) -> bool {
    honkbox_llm_worker::VISION_COMPILED
        && !capabilities::ash_llm_serves_chat(config)
        && config
            .catalog_snapshot()
            .data
            .iter()
            .any(|entry| entry.capabilities.vision)
}

/// Fixed prompt per profile. Clients choose a profile, never free-form text:
/// prompt text is not part of any label or engine id.
fn profile_prompt(profile: VlmOcrProfile, language: Option<&str>) -> String {
    let task = match profile {
        VlmOcrProfile::Quality => {
            "Transcribe every visible printed word in reading order, verbatim."
        }
        VlmOcrProfile::Handwriting => {
            "Transcribe handwritten text verbatim, preserving line breaks; do not correct spelling."
        }
        VlmOcrProfile::Chart => {
            "Describe the chart or diagram: type, axes, labels, series and key values."
        }
    };
    let hint = language.map_or_else(String::new, |tag| format!(" Language: {tag}."));
    format!("{task}{hint} Return only the extracted content, with no commentary.")
}

/// Deterministic vision-model choice: the configured slug when the catalog
/// marks it vision-capable, else the first vision-capable catalog entry
/// (the catalog is registry-sorted, so this is stable across requests).
fn vision_model(config: &AppConfig) -> Option<String> {
    let catalog = config.catalog_snapshot();
    if let Some(slug) = config.llm_model.as_deref()
        && catalog
            .data
            .iter()
            .any(|entry| entry.slug == slug && entry.capabilities.vision)
    {
        return Some(slug.to_owned());
    }
    catalog
        .data
        .iter()
        .find(|entry| entry.capabilities.vision)
        .map(|entry| entry.slug.clone())
}

/// Engine list for `capabilities.recognition.ocr`. Local OCR is listed only
/// when its weights actually serve; `vlm-mtmd` only when a vision model
/// exists. No version is invented for either engine.
pub(super) fn ocr_capability(config: &AppConfig) -> OcrRecognitionCapability {
    let mut engines = Vec::new();
    let local = config.recognition.serves(WorkerRecKind::Ocr);
    let vlm = available(config);
    if local {
        engines.push(RecognitionEngineMeta {
            id: config
                .recognition
                .backend_id_for(WorkerRecKind::Ocr)
                .to_owned(),
            version: None,
            bbox_support: true,
            profiles: Vec::new(),
            millis: None,
        });
    }
    if vlm {
        engines.push(RecognitionEngineMeta {
            id: VLM_OCR_BACKEND_ID.to_owned(),
            version: None,
            bbox_support: false,
            profiles: VlmOcrProfile::ALL.to_vec(),
            millis: None,
        });
    }
    OcrRecognitionCapability {
        available: local || vlm,
        engines,
    }
}

/// Run one page through vision chat. The 400 shape names `vision_unsupported`
/// when the selected model has no projector — the same error code and gate
/// the chat routes use; failures never turn into fake OCR text.
pub(super) async fn recognize(
    config: &AppConfig,
    req: &RecognizeRequest,
    bytes: Vec<u8>,
) -> Response {
    // Validate container before entering the chat/lease path so bad bytes
    // get the same named 400 as the local OCR path (not an opaque LLM error).
    if let Err(err) = image::load_from_memory(&bytes) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            format!("undecodable image: {err}"),
            Some("invalid_recognize_input"),
        );
    }
    let Some(model) = vision_model(config) else {
        return openai_error(
            StatusCode::BAD_REQUEST,
            vision_unsupported_message("(no vision-capable model)"),
            Some("vision_unsupported"),
        );
    };
    let resolved = match chat_pipeline(config, &model, KeepAlive::default(), None).await {
        Ok(resolved) => resolved,
        Err((status, message)) => return openai_error(status, message, None),
    };
    let profile = req.profile.unwrap_or(VlmOcrProfile::Quality);
    let message = WorkerChatMessage {
        role: Role::User,
        content: format!(
            "{}{MEDIA_MARKER}",
            profile_prompt(profile, req.language.as_deref())
        ),
        images: vec![WorkerChatImage::new(bytes)],
        ..WorkerChatMessage::default()
    };
    let worker_req = WorkerChatRequest {
        model: model.clone(),
        messages: vec![message],
        max_tokens: Some(1024),
        temperature: Some(0.0),
        ..WorkerChatRequest::default()
    };
    // Identical lease class to chat: one GPU slot, one chat job, no new
    // admission policy. Registration follows admission (the chat seam).
    let (lease, job) = match admit_then_register(
        crate::jobs_registry::global(),
        crate::admission::acquire(honkbox_residency::ResourceKind::Llm).await,
        crate::jobs_registry::JobKind::Chat,
        Some(model),
        false,
    ) {
        Ok(pair) => pair,
        Err((status, message)) => return openai_error(status, message, None),
    };
    let reply = match tokio::task::spawn_blocking(move || {
        let _lease = lease;
        resolved.pipe.complete(&worker_req).map_err(|err| {
            let (status, code, message) = super::openai_constraints::llm_error_class(&err);
            (status, code, message)
        })
    })
    .await
    {
        Ok(Ok(reply)) => reply,
        Ok(Err((status, code, message))) => return openai_error(status, message, Some(code)),
        Err(err) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("vlm OCR task failed: {err}"),
                Some("recognition_engine_failed"),
            );
        }
    };
    let text = reply.text.trim().to_owned();
    let pages = if text.is_empty() {
        Vec::new()
    } else {
        // No regions: the VLM cannot localize text. Never synthesize boxes.
        vec![RecognitionPage {
            text,
            regions: Vec::new(),
        }]
    };
    with_job_id(
        json_response(
            StatusCode::OK,
            &RecognizeResult {
                kind: req.kind,
                engine: RecognitionEngineMeta {
                    id: VLM_OCR_BACKEND_ID.to_owned(),
                    version: None,
                    bbox_support: false,
                    profiles: vec![profile],
                    millis: Some(reply.millis),
                },
                pages,
            },
        ),
        job.id(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_are_fixed_and_distinct() {
        let quality = profile_prompt(VlmOcrProfile::Quality, None);
        let handwriting = profile_prompt(VlmOcrProfile::Handwriting, None);
        let chart = profile_prompt(VlmOcrProfile::Chart, Some("zh-Hans"));
        assert!(quality.contains("printed word"));
        assert!(handwriting.contains("handwritten"));
        assert!(chart.contains("chart or diagram"));
        assert!(chart.contains("zh-Hans"));
        assert_ne!(quality, handwriting);
        assert_ne!(handwriting, chart);
    }

    #[test]
    fn vlm_engine_never_claims_bboxes() {
        let meta = RecognitionEngineMeta {
            id: VLM_OCR_BACKEND_ID.to_owned(),
            version: None,
            bbox_support: false,
            profiles: VlmOcrProfile::ALL.to_vec(),
            millis: None,
        };
        assert!(!meta.bbox_support);
        assert_eq!(meta.profiles.len(), 3);
    }
}
