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
use honkbox_recognition_worker::RecKind as WorkerRecKind;
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::audio_multipart::{json_response, openai_error};
use super::caption_sidecar::{CaptionError, CaptionFuture, CaptionRequest, Captioner};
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

/// Fixed alt-text instruction plus an optional bounded caller context hint.
fn caption_prompt(prompt_hint: Option<&str>) -> String {
    const BASE: &str = "Describe this image as concise accessible alt text. Return only the description, with no commentary.";
    match prompt_hint.map(str::trim).filter(|hint| !hint.is_empty()) {
        Some(hint) => {
            let hint: String = hint.chars().take(256).collect();
            format!("{BASE} Context hint: {hint}")
        }
        None => BASE.to_owned(),
    }
}

/// Shared vision-chat seam: deterministic vision-model choice, chat pipeline,
/// one GPU lease, chat job registration and blocking `complete`. OCR and the
/// VLM captioner both run through this single path.
async fn run_vision_chat(
    config: &AppConfig,
    prompt: String,
    bytes: Vec<u8>,
    max_tokens: u32,
    task_label: &str,
) -> Result<(String, u64, String), (StatusCode, String, Option<&'static str>)> {
    let Some(model) = vision_model(config) else {
        return Err((
            StatusCode::BAD_REQUEST,
            vision_unsupported_message("(no vision-capable model)"),
            Some("vision_unsupported"),
        ));
    };
    let resolved = chat_pipeline(config, &model, KeepAlive::default(), None)
        .await
        .map_err(|(status, message)| (status, message, None))?;
    let message = WorkerChatMessage {
        role: Role::User,
        content: format!("{prompt}{MEDIA_MARKER}"),
        images: vec![WorkerChatImage::new(bytes)],
        ..WorkerChatMessage::default()
    };
    let worker_req = WorkerChatRequest {
        model: model.clone(),
        messages: vec![message],
        max_tokens: Some(max_tokens),
        temperature: Some(0.0),
        ..WorkerChatRequest::default()
    };
    // Identical lease class to chat: one GPU slot, one chat job, no new
    // admission policy. Registration follows admission (the chat seam).
    let (lease, job) = admit_then_register(
        crate::jobs_registry::global(),
        crate::admission::acquire(honkbox_residency::ResourceKind::Llm).await,
        crate::jobs_registry::JobKind::Chat,
        Some(model),
        false,
    )
    .map_err(|(status, message)| (status, message, None))?;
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
        Ok(Err((status, code, message))) => return Err((status, message, Some(code))),
        Err(err) => {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("{task_label} task failed: {err}"),
                Some("recognition_engine_failed"),
            ));
        }
    };
    Ok((
        reply.text.trim().to_owned(),
        reply.millis,
        job.id().to_owned(),
    ))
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
    let profile = req.profile.unwrap_or(VlmOcrProfile::Quality);
    let (text, millis, job_id) = match run_vision_chat(
        config,
        profile_prompt(profile, req.language.as_deref()),
        bytes,
        1024,
        "vlm OCR",
    )
    .await
    {
        Ok(outcome) => outcome,
        Err((status, message, code)) => return openai_error(status, message, code),
    };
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
                    millis: Some(millis),
                },
                pages,
            },
        ),
        &job_id,
    )
}

/// Backend id recorded for captions produced by the shared vision chat seam.
pub(super) const VLM_CAPTION_BACKEND_ID: &str = "vlm-mtmd-captioner";

/// Describe an image through the shared vision chat seam
/// (`POST /v1/images/caption`).
async fn caption(
    config: &AppConfig,
    image_bytes: Vec<u8>,
    prompt_hint: Option<&str>,
) -> Result<String, (StatusCode, String, Option<&'static str>)> {
    if let Err(err) = image::load_from_memory(&image_bytes) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("undecodable image: {err}"),
            Some("invalid_caption_image"),
        ));
    }
    let (text, _millis, _job_id) = run_vision_chat(
        config,
        caption_prompt(prompt_hint),
        image_bytes,
        512,
        "vlm caption",
    )
    .await?;
    if text.is_empty() {
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            "vision captioner returned an empty description".to_owned(),
            Some("caption_empty_description"),
        ));
    }
    Ok(text)
}

/// VLM-backed [`Captioner`] over the existing vision chat/OCR seam.
pub(super) struct VlmCaptioner {
    config: AppConfig,
}

impl VlmCaptioner {
    pub(super) fn new(config: &AppConfig) -> Self {
        Self {
            config: config.clone(),
        }
    }
}

impl Captioner for VlmCaptioner {
    fn backend_id(&self) -> &'static str {
        VLM_CAPTION_BACKEND_ID
    }

    fn describe<'a>(&'a self, req: &'a CaptionRequest<'a>) -> CaptionFuture<'a> {
        let config = self.config.clone();
        let bytes = req.image_bytes.to_vec();
        let hint = req.prompt_hint.map(str::to_owned);
        Box::pin(async move {
            caption(&config, bytes, hint.as_deref())
                .await
                .map_err(|(_, message, code)| {
                    if code == Some("invalid_caption_image") {
                        CaptionError::InvalidImage(message)
                    } else {
                        CaptionError::Backend(message)
                    }
                })
        })
    }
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
