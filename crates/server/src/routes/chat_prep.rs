//! Chat request-preparation helpers, extracted from `routes.rs`.
//!
//! The router registrations stay in `routes.rs`: the `OpenAPI` coverage gate
//! scans that file for `.route()` calls. Only the shared request helpers
//! live here.

use std::sync::Arc;
use std::time::Duration;

use honkbox_api_types::{
    ChatMessage, ChatRole, KeepAlive, ModelCatalogEntry, PrefixLayoutSpec, RequestFeatures,
};
use honkbox_llm_worker::{
    ChatImage as WorkerChatImage, ChatMessage as WorkerChatMessage,
    ChatRequest as WorkerChatRequest, KvQuant, LlmPipeline, Role, SamplerParams, SpecDecodeRequest,
    ToolCallSpec,
};
use salvo::http::{HeaderValue, StatusCode, header};
use salvo::prelude::Response;
use serde::Deserialize;

use super::AppConfig;
use super::embeddings::embeddings_model_gate;
use super::openai_constraints::openai_error_response;
use crate::swap::PrefixLayout;

/// `POST /v1/transcribe` query: model slug + language for the worker request;
/// `sample_rate` is required only for raw `audio/pcm-s16le` bodies.
/// `ttl_seconds` is per-request residency advice (NEW-8): clamped at this
/// route, consumed once per-kind swap actors land (audio pipelines are
/// startup-loaded today).
#[allow(dead_code)] // legacy transcribe query; kept for the audio adapter contract
#[derive(Debug, Deserialize)]
pub(crate) struct TranscribeQuery {
    pub(super) model: Option<String>,
    pub(super) language: Option<String>,
    pub(super) sample_rate: Option<u32>,
    pub(super) ttl_seconds: Option<u64>,
}

/// `api-types` message → worker message (`REQ-3`): the tool role,
/// `tool_call_id` and assistant `tool_calls` round-trip; missing/null
/// content becomes the empty string (assistant-with-tool_calls shape).
/// Media marker the projector's tokenizer splices embeddings at (the
/// llama.cpp mtmd default, `MtmdContext::default_marker()`). The server
/// splices it into message text at each `image_url` part's flattened-text
/// offset before the worker call, so image embeddings land where the
/// client put the parts.
pub(super) const MEDIA_MARKER: &str = "<__media__>";

/// Decode one `image_url` payload: a `data:<mime>;base64,<payload>` URI.
/// The bytes stay encoded (JPEG/PNG/…) — the projector's bitmap loader
/// sniffs the container format. A non-base64 `data:` URI cannot carry
/// image bytes; anything else is the [`image_data_rejection`] case.
pub(super) fn decode_image_url(url: &str) -> Result<Vec<u8>, String> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(image_data_rejection(url).unwrap_or_else(|| "invalid image_url".to_owned()));
    };
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err(format!(
            "malformed data: URI {url:?}: missing `,payload` section"
        ));
    };
    if meta.rsplit(';').next().is_none_or(|flag| flag != "base64") {
        return Err(format!(
            "unsupported data: URI {url:?}: image payloads must be base64 (`data:<mime>;base64,...`)"
        ));
    }
    // Standard with padding is the norm; tolerate the no-pad and URL-safe
    // variants rather than teaching clients the alphabet rules.
    for engine in [
        &base64::engine::general_purpose::STANDARD,
        &base64::engine::general_purpose::STANDARD_NO_PAD,
        &base64::engine::general_purpose::URL_SAFE,
        &base64::engine::general_purpose::URL_SAFE_NO_PAD,
    ] {
        if let Ok(bytes) = base64::engine::Engine::decode(engine, payload.trim()) {
            if bytes.is_empty() {
                break;
            }
            return Ok(bytes);
        }
    }
    Err("invalid image data URL: base64 payload does not decode (or is empty)".to_owned())
}

/// One API message → worker message. Vision messages get the media
/// marker spliced at their part offsets and the `data:` payloads decoded
/// to bytes; a bad payload is a client error the routes map to 400.
pub(super) fn worker_message(message: &ChatMessage) -> Result<WorkerChatMessage, String> {
    let role = match message.role {
        ChatRole::User => Role::User,
        ChatRole::Assistant => Role::Assistant,
        ChatRole::System => Role::System,
        ChatRole::Tool => Role::Tool,
    };
    let content = if message.content.images.is_empty() {
        message.content.text.clone().unwrap_or_default()
    } else {
        message.content.text_with_media_markers(MEDIA_MARKER)
    };
    let mut images = Vec::with_capacity(message.content.images.len());
    for image in &message.content.images {
        images.push(WorkerChatImage::new(decode_image_url(&image.url)?));
    }
    Ok(WorkerChatMessage {
        role,
        content,
        tool_call_id: message.tool_call_id.clone(),
        tool_calls: message
            .tool_calls
            .iter()
            .flatten()
            .map(|tc| ToolCallSpec {
                id: tc.id.clone(),
                name: tc.function.name.clone(),
                arguments: tc.function.arguments.clone(),
            })
            .collect(),
        images,
    })
}

/// All API messages → worker messages (vision decoding can fail per
/// message).
pub(super) fn worker_messages(messages: &[ChatMessage]) -> Result<Vec<WorkerChatMessage>, String> {
    messages.iter().map(worker_message).collect()
}

/// Chat-capability refusal message (shared by the completions envelope and
/// the native plain-text surface).
pub(super) fn chat_unsupported_message(model: &str) -> String {
    format!(
        "model {model:?} is not chat-capable: its catalog entry declares capabilities.chat = false (a mmproj projector file or non-chat weights cannot serve conversation turns)"
    )
}

/// Worker request skeleton shared by both routes: constraint fields absent
/// (`REQ-3` fields ride only on `/v1/chat/completions`), default sampler.
/// Message conversion (vision decoding) can fail per message — the caller
/// maps that to its surface's 400.
/// `spec` is the admission-validated `features.spec_decoding` knob (`None`
/// = the plain path); it rides the worker request into the backend.
pub(super) fn worker_request_base(
    slug: String,
    messages: Result<Vec<WorkerChatMessage>, String>,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    spec: Option<SpecDecodeRequest>,
    identity: Option<String>,
) -> Result<WorkerChatRequest, String> {
    Ok(WorkerChatRequest {
        model: slug,
        messages: messages?,
        max_tokens,
        temperature,
        seed: None,
        grammar: None,
        json_schema: None,
        json_object: false,
        tools_json: None,
        tool_choice_none: false,
        sampler: SamplerParams::default(),
        spec_decoding: spec,
        prefix_kv_identity: identity,
    })
}

/// `X-Job-Id` response-header name (NEW-3): every GPU route stamps its
/// in-flight registry id. On SSE routes it precedes the stream body (a
/// client can cancel the stream it is reading); on sync routes it arrives
/// with the completed response, so cancel-discovery goes through
/// `GET /v1/jobs`.
pub(super) const JOB_ID_HEADER: header::HeaderName = header::HeaderName::from_static("x-job-id");

/// Attach the job id header to a built response.
pub(super) fn with_job_id(mut response: Response, job_id: &str) -> Response {
    if let Ok(value) = HeaderValue::from_str(job_id) {
        response.headers_mut().insert(JOB_ID_HEADER, value);
    }
    response
}

/// Admission first, registration second: a rejected GPU request must not
/// enter the registry (no `job_registered`/`job_finished` events and no
/// `X-Job-Id` on a request that never ran). Every admitted route goes
/// through this one seam so the ordering cannot drift between them.
pub(super) fn admit_then_register(
    registry: &crate::jobs_registry::Registry,
    acquired: Result<crate::admission::GpuLease, (StatusCode, String)>,
    kind: crate::jobs_registry::JobKind,
    model: Option<String>,
    interruptible: bool,
) -> Result<(crate::admission::GpuLease, crate::jobs_registry::JobGuard), (StatusCode, String)> {
    let lease = acquired?;
    let device = lease.device_name().map(str::to_owned);
    let job = registry.register_on_device(kind, model, interruptible, device);
    Ok((lease, job))
}

/// The model-component prepare gate (`TASK-model-component-prepare-gate`):
/// refuse with a typed `deps_downloading` 503 naming the still-downloading
/// slugs BEFORE the GPU lease is taken or a job record is created. Called
/// on the RAW client model string (alias unresolved) ahead of catalog
/// resolution, and on the resolved slug ahead of admission. A slug that is
/// merely MISSING (neither installed nor downloading) passes through: the
/// route's own unknown-model refusal is the honest answer there. No new
/// HTTP route, no registry entry on refusal.
pub(super) fn deps_ready(
    config: &AppConfig,
    candidates: &[&str],
) -> Result<(), (StatusCode, String)> {
    let catalog = config.catalog.read().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "model catalog lock poisoned".to_owned(),
        )
    })?;
    let snapshot = Arc::clone(&*catalog);
    drop(catalog);
    let Err(deps) = config.downloads.check_model_ready(candidates, &snapshot) else {
        return Ok(());
    };
    if deps.downloading.is_empty() {
        // Missing-only: leave the refusal shape to the route's model
        // resolution (unknown-model 400/404).
        return Ok(());
    }
    Err((StatusCode::SERVICE_UNAVAILABLE, deps.to_string()))
}

/// REQ-8: image content on a model without a projector. Vision capability
/// is catalog-derived: a sibling mmproj projector next to the weights, or
/// an explicit operator `capabilities.vision = true`.
pub(super) fn vision_unsupported_message(model: &str) -> String {
    format!(
        "model {model:?} is not vision-capable: image_url parts need an mmproj projector next to the model weights (or an operator capabilities.vision override); see GET /v1/models modalities"
    )
}

/// Only `data:` URI image payloads are accepted: the server decodes the
/// base64 inline and hands the bytes to the projector's own image loader.
/// Remote URLs would turn the server into an outbound fetcher (SSRF
/// surface) — an explicit rejection, never a silent skip or a fetch.
pub(super) fn image_data_rejection(url: &str) -> Option<String> {
    (!url.starts_with("data:")).then(|| {
        format!(
            "unsupported image_url {url:?}: only data: URIs are accepted (remote URLs are not fetched)"
        )
    })
}

/// Vision gate over chat requests (all three chat routes): images in the
/// conversation need (a) a vision-capable model and (b) `data:` URI
/// payloads — or, when `[vision] remote_image_urls` is on, an `http(s)`
/// URL the fetch step authorizes and downloads (see
/// [`super::remote_images`]). `entry` is the resolved catalog entry
/// (`None` — e.g. the raw startup-configured model — is treated as not
/// vision-capable). `None` passes; `Some((message, code))` is the 400
/// payload (`code` names the error on the `OpenAI` surface). The worker
/// re-gates (defense in depth).
pub(super) fn vision_rejection(
    entry: Option<&ModelCatalogEntry>,
    messages: &[ChatMessage],
    remote_enabled: bool,
) -> Option<(String, &'static str)> {
    if !messages.iter().any(|message| message.content.has_image) {
        return None;
    }
    let model = entry.map_or_else(|| "?".to_owned(), |entry| entry.id.clone());
    if !entry.is_some_and(|entry| entry.capabilities.vision) {
        return Some((vision_unsupported_message(&model), "vision_unsupported"));
    }
    for message in messages {
        for image in &message.content.images {
            if let Some(rejection) = image_url_allowed(&image.url, remote_enabled) {
                return Some((rejection, "image_url_unsupported"));
            }
        }
    }
    None
}

/// One image URL through the gate: `data:` always passes; `http(s)` passes
/// only so the fetch step can authorize and download it; anything else is
/// the rejection.
fn image_url_allowed(url: &str, remote_enabled: bool) -> Option<String> {
    if url.starts_with("data:") {
        return None;
    }
    if remote_enabled && (url.starts_with("http://") || url.starts_with("https://")) {
        return None;
    }
    image_data_rejection(url)
}

/// Chat-capability gate (completions surface): a catalog entry advertising
/// `capabilities.chat = false` — a projector `mmproj*.gguf` file, an
/// operator-declared embedding, or any non-chat weights — is never silently
/// run through the chat pipeline (garbage tokens dressed up as a
/// completion). Mirrors the REQ-4 embeddings gate; `None` entry (the raw
/// startup-configured model) passes, the operator declared it by hand.
pub(super) fn chat_capable_gate(entry: &ModelCatalogEntry) -> Option<Response> {
    (!entry.capabilities.chat).then(|| {
        openai_error_response(
            StatusCode::BAD_REQUEST,
            chat_unsupported_message(&entry.id),
            Some("chat_unsupported"),
        )
    })
}

/// Request gates before any pipeline work (`/v1/chat/completions`): REQ-4
/// — an embeddings-capable model is never silently run through the chat
/// pipeline (the reply would be garbage tokens dressed up as a
/// completion); chat-capability (a projector file or operator-declared
/// non-chat weights) is refused by name for the same reason; REQ-8 — an
/// `image_url` content part is gated on model vision capability and
/// `data:` URI payloads (or allowlisted `http(s)` URLs when
/// `[vision] remote_image_urls` is on), an explicit 400 `OpenAI` envelope
/// either way. `Some(response)` is the ready-made rejection.
pub(super) fn completions_request_gates(
    entry: &ModelCatalogEntry,
    model: &str,
    messages: &[ChatMessage],
    remote_enabled: bool,
) -> Option<Response> {
    embeddings_model_gate(entry, model)
        .or_else(|| chat_capable_gate(entry))
        .or_else(|| {
            vision_rejection(Some(entry), messages, remote_enabled).map(|(message, code)| {
                openai_error_response(StatusCode::BAD_REQUEST, message, Some(code))
            })
        })
}

/// Clamp over-cap per-request `ttl_seconds` advice down to the configured
/// cap (`[swap] max_ttl_secs`) with a `warn!` — never a 400: third-party
/// clients send arbitrary values and the clamp is exactly as safe as a
/// rejection would be. `None` passes through (no advice); the swap manager
/// re-caps defensively when it applies the budget.
pub(super) fn clamp_ttl_seconds(max: Duration, value: Option<u64>) -> Option<u64> {
    let secs = value?;
    let cap = max.as_secs();
    if secs > cap {
        tracing::warn!(
            requested = secs,
            cap,
            "ttl_seconds above [swap] max_ttl_secs; clamping (never rejected)"
        );
        return Some(cap);
    }
    Some(secs)
}

/// Map a swap error onto the HTTP contract: an unknown / non-LLM slug is a
/// 400 (same semantics as `validate_model`), a failed construction is a 500
/// naming the cause (the cache stays consistent — nothing was inserted),
/// except a checksum-mismatch refusal, which maps to 409 with code
/// `checksum_mismatch`.
pub(super) fn swap_rejection(err: crate::swap::SwapError) -> (StatusCode, String) {
    if err.is_checksum_mismatch() {
        return (StatusCode::CONFLICT, err.to_string());
    }
    match err {
        crate::swap::SwapError::UnknownSlug(message) => (StatusCode::BAD_REQUEST, message),
        crate::swap::SwapError::Load(message) => (StatusCode::INTERNAL_SERVER_ERROR, message),
        crate::swap::SwapError::Busy => (
            StatusCode::TOO_MANY_REQUESTS,
            "gpu slot busy: another load or inference is running; retry later".to_owned(),
        ),
        crate::swap::SwapError::OverBudget(message) => (StatusCode::SERVICE_UNAVAILABLE, message),
    }
}

/// The resolved chat pipeline plus its verified identity: the pipeline for
/// the request, and — when the swap manager verified the model — the
/// identity key the prefix/KV reuse store keys on (`None` without a swap
/// manager: no verification, no reuse for the request).
pub(super) struct ChatPipeline {
    pub pipe: Arc<dyn LlmPipeline>,
    pub identity: Option<String>,
}

/// Refuse inference when the resolved model's checksum sidecar is marked
/// mismatch (trusted declared digest disagreed with bytes). Bytes are kept.
fn checksum_mismatch_rejection(config: &AppConfig, model: &str) -> Option<(StatusCode, String)> {
    let catalog = config.catalog_snapshot();
    let entry = super::openai_chat::resolve_model_entry(model, &catalog)?;
    if honkbox_registry::artifact_meta::checksum_state(std::path::Path::new(&entry.path))
        == honkbox_registry::artifact_meta::ChecksumState::Mismatch
    {
        return Some((
            StatusCode::CONFLICT,
            format!(
                "model checksum mismatch for {:?}: sha256 sidecar disagrees with bytes; inference refused, bytes kept (code: {})",
                entry.slug,
                honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH,
            ),
        ));
    }
    None
}

/// Resolve the chat pipeline for a request: through the swap manager when
/// active (the clamped `keep_alive` advice rides along as the entry's
/// window/pin/unload decision), otherwise the startup-configured static
/// pipeline.
pub(super) async fn chat_pipeline(
    config: &AppConfig,
    model: &str,
    keep_alive: KeepAlive,
    kv_override: Option<KvQuant>,
) -> Result<ChatPipeline, (StatusCode, String)> {
    if let Some(rejection) = checksum_mismatch_rejection(config, model) {
        return Err(rejection);
    }
    match &config.swap {
        Some(swap) => {
            // The verified identity (digest-memoized) keys the worker-side
            // prefix/KV store; resolving before the load keeps the same
            // verification contract as the prefix-layout path.
            let identity = swap
                .resolve(model, kv_override)
                .await
                .map_err(swap_rejection)?;
            let pipe = swap
                .get_for(model, None, keep_alive, kv_override)
                .await
                .map_err(swap_rejection)?;
            Ok(ChatPipeline {
                pipe,
                identity: Some(identity.key),
            })
        }
        // No swap manager: the startup pipeline is already built with its
        // configured KV type. A request override that disagrees cannot be
        // honored — an explicit rejection, never a silent reuse.
        None if kv_override.is_some() => Err((
            StatusCode::CONFLICT,
            "features.kv_cache_quant requires the swap manager (no hot-swap of the \
             startup pipeline); enable [swap] or drop the override"
                .to_owned(),
        )),
        None => Ok(ChatPipeline {
            pipe: config.llm.clone(),
            identity: None,
        }),
    }
}

/// Parse a caller-declared KV element type. Unknown spellings are rejected;
/// there is no silent default to another quant.
fn parse_kv_quant(label: &str) -> Option<KvQuant> {
    KvQuant::parse(label)
}

/// One admission check the native and `OpenAI` surfaces share: unknown and
/// above-capability `features.*` values are a 400 (`invalid_request_error`,
/// `param: "features.<field>"`, `code: "capability_unavailable"`), never a
/// silent clamp (TASK-llm-inference-feature-gating). Returns the validated
/// KV override for the swap manager and the validated speculative-decoding
/// knob for the worker request.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct ValidatedFeatures {
    /// `features.kv_cache_quant` (the swap identity rides it).
    pub kv_override: Option<KvQuant>,
    /// `features.spec_decoding` (`Some` = the request asks for speculative
    /// decoding; the depth is already within the advertised bound).
    pub spec: Option<SpecDecodeRequest>,
}

pub(super) fn validate_features(
    features: Option<&RequestFeatures>,
    advert: &super::capabilities::LlmFeatureAdvertisement,
) -> Result<ValidatedFeatures, (&'static str, String)> {
    let Some(features) = features else {
        return Ok(ValidatedFeatures::default());
    };
    let mut validated = ValidatedFeatures::default();
    if let Some(spec) = &features.spec_decoding {
        if spec.enabled && !advert.spec_enabled {
            return Err((
                "features.spec_decoding.enabled",
                "speculative decoding is not enabled in this build (capabilities.features.\
                 spec_decoding.enabled is false)"
                    .to_owned(),
            ));
        }
        if let Some(max_draft) = spec.max_draft
            && max_draft > advert.spec_max_draft
        {
            return Err((
                "features.spec_decoding.max_draft",
                format!(
                    "requested max_draft {max_draft} exceeds the advertised maximum {}",
                    advert.spec_max_draft
                ),
            ));
        }
        // An explicit `enabled: false` is honored as the plain path.
        if spec.enabled {
            validated.spec = Some(SpecDecodeRequest {
                max_draft: spec.max_draft,
            });
        }
    }
    if let Some(label) = features.kv_cache_quant.as_deref() {
        let Some(quant) = KvQuant::parse(label) else {
            return Err((
                "features.kv_cache_quant",
                format!(
                    "unknown kv_cache_quant {label:?}: not one of f16, q8_0, q4_0, bf16, iq4_nl"
                ),
            ));
        };
        if !advert.kv_quant.contains(&quant.label()) {
            return Err((
                "features.kv_cache_quant",
                format!(
                    "kv_cache_quant {label:?} is not advertised by this build (capabilities.\
                     features.kv_quant); see GET /v1/capabilities"
                ),
            ));
        }
        validated.kv_override = Some(quant);
    }
    Ok(validated)
}

/// Parse a caller-declared prefix layout. An unknown K/V element type is a
/// named 400 — never a silent fallback to the worker's default quant.
pub(super) fn prefix_layout_from_dto(
    spec: &PrefixLayoutSpec,
) -> Result<PrefixLayout, (StatusCode, String)> {
    let quant = parse_kv_quant(&spec.quant).ok_or_else(|| {
        (
            StatusCode::BAD_REQUEST,
            format!(
                "unknown prefix KV quant {:?}; expected f16 or q8_0",
                spec.quant
            ),
        )
    })?;
    Ok(PrefixLayout {
        prefix_tokens: spec.prefix_tokens,
        layers: spec.layers,
        kv_dim: spec.kv_dim,
        quant,
    })
}

/// Resolve a chat pipeline with explicit prefix reuse. A declared layout is
/// reused only when the verified identity AND the layout both match the
/// resident; a mismatch is a named 409. A miss proceeds through ordinary
/// (identity-verified) admission — never a bare-slug reuse.
pub(super) async fn chat_pipeline_with_prefix(
    config: &AppConfig,
    model: &str,
    layout: Option<PrefixLayout>,
    keep_alive: KeepAlive,
    kv_override: Option<KvQuant>,
) -> Result<ChatPipeline, (StatusCode, String)> {
    if let (Some(swap), Some(layout)) = (&config.swap, layout) {
        let identity = swap
            .resolve(model, kv_override)
            .await
            .map_err(swap_rejection)?;
        match swap.reuse_prefix(&identity, layout) {
            Ok(Some(pipe)) => {
                return Ok(ChatPipeline {
                    pipe,
                    identity: Some(identity.key),
                });
            }
            Ok(None) => {}
            Err(err) => return Err((StatusCode::CONFLICT, err.to_string())),
        }
    }
    chat_pipeline(config, model, keep_alive, kv_override).await
}

#[cfg(test)]
mod feature_gate_tests {
    use super::super::capabilities::LlmFeatureAdvertisement;
    use super::*;
    use honkbox_api_types::SpecDecodingFeatures;

    fn advert(kv_quant: &[&'static str], spec: bool, max_draft: u32) -> LlmFeatureAdvertisement {
        LlmFeatureAdvertisement {
            kv_quant: kv_quant.to_vec(),
            spec_enabled: spec,
            spec_max_draft: max_draft,
            spec_modes: Vec::new(),
        }
    }

    fn kv(label: &str) -> RequestFeatures {
        RequestFeatures {
            spec_decoding: None,
            kv_cache_quant: Some(label.to_owned()),
        }
    }

    #[test]
    fn absent_features_pass() {
        assert_eq!(
            validate_features(None, &advert(&["f16"], false, 0)),
            Ok(ValidatedFeatures::default())
        );
        let empty = RequestFeatures::default();
        assert_eq!(
            validate_features(Some(&empty), &advert(&["f16"], false, 0)),
            Ok(ValidatedFeatures::default())
        );
    }

    #[test]
    fn kv_within_capability_is_accepted() {
        let list = ["f16", "q8_0", "q4_0", "bf16", "iq4_nl"];
        for label in list {
            let validated =
                validate_features(Some(&kv(label)), &advert(&list, false, 0)).expect("accepted");
            assert_eq!(validated.kv_override.map(KvQuant::label), Some(label));
            assert_eq!(validated.spec, None);
        }
    }

    #[test]
    fn kv_above_capability_is_rejected_by_name() {
        // q8_0 exists as a type but the build does not advertise it.
        let (param, message) = validate_features(Some(&kv("q8_0")), &advert(&["f16"], false, 0))
            .expect_err("above capability");
        assert_eq!(param, "features.kv_cache_quant");
        assert!(message.contains("not advertised"), "{message}");
    }

    #[test]
    fn unknown_kv_spelling_is_rejected_by_name() {
        let (param, message) = validate_features(Some(&kv("q6_k")), &advert(&["f16"], false, 0))
            .expect_err("unknown spelling");
        assert_eq!(param, "features.kv_cache_quant");
        assert!(message.contains("unknown kv_cache_quant"), "{message}");
    }

    #[test]
    fn spec_decoding_rejected_while_compiled_out() {
        // A build with `llm-spec-decode` compiled out advertises
        // `spec_enabled: false` (the derived advertisement collapses the
        // compiled+configured AND), so an enabled request is a named 400.
        let features = RequestFeatures {
            spec_decoding: Some(SpecDecodingFeatures {
                enabled: true,
                max_draft: None,
            }),
            kv_cache_quant: None,
        };
        let (param, message) = validate_features(Some(&features), &advert(&["f16"], false, 0))
            .expect_err("spec decoding compiled out");
        assert_eq!(param, "features.spec_decoding.enabled");
        assert!(message.contains("not enabled in this build"), "{message}");
    }

    #[test]
    fn spec_decoding_disabled_request_takes_the_plain_path() {
        let features = RequestFeatures {
            spec_decoding: Some(SpecDecodingFeatures {
                enabled: false,
                max_draft: Some(3),
            }),
            kv_cache_quant: None,
        };
        let validated = validate_features(Some(&features), &advert(&["f16"], true, 4))
            .expect("disabled knob is not an error");
        assert_eq!(validated.spec, None, "enabled: false = plain path");
        assert_eq!(validated.kv_override, None);
    }

    #[test]
    fn spec_decoding_enabled_when_advertised_is_accepted() {
        let features = RequestFeatures {
            spec_decoding: Some(SpecDecodingFeatures {
                enabled: true,
                max_draft: None,
            }),
            kv_cache_quant: None,
        };
        let validated = validate_features(Some(&features), &advert(&["f16"], true, 4))
            .expect("compiled in and configured");
        assert_eq!(
            validated.spec,
            Some(SpecDecodeRequest { max_draft: None }),
            "no max_draft = the configured bound governs"
        );
    }

    #[test]
    fn max_draft_above_advertised_bound_is_rejected() {
        let features = RequestFeatures {
            spec_decoding: Some(SpecDecodingFeatures {
                enabled: true,
                max_draft: Some(1),
            }),
            kv_cache_quant: None,
        };
        // 0 = none advertised -> ANY requested depth is above capability.
        let (param, message) = validate_features(Some(&features), &advert(&["f16"], true, 0))
            .expect_err("no draft depth advertised");
        assert_eq!(param, "features.spec_decoding.max_draft");
        assert!(
            message.contains("exceeds the advertised maximum 0"),
            "{message}"
        );
        // An advertised bound accepts exactly `<= bound`.
        let ok = validate_features(Some(&features), &advert(&["f16"], true, 4));
        assert_eq!(
            ok,
            Ok(ValidatedFeatures {
                kv_override: None,
                spec: Some(SpecDecodeRequest { max_draft: Some(1) }),
            }),
            "spec with the gate compiled in passes"
        );
    }

    #[test]
    fn unknown_feature_field_is_a_deserialization_400() {
        let err = serde_json::from_str::<RequestFeatures>(
            r#"{"kv_cache_quant": "f16", "top_k_boost": 3}"#,
        )
        .expect_err("deny_unknown_fields");
        assert!(err.to_string().contains("unknown field"), "{err}");
        let parsed: RequestFeatures =
            serde_json::from_str(r#"{"kv_cache_quant": "q8_0"}"#).expect("valid");
        assert_eq!(parsed.kv_cache_quant.as_deref(), Some("q8_0"));
    }
}
