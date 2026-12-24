//! `POST /v1/images/generations` handler, extracted from `routes.rs`.
//!
//! The router registration and the `OpenAPI` `paths(...)` entry stay in
//! `routes.rs`; only the handler and its private helpers live here.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use honkbox_api_types::{
    ImageArtifact, ImageB64, ImageVariantFailure, ImagesGenerationRequest,
    ImagesGenerationResponse, ModelCatalog, ModelKind, OpenAiError,
};
use salvo::http::{HeaderMap, ParseError, StatusCode};
use salvo::prelude::{Depot, Json, Request, Response};

use super::chat_prep::{admit_then_register, with_job_id};
use super::images_controlnet::resolve_controlnet;
use super::images_inputs::{
    DeliveryMode, resolve_loras, resolve_vae_clip, validate_batch, validate_images_request,
};
use super::images_recipe::{base_model_of, resolve_sd_model};
use super::request_cache::{CacheKey, RequestCache};
use super::{AppConfig, epoch_secs, resolve_model_entry};
use crate::catalog::license_gate::LicenseRefusal;
use crate::jobs::determinism::canonical_hash;
use crate::salvo_support::{body_too_large, config, respond};

/// A JSON response with compact JSON body and `application/json` content type.
fn json_response<T: serde::Serialize + Send>(value: T) -> Response {
    let mut response = Response::default();
    response.headers.insert(
        salvo::http::header::CONTENT_TYPE,
        salvo::http::HeaderValue::from_static("application/json"),
    );
    response.render(Json(value));
    response
}

/// Inline-only canonical-request cache: identical requests replay the first
/// response without ever acquiring a GPU lease. Artifact delivery is excluded
/// because each run mints fresh job/artifact ids.
///
/// Caches are scoped to the serving pipeline/catalog pair, never
/// process-global: distinct `AppConfig` setups in one process must not replay
/// each other's responses. The map keeps strong `Arc`s to both while the
/// cache holds live entries, so those addresses cannot be recycled into a
/// different config and collide with the same key.
struct ScopedGenerationCache {
    /// Pin both addresses while responses may still be replayed.
    _pipeline: Arc<dyn honkbox_sd_core::SdPipeline>,
    _catalog: Arc<std::sync::RwLock<Arc<honkbox_api_types::ModelCatalog>>>,
    cache: RequestCache<serde_json::Value>,
}

type GenerationCaches = HashMap<(usize, usize), Arc<ScopedGenerationCache>>;

static GENERATION_CACHES: LazyLock<Mutex<GenerationCaches>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Cache for this config's pipeline/catalog pair. Empty (expired) caches are
/// reclaimed, and with them the address pins: recycled addresses start fresh.
fn scoped_generation_cache(config: &AppConfig) -> Arc<ScopedGenerationCache> {
    let key = (
        Arc::as_ptr(&config.sd).cast::<()>() as usize,
        Arc::as_ptr(&config.catalog).cast::<()>() as usize,
    );
    let mut caches = GENERATION_CACHES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    caches.retain(|_, cache| !cache.cache.is_empty());
    Arc::clone(caches.entry(key).or_insert_with(|| {
        Arc::new(ScopedGenerationCache {
            _pipeline: Arc::clone(&config.sd),
            _catalog: Arc::clone(&config.catalog),
            cache: RequestCache::new(64, Duration::from_secs(300)),
        })
    }))
}

/// Stream a file into SHA-256 with a fixed buffer; never load a whole asset.
fn file_sha256(path: &std::path::Path) -> Option<String> {
    use sha2::Digest as _;
    let mut file = std::fs::File::open(path).ok()?;
    let mut hasher = sha2::Sha256::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        let read = std::io::Read::read(&mut file, &mut buf).ok()?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Some(crate::artifacts::hex_lower(hasher.finalize().as_slice()))
}

/// Digest the caller-supplied CLIP tokenizer assets for ash cache identity.
///
/// ponytail: env-var assets only; no new serve-side config knob. `None` means
/// a required asset is absent/unreadable, so the response must bypass the
/// cache — never a stable marker. Upgrade to config-owned paths when ash gains
/// a serve-side tokenizer setting.
fn ash_tokenizer_digest() -> Option<String> {
    let dir = std::env::var_os("HONKBOX_ASH_CLIP_VOCAB_DIR")?;
    let dir = std::path::Path::new(&dir);
    let digests = ["vocab.json", "merges.txt"]
        .iter()
        .map(|name| file_sha256(&dir.join(name)))
        .collect::<Option<Vec<_>>>()?;
    Some(digests.join(":"))
}

/// Cache identity for one inline generation. The checkpoint identity key (or
/// the `"stub"` marker) and the verified `LoRA` adapter digests replace the old
/// `"none"`-fallback components; the resolved model entry replaces the
/// whole-catalog hash so unrelated discoveries do not invalidate entries.
fn generation_cache_key(
    backend_id: &str,
    model_identity: &str,
    req: &ImagesGenerationRequest,
    identity_key: &str,
    tokenizer_digest: &str,
    lora_digests: &str,
) -> String {
    format!(
        "{}:{}:{}:{}:{}:{}",
        backend_id,
        model_identity,
        canonical_hash(&serde_json::to_value(req).unwrap_or(serde_json::Value::Null)),
        identity_key,
        tokenizer_digest,
        lora_digests,
    )
}

/// The checkpoint identity behind one inline generation's cache key
/// (TASK-image-response-cache-identity). `Verified` carries the structured
/// `InferenceIdentity` whose `key()` replaces the old `"none"`-fallback
/// digest component; `Stub` is the backend-stub marker (no file read);
/// `Unverifiable` bypasses the cache entirely — lookup AND insert.
#[derive(Debug)]
pub(super) enum StartupCheckpointIdentity {
    /// The checkpoint's bytes are verified; the entry identity is exact.
    Verified(crate::swap::inference_identity::InferenceIdentity),
    /// The configured backend is the stub pipeline; no checkpoint file.
    Stub,
    /// No catalog entry/path resolves, or the verified digest failed
    /// (missing, unreadable, or the file changed mid-hash): render fresh,
    /// insert nothing, never fall back to a slug-only key.
    Unverifiable,
}

/// The single 64-hex tokenizer component of the image identity: the raw
/// `ash_tokenizer_digest` component digests are folded through SHA-256 so
/// `TokenizerSource::External` carries one well-formed digest. Missing assets
/// never reach this function — the resolver fails closed to `Unverifiable`.
fn tokenizer_identity_sha256(components: &str) -> String {
    use sha2::Digest as _;
    let mut hasher = sha2::Sha256::new();
    hasher.update(components.as_bytes());
    crate::artifacts::hex_lower(hasher.finalize().as_slice())
}

/// Pure resolver: map a backend + tokenizer component string + a verified
/// checkpoint-digest outcome to the entry identity. The async route does
/// the catalog resolution and the (blocking-pool) digest verification and
/// passes the result in, so this stays unit-testable without I/O.
fn startup_checkpoint_identity(
    backend_id: &str,
    tokenizer_digest: Option<&str>,
    verified: Option<Result<String, crate::downloads::ArtifactDigestError>>,
) -> StartupCheckpointIdentity {
    if backend_id == "stub" {
        return StartupCheckpointIdentity::Stub;
    }
    let Some(Ok(digest)) = verified else {
        return StartupCheckpointIdentity::Unverifiable;
    };
    let tokenizer = if backend_id == "ash-sd" {
        let Some(components) = tokenizer_digest else {
            // No external tokenizer content: bypass rather than key on "none".
            return StartupCheckpointIdentity::Unverifiable;
        };
        crate::swap::inference_identity::TokenizerSource::External {
            sha256: tokenizer_identity_sha256(components),
        }
    } else {
        // GGUF/engine tokenizer metadata is covered by the weights digest.
        crate::swap::inference_identity::TokenizerSource::Embedded
    };
    let identity = crate::swap::inference_identity::InferenceIdentity::new(
        crate::swap::inference_identity::IdentityTask::Image,
        vec![(
            crate::swap::inference_identity::ArtifactRole::Weights,
            digest,
        )],
        tokenizer,
        serde_json::json!({
            "backend_id": backend_id,
        }),
        honkbox_sd_core::engine_version_for(backend_id)
            .unwrap_or("unknown")
            .to_owned(),
        env!("CARGO_PKG_VERSION").to_owned(),
    );
    identity.map_or(
        StartupCheckpointIdentity::Unverifiable,
        StartupCheckpointIdentity::Verified,
    )
}

/// The process-global memo for SD checkpoint digests: a warm inline request
/// pays one metadata probe; the first one reuses a describing sidecar or
/// hashes once, on the blocking pool.
static SD_CHECKPOINT_MEMO: LazyLock<crate::downloads::StampDigestMemo> =
    LazyLock::new(crate::downloads::StampDigestMemo::new);
/// Refuse conditioning the direct-Vulkan backend cannot actually apply.
///
/// `sd-cpp` honors `LoRAs`, hires-fix and img2img/inpaint inputs; the stub and
/// injected test pipelines may implement their own semantics. Only `ash-sd`
/// is known to ignore these fields today, so it alone answers 501 instead of
/// rendering without what was requested. `ControlNet` has its own guard.
pub(super) fn reject_unhonored_conditioning(
    backend_id: &str,
    loras: bool,
    hires: bool,
    image_inputs: bool,
) -> Option<Response> {
    if backend_id != "ash-sd" {
        return None;
    }
    let field = if hires {
        "hires_fix"
    } else if loras {
        "loras"
    } else if image_inputs {
        "init_image/mask_image"
    } else {
        return None;
    };
    Some(conditioning_unsupported_response(field, backend_id))
}

/// The one honest 501 for conditioning a pipeline refuses: the pre-flight
/// guard, the generation path and the edit route answer the same named
/// `conditioning_unsupported` shape.
pub(super) fn conditioning_unsupported_response(field: &str, backend_id: &str) -> Response {
    super::openai_error_response(
        StatusCode::NOT_IMPLEMENTED,
        format!(
            "{field} is accepted and validated but not applied: the configured {backend_id:?} pipeline ignores it — the request is refused rather than rendered without it"
        ),
        Some("conditioning_unsupported"),
    )
}
/// Resolve the optional hires-fix upscaler slug, mirroring
/// `resolve_controlnet`: alias-or-slug against the catalog with
/// `upscaler` kind only (400 `unknown_upscaler` otherwise), and an honest
/// 501 `upscaler_unsupported` when the configured pipeline is not the
/// sd-cpp backend that can apply a model-backed pass. `(None, None, None)` =
/// no slug requested (latent hires, byte-identical to before); on success the
/// second item is the resolved catalog slug the license gate must use (a raw
/// request alias would miss `record_for_slug` id/slug join). Resolution
/// stays OUTSIDE the pure `validate_hires_fix` so that validator and its
/// property harness remain untouched.
pub(super) fn resolve_upscaler<'a>(
    req: &ImagesGenerationRequest,
    catalog: &'a ModelCatalog,
    pipeline: &dyn honkbox_sd_core::SdPipeline,
) -> (
    Option<std::path::PathBuf>,
    Option<&'a str>,
    Option<Response>,
) {
    let Some(slug) = req
        .hires_fix
        .as_ref()
        .and_then(|hires| hires.upscaler.as_deref())
        .map(str::trim)
        .filter(|slug| !slug.is_empty())
    else {
        return (None, None, None);
    };
    let entry = match resolve_model_entry(slug, catalog) {
        Some(entry) if entry.kind == ModelKind::Upscaler => entry,
        _ => {
            return (
                None,
                None,
                Some(super::openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!(
                        "unknown upscaler {slug:?}: not an upscaler catalog slug or alias (see GET /v1/models)"
                    ),
                    Some("unknown_upscaler"),
                )),
            );
        }
    };
    if honkbox_registry::artifact_meta::checksum_state(std::path::Path::new(&entry.path))
        == honkbox_registry::artifact_meta::ChecksumState::Mismatch
    {
        return (
            None,
            None,
            Some(super::openai_error_response(
                StatusCode::CONFLICT,
                format!(
                    "model checksum mismatch for {:?}: sha256 sidecar disagrees with bytes; inference refused, bytes kept",
                    entry.slug
                ),
                Some(honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH),
            )),
        );
    }
    if pipeline.backend_id() != honkbox_sd_core::SD_CPP_BACKEND_ID {
        return (
            None,
            None,
            Some(super::openai_error_response(
                StatusCode::NOT_IMPLEMENTED,
                format!(
                    "upscaler {slug:?} is accepted and validated but not applied: the configured {:?} pipeline does not apply model-backed hires upscaling — the request is refused rather than rendered with the latent upscaler",
                    pipeline.backend_id()
                ),
                Some("upscaler_unsupported"),
            )),
        );
    }
    (
        Some(std::path::PathBuf::from(&entry.path)),
        Some(entry.slug.as_str()),
        None,
    )
}
/// Write one HTTP generation's job bundle with optional lossless PNG master
/// (best-effort: a bundle-write failure never fails an otherwise successful generation).
pub(super) fn write_generation_bundle_with_media(
    config: &AppConfig,
    inputs: &crate::jobs::BundleInputs,
    bytes: &[u8],
    elapsed_ms: u64,
    media: &crate::jobs::BundleMediaMeta<'_>,
    policy: &mut crate::jobs::policy_decisions::PolicyDecisionLog,
) {
    let Some(data_dir) = &config.data_dir else {
        return;
    };
    if let Err(err) = crate::jobs::write_bundle_with_media(
        data_dir,
        inputs,
        bytes,
        elapsed_ms,
        media,
        Some(policy),
    ) {
        tracing::warn!(error = %err, "job bundle write failed for HTTP generation");
    }
}

/// Artifact-mode bundle write with optional lossless PNG master and artifact
/// ids: a missing data dir or failed write fails the request loudly.
pub(super) fn write_generation_bundle_strict_with_media(
    config: &AppConfig,
    inputs: &crate::jobs::BundleInputs,
    bytes: &[u8],
    elapsed_ms: u64,
    media: &crate::jobs::BundleMediaMeta<'_>,
    policy: &mut crate::jobs::policy_decisions::PolicyDecisionLog,
) -> Result<String, String> {
    let data_dir = config
        .data_dir
        .as_ref()
        .ok_or_else(|| "artifact delivery requires a configured data dir".to_owned())?;
    let dir = crate::jobs::write_bundle_with_media(
        data_dir,
        inputs,
        bytes,
        elapsed_ms,
        media,
        Some(policy),
    )
    .map_err(|err| format!("job bundle write failed: {err}"))?;
    Ok(dir.to_string_lossy().into_owned())
}
/// Contact-sheet geometry: 128px square thumbnails, at most four columns.
/// With the batch cap of 16 the sheet never exceeds 512x512 pixels.
const CONTACT_THUMB_PX: u32 = 128;
const CONTACT_COLUMNS: u32 = 4;

/// Tile successful variants into a bounded PNG; failed slots stay blank.
/// Decoding reuses the workspace image crate — no second codec dependency.
fn contact_sheet_png(images: &[(u32, &[u8])], count: u32) -> Result<Vec<u8>, String> {
    let columns = count.min(CONTACT_COLUMNS);
    let rows = count.div_ceil(columns);
    let mut sheet = image::RgbaImage::new(columns * CONTACT_THUMB_PX, rows * CONTACT_THUMB_PX);
    for pixel in sheet.pixels_mut() {
        *pixel = image::Rgba([255, 255, 255, 255]);
    }
    for (index, bytes) in images {
        let decoded = image::load_from_memory(bytes)
            .map_err(|err| format!("cannot decode variant {index} for contact sheet: {err}"))?;
        let thumb = decoded.thumbnail(CONTACT_THUMB_PX, CONTACT_THUMB_PX);
        let x = i64::from((index % columns) * CONTACT_THUMB_PX);
        let y = i64::from((index / columns) * CONTACT_THUMB_PX);
        image::imageops::overlay(&mut sheet, &thumb, x, y);
    }
    let mut out = Vec::new();
    let mut cursor = std::io::Cursor::new(&mut out);
    image::DynamicImage::ImageRgba8(sheet)
        .write_to(&mut cursor, image::ImageFormat::Png)
        .map_err(|err| format!("cannot encode contact sheet: {err}"))?;
    Ok(out)
}

/// Artifact-promotion metadata collected during a multi-image loop and
/// emitted only after the batch media manifest is durable.
struct DeferredBatchResult {
    id: String,
    sha256: String,
    size_bytes: u64,
    name: String,
    index: u32,
    primary: bool,
}

/// Strict batch bundle write: every variant and its contact sheet share one
/// job dir. A missing data dir fails artifact delivery loudly.
#[allow(clippy::too_many_arguments)]
fn write_batch_bundle_strict(
    config: &AppConfig,
    inputs: &[crate::jobs::BundleInputs],
    images: &[Vec<u8>],
    indices: &[u32],
    sheet: &[u8],
    elapsed_ms: u64,
    cell_extras: Option<&[serde_json::Value]>,
    sheet_grid_meta: Option<&serde_json::Value>,
    media: &crate::jobs::BatchBundleMedia<'_>,
    policy: &mut crate::jobs::policy_decisions::PolicyDecisionLog,
) -> Result<String, String> {
    let data_dir = config
        .data_dir
        .as_ref()
        .ok_or_else(|| "artifact delivery requires a configured data dir".to_owned())?;
    let dir = crate::jobs::write_batch_bundle_with_media(
        data_dir,
        inputs,
        images,
        indices,
        sheet,
        elapsed_ms,
        cell_extras,
        sheet_grid_meta,
        media,
        Some(policy),
    )
    .map_err(|err| format!("job batch bundle write failed: {err}"))?;
    Ok(dir.to_string_lossy().into_owned())
}

/// Default generation recipe for the HTTP surface: the same defaults as
/// `honkbox generate` (seed 42 base, 20 steps, euler/normal, CFG 7.0),
/// recorded in the bundle sidecars. Per-image seed = base + index; a
/// request may override the recipe (`sampler`/`scheduler`/`cfg_scale`/
/// `negative_prompt`/`seed`) or name a curated `recipe` — explicit fields
/// win over recipe defaults, and omitted fields fall back to these server
/// defaults.
pub(super) const IMAGE_SEED_BASE: u64 = 42;
/// Server-default diffusion steps for the HTTP surface (CLI default): used
/// when the request names no recipe and passes no `steps` override.
#[allow(dead_code)] // used by the binary; standalone route-module test crates need not call it
pub(super) const IMAGE_STEPS: u32 = 20;

/// Why an image generation stopped: a backend failure (500), or the job's
/// cancel token/flag interrupted the in-flight render — kept a named
/// variant so the route can answer the honest 409 `job_cancelled` instead
/// of a generic 500.
pub(super) enum GenerateFailure {
    Cancelled,
    Failed,
}

/// Route failure for the image routes: the shared `GenerateFailure` has no
/// case for conditioning a pipeline refuses, so this typed form keeps that
/// answer out of the generic 500 path — a named 501 `conditioning_unsupported`
/// on both `/v1/images/generations` and `/v1/images/edits`.
pub(super) enum GenerationFailure {
    Cancelled,
    Failed(String),
    UnsupportedConditioning(String),
}

impl GenerationFailure {
    fn from_sd_error(err: honkbox_sd_core::SdError) -> Self {
        match err {
            honkbox_sd_core::SdError::Cancelled => Self::Cancelled,
            honkbox_sd_core::SdError::UnsupportedConditioning { field } => {
                Self::UnsupportedConditioning(field)
            }
            other => Self::Failed(other.to_string()),
        }
    }

    /// Keeps the untyped byte wrapper's `GenerateFailure` signature intact.
    fn into_generate_failure(self) -> GenerateFailure {
        match self {
            Self::Cancelled => GenerateFailure::Cancelled,
            Self::Failed(_) | Self::UnsupportedConditioning(_) => GenerateFailure::Failed,
        }
    }
}

/// One fresh engine-stop flag per image. The job token is the cross-image
/// cancel state; a flag left set by image 1 must never be inherited by
/// image 2 before it starts.
pub(super) fn new_image_cancel_flag() -> Arc<AtomicBool> {
    Arc::new(AtomicBool::new(false))
}

/// 409 body for a cancel that landed before image `index` started. The
/// wording differs from the mid-generation arm so a client can tell that
/// no render was in flight.
pub(super) fn image_cancel_before_start(
    job_id: &str,
    index: u64,
    total: u64,
    completed: u64,
) -> String {
    format!(
        "job {job_id} cancelled before image {index} of {total} started ({completed} of {total} image(s) generated)"
    )
}

/// 409 body for a cancel that aborted image `index` while it rendered.
pub(super) fn image_cancel_mid_generation(
    job_id: &str,
    index: u64,
    total: u64,
    completed: u64,
) -> String {
    format!(
        "job {job_id} cancelled while generating image {index} of {total} ({completed} of {total} image(s) generated)"
    )
}

/// One PNG generation under `spawn_blocking` (GPU work off the async
/// runtime, like every other GPU route). Returns the encoded container
/// bytes, or why it stopped. `cancel` is THIS image's engine-stop flag and
/// `token` the job's cross-image registry token: the cancel endpoint can
/// only reach the token, so this future bridges the two — the moment the
/// token is marked the flag is set, and a pipeline polling the flag stops
/// the running sd.cpp generation through `sd_cancel_generation`. The bridge
/// waits for the worker to return, then re-checks the token so a backend
/// that ignores the flag cannot answer 200 after a cancel.
#[allow(dead_code)] // used by sibling route modules, not by every harness
pub(super) async fn generate_image_bytes(
    pipeline: std::sync::Arc<dyn honkbox_sd_core::SdPipeline>,
    txt2img: honkbox_sd_core::Txt2ImgRequest,
    format: honkbox_sd_core::OutputFormat,
    compression: Option<u8>,
    cancel: Arc<AtomicBool>,
    token: tokio_util::sync::CancellationToken,
) -> Result<Vec<u8>, GenerateFailure> {
    generate_image_pair(pipeline, txt2img, format, compression, cancel, token)
        .await
        .map(|pair| pair.final_bytes)
}

/// Typed byte variant for command stages: keeps named conditioning failures typed.
#[allow(dead_code)]
pub(super) async fn generate_image_bytes_typed(
    pipeline: std::sync::Arc<dyn honkbox_sd_core::SdPipeline>,
    txt2img: honkbox_sd_core::Txt2ImgRequest,
    format: honkbox_sd_core::OutputFormat,
    compression: Option<u8>,
    cancel: Arc<AtomicBool>,
    token: tokio_util::sync::CancellationToken,
) -> Result<Vec<u8>, GenerationFailure> {
    generate_image_pair_typed(
        pipeline,
        txt2img,
        format,
        compression,
        honkbox_sd_core::VaeTiling::vendor_default(),
        cancel,
        token,
    )
    .await
    .map(|pair| pair.final_bytes)
}

/// Untyped helper for `generate_image_bytes`: returns both the requested
/// final and (for lossy JPEG) the lossless PNG master encoded from the same
/// borrowed RGBA8 buffer.
pub(super) async fn generate_image_pair(
    pipeline: std::sync::Arc<dyn honkbox_sd_core::SdPipeline>,
    txt2img: honkbox_sd_core::Txt2ImgRequest,
    format: honkbox_sd_core::OutputFormat,
    compression: Option<u8>,
    cancel: Arc<AtomicBool>,
    token: tokio_util::sync::CancellationToken,
) -> Result<honkbox_sd_core::EncodedImagePair, GenerateFailure> {
    generate_image_pair_typed(
        pipeline,
        txt2img,
        format,
        compression,
        honkbox_sd_core::VaeTiling::vendor_default(),
        cancel,
        token,
    )
    .await
    .map_err(GenerationFailure::into_generate_failure)
}

/// Typed variant for the generation route: a named conditioning refusal must
/// reach the route as 501, not collapse into `GenerateFailure::Failed`.
pub(super) async fn generate_image_pair_typed(
    pipeline: std::sync::Arc<dyn honkbox_sd_core::SdPipeline>,
    txt2img: honkbox_sd_core::Txt2ImgRequest,
    format: honkbox_sd_core::OutputFormat,
    compression: Option<u8>,
    tiling: honkbox_sd_core::VaeTiling,
    cancel: Arc<AtomicBool>,
    token: tokio_util::sync::CancellationToken,
) -> Result<honkbox_sd_core::EncodedImagePair, GenerationFailure> {
    generate_image_pair_inner(
        pipeline,
        txt2img,
        format,
        compression,
        tiling,
        cancel,
        token,
        None,
    )
    .await
}

/// Artifact-mode variant of [`generate_image_pair_typed`].
// Tiling is one more orthogonal render knob; a params struct would churn
// every call site for no behavior change.
#[allow(clippy::too_many_arguments)]
pub(super) async fn generate_image_pair_with_progress_typed(
    pipeline: std::sync::Arc<dyn honkbox_sd_core::SdPipeline>,
    txt2img: honkbox_sd_core::Txt2ImgRequest,
    format: honkbox_sd_core::OutputFormat,
    compression: Option<u8>,
    tiling: honkbox_sd_core::VaeTiling,
    cancel: Arc<AtomicBool>,
    token: tokio_util::sync::CancellationToken,
    job_id: &str,
) -> Result<honkbox_sd_core::EncodedImagePair, GenerationFailure> {
    generate_image_pair_inner(
        pipeline,
        txt2img,
        format,
        compression,
        tiling,
        cancel,
        token,
        Some(job_id.to_owned()),
    )
    .await
}

// Pipeline, request, output, tiling, cancel, token, progress: one seam that
// every images route funnels through; a struct would only rename them.
#[allow(clippy::too_many_arguments)]
async fn generate_image_pair_inner(
    pipeline: std::sync::Arc<dyn honkbox_sd_core::SdPipeline>,
    txt2img: honkbox_sd_core::Txt2ImgRequest,
    format: honkbox_sd_core::OutputFormat,
    compression: Option<u8>,
    tiling: honkbox_sd_core::VaeTiling,
    cancel: Arc<AtomicBool>,
    token: tokio_util::sync::CancellationToken,
    progress_job_id: Option<String>,
) -> Result<honkbox_sd_core::EncodedImagePair, GenerationFailure> {
    let worker_cancel = Arc::clone(&cancel);
    let mut worker = tokio::task::spawn_blocking(move || {
        let to_failure = GenerationFailure::from_sd_error;
        let progress_fn = |step: u32, total: u32| {
            if let Some(job_id) = progress_job_id.as_deref() {
                crate::jobs_registry::global().emit_progress(job_id, step, total);
            }
        };
        // Progress stays optional so a backend with a cancel path but no
        // combined cancel+progress entrypoint can keep cancel (sd-core
        // documents which backends drop which).
        let progress: Option<&(dyn Fn(u32, u32) + Sync)> = progress_job_id
            .is_some()
            .then_some(&progress_fn as &(dyn Fn(u32, u32) + Sync));
        let img = pipeline
            .generate_with_tiling(&txt2img, tiling, &worker_cancel, progress)
            .map_err(to_failure)?;
        let quality = compression.unwrap_or(honkbox_sd_core::DEFAULT_JPEG_QUALITY);
        honkbox_sd_core::encode_image_with_master(&img, format, quality)
            .map_err(|err| GenerationFailure::Failed(err.to_string()))
    });
    let join_failure = |err: tokio::task::JoinError| {
        GenerationFailure::Failed(format!("generation task failed: {err}"))
    };
    // Token → flag bridge: whichever lands first wins; a cancel makes the
    // worker return shortly (engine stop), and its answer — normally
    // `Cancelled` — decides the response.
    let outcome = tokio::select! {
        outcome = &mut worker => outcome.map_err(join_failure)?,
        () = token.cancelled() => {
            cancel.store(true, Ordering::Release);
            (&mut worker).await.map_err(join_failure)?
        }
    };
    // A backend that ignores the flag can still return Ok after the token
    // was marked. The token is the authority: never hand back a full image
    // for a cancelled request.
    if token.is_cancelled() {
        return Err(GenerationFailure::Cancelled);
    }
    outcome
}

/// Sidecar `scheduler` name for a resolved recipe: the fixed recipe's
/// discrete schedule keeps the historical `normal` recording name;
/// explicit requests record the sd.cpp wire spelling.
pub(super) fn image_scheduler_name(scheduler: honkbox_sd_core::Scheduler) -> String {
    if scheduler == honkbox_sd_core::Scheduler::Discrete {
        honkbox_sd_core::SCHEDULER.to_string()
    } else {
        scheduler.name().to_string()
    }
}

/// `POST /v1/images/generations` (REQ-10): the `OpenAI` image-generation
/// shape over the startup-configured `SdPipeline`. SD pipelines are
/// startup-static (no swap manager), so a request `model` is validated and
/// recorded (bundle sidecar) but the pipeline stays the one built at
/// startup — with the stub backend any slug is honest; with `sd-cpp` the
/// checkpoint is the `--sd-model` one.
///
/// `output_format` selects the container for the returned bytes (`png`
/// default, `jpeg`, `webp` lossless; unknown names are a 400 naming it) and
/// the bundle sidecar/extension agree with it. `output_compression` is the
/// JPEG quality `[0, 100]`; non-numeric/out-of-range values are a named 400,
/// and the knob is ignored (as documented) for lossless PNG/WebP.
///
/// Each image in the request is generated under the GPU lease
/// (`spawn_blocking`, like every other GPU route) and written to the
/// existing job bundle store (`<data_dir>/jobs/`), so CLI GC and
/// recordkeeping cover HTTP generations too. Errors are `OpenAI`
/// envelopes: 400 bad `size`/`response_format`/`output_format`/
/// `output_compression`/recipe params (unknown
/// recipe/sampler/scheduler name, `cfg_scale` outside [1.0, 30.0], `steps`
/// outside [1, 100], invalid `hires_fix` scale/target/denoise, `LoRA` slug
/// / strength / count violations), 404 unknown model, 429 busy, 500
/// backend failure. `n` clamps to `[1, 4]` (warn, never reject).
/// Per-request `loras` resolve against `ModelKind::Lora` catalog entries;
/// their license notes surface as response `warnings` (weights are never
/// bundled; ReviewedLicense-AGPL §2b/§2c). `recipe` selects a curated
/// sampler/scheduler/cfg/steps bundle (per-field overrides win, then
/// server defaults); `hires_fix` runs the vendor-native second-pass
/// upscale and is recorded in the bundle sidecar. A valid `controlnet` +
/// `control_image` pair (plus optional `controlnet_strength`) is applied by
/// the sd-cpp pipeline — the weights load with the model context and the
/// conditioning image steers the render — while backends without a
/// `ControlNet` branch get the named 501 instead.
// Route handlers read long but stay linear: parse → validate → resolve →
// generate → bundle. `completions_stream` carries the same allow.
#[allow(clippy::too_many_lines)]
#[utoipa::path(
    post,
    path = "/v1/images/generations",
    request_body = ImagesGenerationRequest,
    responses(
        (status = 200, description = "Generated images (base64-encoded bytes in the requested output_format)", body = ImagesGenerationResponse),
        (status = 400, description = "Bad size, response_format, output_format, output_compression, recipe, sampler, scheduler, cfg_scale, steps, hires_fix, loras, or controlnet params (pair, image, or slug)", body = OpenAiError),
        (status = 404, description = "Unknown model", body = OpenAiError),
        (status = 429, description = "GPU slot busy", body = OpenAiError),
        (status = 500, description = "Generation failed", body = OpenAiError),
        (status = 501, description = "Valid conditioning accepted but not applicable by the sd pipeline (controlnet_unsupported or conditioning_unsupported)", body = OpenAiError)
    )
)]
pub(crate) async fn post_images_generations(
    config: &AppConfig,
    headers: &HeaderMap,
    mut req: ImagesGenerationRequest,
) -> Response {
    // Placement grammar is a pre-admission gate: a refused placement is a
    // 409 with no lease and no job.
    let placement = match super::placement_grammar::parse_request(headers, config.sd.backend_id()) {
        Ok(placement) => placement,
        Err((status, message, code)) => {
            return super::openai_error_response(status, message, Some(code));
        }
    };
    // H1: the preset id is a routing header; prompt text stays in the body.
    // Composition runs before validation so a preset's text is validated by
    // the same rules as caller-supplied text.
    if let Err(response) = super::presets::apply_preset(
        config,
        headers
            .get("X-Honkbox-Preset")
            .map(|value| value.to_str().unwrap_or_default()),
        &mut req,
    ) {
        return response;
    }
    let (width, height, n, recipe, mut hires, format, compression, delivery) =
        match validate_images_request(
            &req,
            headers
                .get("X-Honkbox-Delivery")
                .map(|value| value.to_str().unwrap_or_default()),
        ) {
            Ok(valid) => valid,
            Err((message, code)) => {
                if code == "minors_facing_prompt_refused" {
                    return super::safety::minors_refusal(config, &req.prompt);
                }
                return super::openai_error_response(StatusCode::BAD_REQUEST, message, Some(code));
            }
        };
    // Batch is additive: one count field, one job, one lease. A named 400
    // keeps it from silently overriding the clamp-only `n`.
    let batch = match validate_batch(req.batch, req.n) {
        Ok(batch) => batch,
        Err((message, code)) => {
            return super::openai_error_response(StatusCode::BAD_REQUEST, message, Some(code));
        }
    };
    let batch_size = batch.unwrap_or(n);
    if let Some(response) = reject_unhonored_conditioning(
        config.sd.backend_id(),
        req.loras.as_ref().is_some_and(|loras| !loras.is_empty()),
        req.hires_fix.is_some(),
        false,
    ) {
        return response;
    }
    let catalog = config.catalog_snapshot();
    let cache = (matches!(delivery, DeliveryMode::Inline) && req.grid_axes.is_none())
        .then(|| scoped_generation_cache(config));
    let backend_id = config.sd.backend_id();
    // Provenance digests travel with the cache key: a refresh of the verified
    // checkpoint bytes, the caller-supplied ash tokenizer assets, or any LoRA
    // adapter must never replay a response rendered with different inputs.
    // An unknown required identity bypasses lookup AND insert; no stable
    // `"none"` sentinel. Bundle provenance keeps the sidecar digest contract
    // (`artifact_sha256`, `None` for locally placed weights).
    let tokenizer_digest = (backend_id == "ash-sd")
        .then(ash_tokenizer_digest)
        .flatten();
    let model_hint = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .or(config.sd_model.as_deref())
        .unwrap_or("");
    let model_entry =
        resolve_sd_model(model_hint, &catalog).and_then(|slug| resolve_model_entry(slug, &catalog));
    let entry_path = model_entry.map(|entry| std::path::PathBuf::from(&entry.path));
    let model_identity = model_entry.map_or_else(
        || config.sd_model.as_deref().unwrap_or("").to_owned(),
        |entry| canonical_hash(&serde_json::to_value(entry).unwrap_or(serde_json::Value::Null)),
    );
    let model_sha256 = entry_path
        .as_deref()
        .and_then(crate::downloads::artifact_sha256);
    // Additive canonical provenance for the bundle sidecar: the catalog
    // model entry verdict, projected without the volatile probed_at and
    // download_id fields. None (locally-placed user_supplied weights, stub
    // runs) records nothing, so the sidecar key set is unchanged
    // (TASK-model-provenance-contract).
    let model_provenance = model_entry
        .as_ref()
        .and_then(|entry| entry.provenance.as_ref())
        .map(crate::routes::provenance::canonical_projection);
    // The stub identity reads no file: no digest is resolved for the stub
    // backend, even when a catalog entry has a path.
    let digest_needed = cache.is_some() && backend_id != "stub";
    let verified = match (digest_needed, entry_path.as_deref()) {
        (true, Some(path)) => {
            let path = path.to_path_buf();
            Some(
                tokio::task::spawn_blocking(move || SD_CHECKPOINT_MEMO.verified(&path))
                    .await
                    .unwrap_or_else(|err| {
                        Err(crate::downloads::ArtifactDigestError::Io(err.to_string()))
                    }),
            )
        }
        (true, None) | (false, _) => None,
    };
    let checkpoint_identity = cache
        .as_ref()
        .map(|_| startup_checkpoint_identity(backend_id, tokenizer_digest.as_deref(), verified));
    // Resolve LoRAs before lookup so their verified adapter digests are part
    // of the key — slug/strength alone cannot detect a same-size swap.
    let checkpoint_base = req
        .model
        .as_deref()
        .and_then(|model| resolve_sd_model(model, &catalog))
        .or(config.sd_model.as_deref())
        .and_then(|slug| base_model_of(slug, &catalog));
    let (pipeline_loras, lora_records, lora_warnings) = match resolve_loras(
        req.loras.as_deref().unwrap_or_default(),
        &catalog,
        checkpoint_base,
    ) {
        Ok(resolved) => resolved,
        Err((message, code)) => {
            let status = if code == honkbox_registry::artifact_meta::PUBLISHER_DIGEST_MISMATCH {
                StatusCode::CONFLICT
            } else if code.starts_with("model_license_") || code.starts_with("model_provenance_") {
                StatusCode::PRECONDITION_FAILED
            } else {
                StatusCode::BAD_REQUEST
            };
            return super::openai_error_response(status, message, Some(code));
        }
    };
    let lora_digests = if digest_needed {
        let mut digests = Vec::with_capacity(pipeline_loras.len());
        let mut known = true;
        for lora in &pipeline_loras {
            let path = lora.path.clone();
            if let Ok(Ok(digest)) =
                tokio::task::spawn_blocking(move || SD_CHECKPOINT_MEMO.verified(&path)).await
            {
                digests.push(digest);
            } else {
                known = false;
                break;
            }
        }
        known.then(|| digests.join(":"))
    } else {
        // Stub (or artifact delivery): no adapter bytes affect the render;
        // the request hash still carries every LoRA slug and strength.
        Some(String::new())
    };
    let cache_key = match (checkpoint_identity.as_ref(), lora_digests.as_deref()) {
        (Some(StartupCheckpointIdentity::Verified(identity)), Some(loras)) => {
            CacheKey::Identified(generation_cache_key(
                backend_id,
                &model_identity,
                &req,
                &identity.key(),
                tokenizer_digest.as_deref().unwrap_or(""),
                loras,
            ))
        }
        (Some(StartupCheckpointIdentity::Stub), Some(loras)) => CacheKey::Identified(
            generation_cache_key(backend_id, &model_identity, &req, "stub", "", loras),
        ),
        (Some(StartupCheckpointIdentity::Unverifiable), _) | (_, None) => {
            tracing::debug!("inline image cache bypassed: required identity unverifiable");
            CacheKey::Unknown
        }
        (None, _) => CacheKey::Unknown,
    };
    if let Some(cache) = cache.as_ref()
        && let Some(hit) = cache.cache.get_identified(&cache_key)
    {
        return json_response((*hit).clone());
    }
    // ControlNet (honkbox extension): slug + conditioning image are
    // validated here; a fully valid pair rides the generation request when
    // the configured pipeline can apply it, and pipelines that cannot are
    // answered with the honest 501 ([`resolve_controlnet`]) — never a
    // silent ignore that would render something else than what was asked
    // for.
    let (controlnet, controlnet_refusal) = resolve_controlnet(&req, &catalog, config.sd.as_ref());
    if let Some(response) = controlnet_refusal {
        return response;
    }
    // Hires upscaler slug: resolved here (outside the pure validator);
    // the resolved weight path rides the HiresFix into the sd-core seam
    // and the sidecar names it.
    let (upscaler_path, upscaler_license_slug, upscaler_refusal) =
        resolve_upscaler(&req, &catalog, config.sd.as_ref());
    if let Some(response) = upscaler_refusal {
        return response;
    }
    // Upscaler license gate (TASK-upscale-license-manifest): the resolved
    // catalog slug rides the same opt-in policy as the base model below.
    // The two landed ESRGAN rows resolve to BSD-3-Clause records; an
    // unlisted local file falls back to the gate's never-refused local-only
    // record.
    if let Some(slug) = upscaler_license_slug
        && let Err(refusal) =
            crate::catalog::license_gate::gate(slug, &catalog, crate::config::licenses())
    {
        return super::openai_error_response(
            LicenseRefusal::status(),
            refusal.message(),
            Some(refusal.code()),
        );
    }
    if let Some(fix) = hires.as_mut() {
        fix.upscaler_model = upscaler_path;
    }
    // Optional split-component files (vae/clip slugs): kind-agnostic,
    // license-gated, answered before the GPU slot — an unknown slug is a
    // 404 naming it, and a pipeline without a split-component branch gets
    // the named 501. No engine starts on any of these paths.
    let (vae_path, clip_path) = match resolve_vae_clip(
        req.vae.as_deref(),
        req.clip.as_deref(),
        &catalog,
        config.sd.as_ref(),
    ) {
        Ok(paths) => paths,
        Err((status, message, code)) => {
            return super::openai_error_response(status, message, Some(code));
        }
    };
    let raw_model = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty());
    // Prepare gate on the RAW model hint: a slug with an in-flight
    // download is refused 503 before resolution, lease or job record
    // (TASK-model-component-prepare-gate).
    if let Some(model) = raw_model
        && let Err((status, message)) =
            super::chat_prep::deps_ready(config, std::slice::from_ref(&model))
    {
        return super::openai_error_response(status, message, Some("deps_downloading"));
    }
    let slug: String = match raw_model {
        Some(model) => match resolve_sd_model(model, &catalog) {
            Some(slug) => slug.to_owned(),
            None => {
                return super::openai_error_response(
                    StatusCode::NOT_FOUND,
                    format!(
                        "unknown model {model:?}: not an SD catalog slug or alias (see GET /v1/models)"
                    ),
                    Some("model_not_found"),
                );
            }
        },
        // Server default: the startup-configured SD pipeline.
        None => config.sd_model.clone().unwrap_or_default(),
    };
    // License gate before GPU admission / bundle writes.
    if let Err(refusal) =
        crate::catalog::license_gate::gate(&slug, &catalog, crate::config::licenses())
    {
        return super::openai_error_response(
            LicenseRefusal::status(),
            refusal.message(),
            Some(refusal.code()),
        );
    }
    let grid_plan = match super::grid_sweep::plan_grid_sweep(
        config,
        &req,
        &catalog,
        &recipe,
        &slug,
        model_sha256.as_deref(),
        width,
        height,
    ) {
        Ok(plan) => plan,
        Err(response) => return response,
    };
    let multi_mode = batch.is_some() || grid_plan.is_some();
    let total_slots = grid_plan
        .as_ref()
        .map_or(batch_size, super::grid_sweep::GridSweepPlan::cell_count);
    let pipeline = Arc::clone(&config.sd);
    // Effective VAE tiling policy: the request's explicit policy or the
    // backend default. Applied by the pipeline and recorded in the bundle
    // annotation, so the render is reproducible from its inputs.
    let vae_tiling = recipe
        .vae_tiling
        .unwrap_or_else(honkbox_sd_core::VaeTiling::vendor_default);
    let prompt = req.prompt;
    let started = Instant::now();
    // NEW-3, engine level: the images job is registry-visible and
    // interruptible — the loop checks the cancel token BETWEEN images, and
    // the running sd.cpp generation itself is aborted mid-flight through
    // `sd_cancel_generation` (a per-image flag bridges the token into the
    // pipeline seam). Admission comes FIRST: a 429 has no registered job,
    // no lifecycle events and no X-Job-Id.
    let (lease, job) = match admit_then_register(
        crate::jobs_registry::global(),
        crate::admission::acquire(honkbox_residency::ResourceKind::Sd).await,
        crate::jobs_registry::JobKind::Images,
        Some(slug.clone()),
        true,
    ) {
        Ok(pair) => pair,
        Err((status, message)) => return super::openai_error_response(status, message, None),
    };
    // The placement triple is recorded per job (bundle sidecar annotation).
    let placement_annotation = placement
        .as_ref()
        .map(|admission| super::placement_grammar::annotation(*admission, job.id()));
    // Safety audit trail (TASK-safety-audit-trail): the prompt decision was
    // taken above; it is recorded under the job id now that the job exists.
    let mut policy = crate::jobs::policy_decisions::PolicyDecisionLog::new(job.id().to_owned());
    let _ = super::safety::minors_decision(&mut policy, &prompt);
    let journal_plan = serde_json::json!({
        "kind": "images",
        "model": slug.as_str(),
        "prompt_sha256": crate::job_journal::hash_parts(&[prompt.as_bytes()]),
        "size": format!("{width}x{height}"),
        "n": total_slots,
        "seed_base": recipe.seed_base,
        "steps": recipe.steps,
        "sampler": recipe.sampler.name(),
        "scheduler": image_scheduler_name(recipe.scheduler),
        "cfg_scale": recipe.cfg_scale,
        "format": format.name(),
        "backend_id": backend_id,
        "engine_version": honkbox_sd_core::engine_version_for(backend_id),
        "model_sha256": model_sha256.as_deref(),
        "lora_sha256": lora_digests.as_deref(),
        "code_version": env!("CARGO_PKG_VERSION"),
    });
    let (plan_bytes, plan_sha256) = match crate::job_journal::plan_bytes(&journal_plan) {
        Ok(pair) => pair,
        Err(message) => {
            return with_job_id(
                super::openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    message,
                    Some("journal_plan_failed"),
                ),
                job.id(),
            );
        }
    };
    let mut journal = match crate::job_journal::admit(
        config.data_dir.as_deref(),
        job.id(),
        &plan_sha256,
        crate::job_journal::stages::IMAGE,
    ) {
        Ok(journal) => journal,
        Err(err) => {
            tracing::warn!(error = %err, "cannot create image job journal");
            None
        }
    };
    if let Some(journal) = journal.as_mut()
        && let Err(err) = journal
            .start(crate::job_journal::stages::PREPARE)
            .and_then(|()| {
                journal.complete(
                    crate::job_journal::stages::PREPARE,
                    &plan_sha256,
                    &[plan_bytes.as_slice()],
                )
            })
            .and_then(|()| journal.start(crate::job_journal::stages::RENDER))
    {
        tracing::warn!(error = %err, "cannot commit image journal prepare");
    }
    let mut images = Vec::with_capacity(total_slots as usize);
    let mut artifacts: Vec<ImageArtifact> = Vec::with_capacity(total_slots as usize);
    let mut bundle: Option<String> = None;
    let mut render_evidence: Vec<Vec<u8>> = Vec::with_capacity(total_slots as usize);
    let mut bundle_records: Vec<crate::jobs::BundleInputs> = Vec::new();
    let mut bundle_image_bytes: Vec<Vec<u8>> = Vec::new();
    let mut bundle_master_pngs: Vec<Option<Vec<u8>>> = Vec::new();
    let mut bundle_final_artifact_ids: Vec<Option<String>> = Vec::new();
    let mut bundle_master_artifact_ids: Vec<Option<String>> = Vec::new();
    let mut deferred_results: Vec<DeferredBatchResult> = Vec::new();
    let mut grid_cell_extras: Vec<serde_json::Value> = Vec::new();
    let mut success_indices: Vec<u32> = Vec::new();
    let mut batch_failures: Vec<ImageVariantFailure> = Vec::new();
    let backend_id = pipeline.backend_id();
    // Provenance (TASK-determinism-contract): the verified digest sidecar
    // was resolved before cache lookup, so key and sidecar agree; locally
    // placed or unverified weights stay null, never a fabricated hash.
    let engine_version = honkbox_sd_core::engine_version_for(backend_id);
    // The token is the cross-image cancel state; the engine-stop flag is
    // fresh per image (created inside the loop). Reusing one flag would
    // let a cancel of image 1 be inherited by image 2 before it starts.
    let job_token = job.token().clone();
    for i in 0..u64::from(total_slots) {
        // Cooperative cancellation (NEW-3): the token is checked BETWEEN
        // images here — a cancel marked while an earlier image rendered is
        // refused before this one starts — and, through this image's fresh
        // flag, DURING an image: the engine aborts its sampling loop and
        // the worker below answers the same named 409.
        if job.token().is_cancelled() {
            if let Some(journal) = journal.as_mut() {
                journal.cancel();
            }
            return with_job_id(
                super::openai_error_response(
                    StatusCode::CONFLICT,
                    image_cancel_before_start(job.id(), i + 1, u64::from(total_slots), i),
                    Some("job_cancelled"),
                ),
                job.id(),
            );
        }
        // Fresh engine-stop flag for THIS image only; the token above is
        // the state shared across the batch.
        let cancel = new_image_cancel_flag();
        let cell = grid_plan
            .as_ref()
            .and_then(|plan| plan.cells.get(usize::try_from(i).unwrap_or(usize::MAX)));
        let cell_prompt = cell.map_or(prompt.as_str(), |c| c.prompt.as_str());
        let cell_negative = cell.map_or(recipe.negative_prompt.as_ref(), |c| {
            c.negative_prompt.as_ref()
        });
        let cell_sampler = cell.map_or(recipe.sampler, |c| c.sampler);
        let cell_steps = cell.map_or(recipe.steps, |c| c.steps);
        let cell_cfg = cell.map_or(recipe.cfg_scale, |c| c.cfg_scale);
        let cell_slug = cell.map_or(slug.as_str(), |c| c.model_slug.as_str());
        let cell_model_sha256 = cell.map_or(model_sha256.as_ref(), |c| c.model_sha256.as_ref());
        // Per-image seeds keep n>1 outputs distinct while staying
        // deterministic per request (explicit seed base when given).
        let seed = cell.map_or_else(|| recipe.seed_base.wrapping_add(i), |c| c.seed);
        let txt2img = honkbox_sd_core::Txt2ImgRequest {
            seed,
            steps: cell_steps,
            prompt: cell_prompt.to_owned(),
            width,
            height,
            model_slug: cell_slug.to_owned(),
            clip: clip_path.clone(),
            vae: vae_path.clone(),
            sampler: Some(cell_sampler),
            scheduler: Some(recipe.scheduler),
            cfg_scale: Some(cell_cfg),
            negative_prompt: cell_negative.cloned(),
            loras: (!pipeline_loras.is_empty()).then(|| pipeline_loras.clone()),
            init_image: None,
            mask_image: None,
            strength: None,
            hires: hires.clone(),
            control_net: controlnet.as_ref().map(|c| c.weights.clone()),
            control_image: controlnet.as_ref().map(|c| c.image.clone()),
            controlnet_strength: controlnet.as_ref().and_then(|c| c.strength),
            control_type: controlnet.as_ref().and_then(|c| c.control_type),
        };
        let executed_kernel = pipeline.executed_kernel_for(&txt2img).map(str::to_owned);
        let generated = match delivery {
            DeliveryMode::Inline => {
                generate_image_pair_typed(
                    Arc::clone(&pipeline),
                    txt2img,
                    format,
                    compression,
                    vae_tiling,
                    Arc::clone(&cancel),
                    job_token.clone(),
                )
                .await
            }
            DeliveryMode::Artifact => {
                generate_image_pair_with_progress_typed(
                    Arc::clone(&pipeline),
                    txt2img,
                    format,
                    compression,
                    vae_tiling,
                    Arc::clone(&cancel),
                    job_token.clone(),
                    job.id(),
                )
                .await
            }
        };
        let (bytes, master_png) = match generated {
            Ok(pair) => (pair.final_bytes, pair.master_png),
            Err(GenerationFailure::UnsupportedConditioning(field)) => {
                return with_job_id(
                    conditioning_unsupported_response(&field, pipeline.backend_id()),
                    job.id(),
                );
            }
            Err(GenerationFailure::Cancelled) => {
                if let Some(journal) = journal.as_mut() {
                    journal.cancel();
                }
                // The in-flight render was aborted mid-sampling: answer the
                // named 409, honestly counting the interrupted image as NOT
                // generated. A cancel that landed before this image started
                // takes the pre-start branch above instead.
                return with_job_id(
                    super::openai_error_response(
                        StatusCode::CONFLICT,
                        image_cancel_mid_generation(job.id(), i + 1, u64::from(total_slots), i),
                        Some("job_cancelled"),
                    ),
                    job.id(),
                );
            }
            Err(GenerationFailure::Failed(message)) => {
                if multi_mode {
                    batch_failures.push(ImageVariantFailure {
                        index: u32::try_from(i).unwrap_or(u32::MAX),
                        seed,
                        error: message,
                        cell_name: cell.map(|c| c.label.clone()),
                    });
                    continue;
                }
                return super::openai_error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    message,
                    Some("generation_failed"),
                );
            }
        };
        let annotations =
            match super::safety::nsfw_decision(config, &mut policy, &bytes, format.extension()) {
                Ok(annotations) => annotations,
                Err((status, message, code)) => {
                    return with_job_id(
                        super::openai_error_response(status, message, Some(code)),
                        job.id(),
                    );
                }
            };
        let mut bundle_annotations: Vec<_> = annotations
            .iter()
            .map(super::nsfw::bundle_annotation)
            .collect();
        bundle_annotations.extend(placement_annotation.iter().cloned());
        bundle_annotations.push(super::images_recipe::vae_tiling_annotation(vae_tiling));
        let bundle_inputs = crate::jobs::BundleInputs {
            model_slug: cell_slug.to_owned(),
            prompt: cell_prompt.to_owned(),
            seed,
            steps: cell_steps,
            width,
            height,
            format,
            backend_id,
            model_sha256: cell_model_sha256.cloned(),
            engine_version,
            sampler: cell_sampler.name().to_string(),
            executed_kernel,
            scheduler: image_scheduler_name(recipe.scheduler),
            cfg_scale: cell_cfg,
            negative_prompt: cell_negative.cloned(),
            loras: lora_records.clone(),
            strength: None,
            mask_mode: None,
            mask_sha256: None,
            checkpoint_base_model: checkpoint_base.map(str::to_owned),
            recipe: recipe.name.map(str::to_owned),
            hires: hires.as_ref().map(|fix| crate::jobs::HiresRecord {
                upscaler: match &fix.upscaler_model {
                    Some(path) => format!(
                        "esrgan:{}",
                        path.file_name().map_or_else(
                            || path.display().to_string(),
                            |name| name.to_string_lossy().into_owned()
                        )
                    ),
                    None => "latent".to_owned(),
                },
                target: {
                    let (tw, th) = honkbox_sd_core::hires_target((width, height), fix);
                    format!("{tw}x{th}")
                },
                scale: fix.scale,
                denoising_strength: fix.denoising_strength,
                video: None,
            }),
            annotations: bundle_annotations,
            provenance: model_provenance.clone(),
        };
        let mut record = crate::jobs::image_metadata::generation_record(&bundle_inputs);
        let cell_extra = cell.map(super::grid_sweep::cell_metadata);
        if let Some(extra) = cell_extra.as_ref() {
            record["grid_cell"] = extra.clone();
        }
        let bytes = match crate::jobs::image_metadata::embed_record(&bytes, format, &record) {
            Ok(bytes) => bytes,
            Err(message) => {
                return with_job_id(
                    super::openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        message,
                        Some("metadata_write_failed"),
                    ),
                    job.id(),
                );
            }
        };
        if multi_mode {
            success_indices.push(u32::try_from(i).unwrap_or(u32::MAX));
            bundle_records.push(bundle_inputs.clone());
            bundle_image_bytes.push(bytes.clone());
            bundle_final_artifact_ids.push(None);
            bundle_master_artifact_ids.push(None);
            if let Some(extra) = cell_extra {
                grid_cell_extras.push(extra);
            }
        }
        if journal.is_some() {
            render_evidence.push(bytes.clone());
        }
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        match delivery {
            DeliveryMode::Inline => {
                // Batch writes ONE bundle after the loop; a plain request
                // keeps its historical best-effort per-image bundle.
                if !multi_mode {
                    let media = crate::jobs::BundleMediaMeta {
                        master_png: master_png.as_deref(),
                        jpeg_quality: compression,
                        ..crate::jobs::BundleMediaMeta::default()
                    };
                    write_generation_bundle_with_media(
                        config,
                        &bundle_inputs,
                        &bytes,
                        elapsed_ms,
                        &media,
                        &mut policy,
                    );
                }
            }
            DeliveryMode::Artifact => {
                if config.data_dir.is_none() {
                    return with_job_id(
                        super::openai_error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "artifact delivery requires a configured data dir".to_owned(),
                            Some("bundle_write_failed"),
                        ),
                        job.id(),
                    );
                }
                let info = match config.artifacts.put_bytes(&bytes, format.mime()) {
                    Ok(info) => info,
                    Err(err) => {
                        return with_job_id(
                            super::openai_error_response(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                format!("artifact store failed: {err}"),
                                Some("artifact_store_failed"),
                            ),
                            job.id(),
                        );
                    }
                };
                let master_info = match master_png.as_deref() {
                    Some(png) => match config.artifacts.put_bytes(png, "image/png") {
                        Ok(master_info) => Some(master_info),
                        Err(err) => {
                            return with_job_id(
                                super::openai_error_response(
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    format!("artifact store failed: {err}"),
                                    Some("artifact_store_failed"),
                                ),
                                job.id(),
                            );
                        }
                    },
                    None => None,
                };
                let name = if multi_mode {
                    format!("final_{i:02}.{}", format.extension())
                } else {
                    format!("final_00.{}", format.extension())
                };
                let single_mode = !multi_mode;
                if single_mode {
                    let media = crate::jobs::BundleMediaMeta {
                        master_png: master_png.as_deref(),
                        final_artifact_id: Some(info.id.as_str()),
                        master_artifact_id: master_info.as_ref().map(|m| m.id.as_str()),
                        jpeg_quality: compression,
                        init_image_sha256: None,
                    };
                    let dir = match write_generation_bundle_strict_with_media(
                        config,
                        &bundle_inputs,
                        &bytes,
                        elapsed_ms,
                        &media,
                        &mut policy,
                    ) {
                        Ok(dir) => dir,
                        Err(message) => {
                            return with_job_id(
                                super::openai_error_response(
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    message,
                                    Some("bundle_write_failed"),
                                ),
                                job.id(),
                            );
                        }
                    };
                    // One bundle dir per image; `bundle` names the first so the
                    // field is a single stable handle for the request.
                    if bundle.is_none() {
                        bundle = Some(dir);
                    }
                    crate::jobs_registry::global().emit_result(
                        job.id(),
                        &info.id,
                        &info.sha256,
                        info.size_bytes,
                        crate::jobs_registry::ArtifactFrameMeta {
                            name: &name,
                            kind: "image",
                            index: u32::try_from(i).unwrap_or(u32::MAX),
                            primary: i == 0,
                        },
                    );
                } else {
                    if let Some(last) = bundle_final_artifact_ids.last_mut() {
                        *last = Some(info.id.clone());
                    }
                    if let Some(last) = bundle_master_artifact_ids.last_mut() {
                        *last = master_info.as_ref().map(|m| m.id.clone());
                    }
                    deferred_results.push(DeferredBatchResult {
                        id: info.id.clone(),
                        sha256: info.sha256.clone(),
                        size_bytes: info.size_bytes,
                        name,
                        index: u32::try_from(i).unwrap_or(u32::MAX),
                        primary: i == 0,
                    });
                }
                if !annotations.is_empty() {
                    crate::jobs_registry::global().emit_annotations(job.id(), annotations.clone());
                }
                artifacts.push(ImageArtifact {
                    artifact_id: info.id,
                    content_type: info.content_type,
                    size_bytes: info.size_bytes,
                    job_id: job.id().to_owned(),
                });
            }
        }
        if delivery == DeliveryMode::Inline {
            images.push(ImageB64 {
                b64_json: base64::engine::general_purpose::STANDARD.encode(&bytes),
            });
        }
        if multi_mode {
            bundle_master_pngs.push(master_png);
        }
    }
    // One batch = one bundle: every rendered variant, its sidecars and one
    // bounded contact sheet. Failed slots stay blank in the sheet and are
    // named in the response, so no variant disappears silently.
    if multi_mode && !bundle_records.is_empty() {
        let count = total_slots;
        let slots: Vec<(u32, &[u8])> = success_indices
            .iter()
            .zip(&bundle_image_bytes)
            .map(|(index, bytes)| (*index, bytes.as_slice()))
            .collect();
        let sheet_png = match contact_sheet_png(&slots, count) {
            Ok(sheet) => sheet,
            Err(message) => {
                return with_job_id(
                    super::openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        message,
                        Some("contact_sheet_failed"),
                    ),
                    job.id(),
                );
            }
        };
        let succeeded_artifacts: std::collections::BTreeMap<u32, String> = success_indices
            .iter()
            .zip(&bundle_records)
            .map(|(index, input)| {
                (
                    *index,
                    format!("final_{index:02}.{}", input.format.extension()),
                )
            })
            .collect();
        let grid_sheet_meta = grid_plan.as_ref().map(|plan| {
            super::grid_sweep::sheet_metadata(plan, &succeeded_artifacts, &batch_failures)
        });
        let mut record = crate::jobs::image_metadata::generation_record(&bundle_records[0]);
        record["artifact_role"] = serde_json::json!("contact_sheet");
        record["variant_seeds"] = serde_json::json!(
            bundle_records
                .iter()
                .map(|input| input.seed)
                .collect::<Vec<_>>()
        );
        if let Some(grid_meta) = grid_sheet_meta.as_ref() {
            record["grid_sweep"] = grid_meta.clone();
        }
        let sheet_bytes = match crate::jobs::image_metadata::embed_record(
            &sheet_png,
            honkbox_sd_core::OutputFormat::Png,
            &record,
        ) {
            Ok(bytes) => bytes,
            Err(message) => {
                return with_job_id(
                    super::openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        message,
                        Some("metadata_write_failed"),
                    ),
                    job.id(),
                );
            }
        };
        let sheet_info = if delivery == DeliveryMode::Artifact {
            match config.artifacts.put_bytes(&sheet_bytes, "image/png") {
                Ok(info) => Some(info),
                Err(err) => {
                    return with_job_id(
                        super::openai_error_response(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("artifact store failed: {err}"),
                            Some("artifact_store_failed"),
                        ),
                        job.id(),
                    );
                }
            }
        } else {
            None
        };
        let master_refs: Vec<Option<&[u8]>> =
            bundle_master_pngs.iter().map(Option::as_deref).collect();
        let final_artifact_refs: Vec<Option<&str>> = bundle_final_artifact_ids
            .iter()
            .map(Option::as_deref)
            .collect();
        let master_artifact_refs: Vec<Option<&str>> = bundle_master_artifact_ids
            .iter()
            .map(Option::as_deref)
            .collect();
        let batch_media = crate::jobs::BatchBundleMedia {
            master_pngs: &master_refs,
            final_artifact_ids: &final_artifact_refs,
            master_artifact_ids: &master_artifact_refs,
            sheet_artifact_id: sheet_info.as_ref().map(|info| info.id.as_str()),
            jpeg_quality: compression,
        };
        let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let cell_extras_slice =
            (!grid_cell_extras.is_empty()).then_some(grid_cell_extras.as_slice());
        match write_batch_bundle_strict(
            config,
            &bundle_records,
            &bundle_image_bytes,
            &success_indices,
            &sheet_bytes,
            elapsed_ms,
            cell_extras_slice,
            grid_sheet_meta.as_ref(),
            &batch_media,
            &mut policy,
        ) {
            Ok(dir) => {
                bundle = Some(dir);
                if delivery == DeliveryMode::Artifact {
                    for result in &deferred_results {
                        crate::jobs_registry::global().emit_result(
                            job.id(),
                            &result.id,
                            &result.sha256,
                            result.size_bytes,
                            crate::jobs_registry::ArtifactFrameMeta {
                                name: &result.name,
                                kind: "image",
                                index: result.index,
                                primary: result.primary,
                            },
                        );
                    }
                    if let Some(info) = sheet_info.as_ref() {
                        let name = "contact_sheet.png";
                        crate::jobs_registry::global().emit_result(
                            job.id(),
                            &info.id,
                            &info.sha256,
                            info.size_bytes,
                            crate::jobs_registry::ArtifactFrameMeta {
                                name,
                                kind: "contact_sheet",
                                index: count,
                                primary: false,
                            },
                        );
                        artifacts.push(ImageArtifact {
                            artifact_id: info.id.clone(),
                            content_type: info.content_type.clone(),
                            size_bytes: info.size_bytes,
                            job_id: job.id().to_owned(),
                        });
                    }
                }
            }
            Err(err) if delivery == DeliveryMode::Inline => {
                tracing::warn!(error = %err, "batch bundle write failed for HTTP generation");
            }
            Err(err) => {
                return with_job_id(
                    super::openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        err,
                        Some("bundle_write_failed"),
                    ),
                    job.id(),
                );
            }
        }
    }
    if let Some(journal) = journal.as_mut() {
        let parts: Vec<&[u8]> = render_evidence.iter().map(Vec::as_slice).collect();
        if let Err(err) = journal.succeed(crate::job_journal::stages::RENDER, &parts) {
            tracing::warn!(error = %err, "cannot settle image job journal");
        }
    }
    drop(lease);
    let response = ImagesGenerationResponse {
        created: epoch_secs(),
        data: images,
        warnings: (!lora_warnings.is_empty()).then_some(lora_warnings),
        artifacts: (!artifacts.is_empty()).then_some(artifacts),
        bundle,
        job_id: (delivery == DeliveryMode::Artifact).then(|| job.id().to_owned()),
        batch_failures: multi_mode
            .then(|| (!batch_failures.is_empty()).then_some(batch_failures))
            .flatten(),
    };
    if let (Some(cache), Ok(value)) = (cache.as_ref(), serde_json::to_value(&response)) {
        cache.cache.put_identified(cache_key, value);
    }
    with_job_id(json_response(response), job.id())
}

/// Salvo endpoint: parse once, then render the handler's Salvo response byte-for-byte.
#[salvo::handler]
pub(crate) async fn post_images_generations_endpoint(
    req: &mut Request,
    depot: &mut Depot,
    res: &mut Response,
) {
    let limit = 2 * 1024 * 1024;
    req.set_secure_max_size(limit);
    let config = config(depot);
    let body = match req.parse_json::<ImagesGenerationRequest>().await {
        Ok(body) => body,
        Err(ParseError::PayloadTooLarge) => {
            return respond(res, body_too_large(limit));
        }
        Err(error) => {
            return respond(
                res,
                super::openai_error_response(
                    StatusCode::BAD_REQUEST,
                    format!("invalid generation request: {error}"),
                    None,
                ),
            );
        }
    };
    respond(
        res,
        post_images_generations(&config, req.headers(), body).await,
    );
}

#[cfg(test)]
#[path = "images_generate/tests.rs"]
mod tests;
