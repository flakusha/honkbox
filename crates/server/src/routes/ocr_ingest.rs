//! `POST /v1/ocr/ingest`: path-free, cache-keyed, cancellable OCR jobs.
//!
//! Input is one `data:` URI (PDF or image); nothing is ever fetched from a
//! path or URL. The route owns input resolution and admission, then hands
//! the bytes to the shared in-process recognition pipeline. PDF text layers
//! are extracted with `pdf-extract` (MIT), image inputs run `ocrs` CPU OCR.
//! PDF modes that need rasterization answer the named 501
//! `ocr_pdf_raster_unavailable` — this build has no pure-Rust MIT/Apache
//! rasterizer and never substitutes a stub.
//!
//! `ocrs` 0.14 exposes word boxes but no confidence score, so every region
//! carries `confidence: None` and the engine metadata says
//! `confidence_support: false`. Null is honest, never an invented score.
//!
//! `engine: "tesseract"` selects the external engine
//! (`TASK-ocr-tesseract-cli-engine`): a supervised `tesseract` process with
//! word boxes AND confidence, planned and run by `ocr_tesseract`. Its cache
//! key carries the engine version and the traineddata identity; a missing
//! tool is the named 501 `ocr_engine_unavailable` naming `tesseract`.

use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine as _;
use honkbox_api_types::{
    OcrEngineMeta, OcrIngestMode, OcrIngestRequest, OcrJobAccepted, OcrPage, OcrRegion, OcrResult,
};
use honkbox_external_tools::tesseract::CACHE_ENGINE as TESSERACT_CACHE_ENGINE;
use honkbox_recognition_worker::{
    OCR_CACHE_ENGINE, OcrCacheKey, RecKind as WorkerRecKind, RecognitionPipeline,
    RecognizeRequest as WorkerRecognizeRequest,
};
use salvo::http::StatusCode;
use salvo::prelude::Response;
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use super::AppConfig;
use super::audio_multipart::{json_response, openai_error, with_job_id};
use super::audio_upload::status_from;
use super::cache::PersistentCache;
use super::chat_prep::admit_then_register;
use super::ocr_tesseract::{self, TesseractPlan, TesseractReject};

/// Decoded source-byte ceiling. Larger inputs get a named 413 before any
/// extraction begins (the router-wide 64 MiB body cap is a different,
/// transport-level limit).
pub(crate) const OCR_MAX_INPUT_BYTES: usize = 16 * 1024 * 1024;

/// Accepted DPI range. `ocrs` reads native pixels and the PDF text layer
/// needs no rendering, but a bounded explicit value is part of the cache
/// key so a later rasterizer can honor it without a wire-contract change.
const OCR_DPI_RANGE: std::ops::RangeInclusive<u32> = 72..=600;

/// Private persistent result cache: 64 entries, five-minute TTL, 64 MiB.
/// A hit replays the stored result with `cache_hit = true` and takes NO
/// admission lease. The namespace is explicitly server-owned because this
/// route has no authenticated consumer id.
const OCR_CACHE_MAX_ENTRIES: usize = 64;
const OCR_CACHE_TTL: Duration = Duration::from_mins(5);
const OCR_CACHE_MAX_BYTES: u64 = 64 * 1024 * 1024;
/// Namespace v2: the canonical key builder tags model identity, changing the
/// key format. Live v1 entries no longer replay; the five-minute TTL bounds
/// the invalidation window.
pub(crate) const OCR_CACHE_NAMESPACE: &str = "ocr-server-v2";

/// What the data URI carried; PDF text layer and image OCR are distinct
/// execution paths, and only the latter can raster-need modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputKind {
    Pdf,
    Image,
}

/// Engine/model version from D1's dependency pins, never a local copy of a
/// version string. `None` is an unknown identity: the key builder tags it so
/// it cannot collide with a real version. Without the feature the engine
/// cannot serve OCR at all (the `serves(Ocr)` gate answers 501 first).
#[cfg(feature = "ocr-ocrs")]
fn ocr_model_version() -> Option<String> {
    Some(format!(
        "{}+{}",
        honkbox_recognition_worker::OCRS_VERSION,
        honkbox_recognition_worker::RTEN_VERSION
    ))
}

#[cfg(not(feature = "ocr-ocrs"))]
fn ocr_model_version() -> Option<String> {
    None
}

/// Dependency version for an engine meta row. Only the real `ocrs-rten`
/// backend gets D1's version pin; an injected/unknown backend reports none.
fn engine_version(backend: &str) -> Option<String> {
    #[cfg(feature = "ocr-ocrs")]
    {
        (backend == honkbox_recognition_worker::OCRS_BACKEND_ID)
            .then(ocr_model_version)
            .flatten()
    }
    #[cfg(not(feature = "ocr-ocrs"))]
    {
        let _ = backend;
        None
    }
}

/// `POST /v1/ocr/ingest`: admit one OCR job and answer `202` with its id.
/// The result is committed atomically into the job bundle as
/// `ocr_result.json` and replayable from the private persistent cache.
#[allow(clippy::too_many_lines)] // one validation gate per named error code, by design
#[utoipa::path(
    post,
    path = "/v1/ocr/ingest",
    request_body = OcrIngestRequest,
    responses(
        (status = 202, description = "Job accepted; result lands in the job bundle", body = OcrJobAccepted),
        (status = 400, description = "Malformed request, host path/non-data URI, bad base64, unsupported container, unbounded DPI, or a malformed tesseract language list (ocr_tesseract_language_invalid)", body = honkbox_api_types::OpenAiError),
        (status = 413, description = "Decoded input exceeds the OCR byte cap", body = honkbox_api_types::OpenAiError),
        (status = 429, description = "OCR admission slot busy (`ocr_busy`)", body = honkbox_api_types::OpenAiError),
        (status = 501, description = "No OCR weights/backend or a missing tesseract tool (`ocr_engine_unavailable`), an unknown engine name (`ocr_engine_unsupported`), an uninstalled tesseract language (`ocr_tesseract_language_unavailable`), a host without process-group supervision (`ocr_tesseract_host_unsupported`), or PDF raster mode (`ocr_pdf_raster_unavailable`)", body = honkbox_api_types::OpenAiError),
        (status = 503, description = "No data dir for the job bundle (`ocr_storage_unavailable`)", body = honkbox_api_types::OpenAiError)
    )
)]
pub(crate) async fn post_ocr_ingest(
    config: AppConfig,
    body: Result<OcrIngestRequest, String>,
) -> Response {
    let req = match body {
        Ok(req) => req,
        Err(detail) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("invalid OCR ingest request: {detail}"),
                Some("invalid_ocr_ingest_request"),
            );
        }
    };
    // Engine selection precedes every other gate: the name is the primary
    // selector, exactly as on `/v1/recognize`. `tesseract` is a supervised
    // external process (planned by `ocr_tesseract`); any other name must be
    // the in-process OCR backend id of this server or it is a named 501.
    let tesseract = match req.engine.as_deref() {
        None => None,
        Some(ocr_tesseract::ENGINE_NAME) => {
            if !ocr_tesseract::host_supported() {
                return openai_error(
                    StatusCode::NOT_IMPLEMENTED,
                    "tesseract OCR needs a unix host: the process supervisor tears down the process group".to_owned(),
                    Some("ocr_tesseract_host_unsupported"),
                );
            }
            match super::external_tools::tesseract_engine() {
                Ok(engine) => match ocr_tesseract::plan(&engine, req.language.as_deref()) {
                    Ok(plan) => Some(plan),
                    Err(reject) => return tesseract_rejection(reject),
                },
                // The named 501 names the tool and carries the probe reason.
                Err(reason) => {
                    return openai_error(
                        StatusCode::NOT_IMPLEMENTED,
                        format!(
                            "external tool tesseract is unavailable ({reason}); see GET /v1/external-tools"
                        ),
                        Some("ocr_engine_unavailable"),
                    );
                }
            }
        }
        Some(engine) if engine == config.recognition.backend_id_for(WorkerRecKind::Ocr) => None,
        Some(engine) => {
            return openai_error(
                StatusCode::NOT_IMPLEMENTED,
                format!(
                    "OCR engine {engine:?} is not served by this build (backend {:?}, or \"tesseract\")",
                    config.recognition.backend_id_for(WorkerRecKind::Ocr)
                ),
                Some("ocr_engine_unsupported"),
            );
        }
    };
    // One honesty gate for every mode of the in-process backend: no compiled
    // backend / no user weights means no ingest, including the text-layer
    // path. The same `serves(Ocr)` drives `capabilities.recognition.ocr`
    // and `/v1/recognize`.
    if tesseract.is_none() && !config.recognition.serves(WorkerRecKind::Ocr) {
        return openai_error(
            StatusCode::NOT_IMPLEMENTED,
            format!(
                "OCR engine {:?} is unavailable (no backend or weights); see GET /v1/capabilities recognition",
                config.recognition.backend_id_for(WorkerRecKind::Ocr)
            ),
            Some("ocr_engine_unavailable"),
        );
    }
    let (bytes, kind) = match decode_ocr_input(&req.data_uri) {
        Ok(input) => input,
        Err((status, code, message)) => {
            return openai_error(status_from(status.as_u16()), message, Some(code));
        }
    };
    if req.dpi.is_some_and(|dpi| !OCR_DPI_RANGE.contains(&dpi)) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            format!(
                "dpi must be within {}..={}",
                OCR_DPI_RANGE.start(),
                OCR_DPI_RANGE.end()
            ),
            Some("ocr_invalid_dpi"),
        );
    }
    if kind == InputKind::Pdf && req.mode.needs_raster() {
        // Named 501, never a stub: no pure-Rust MIT/Apache rasterizer exists
        // in this build, so pretending to layout/render would be a lie.
        return openai_error(
            StatusCode::NOT_IMPLEMENTED,
            "PDF raster modes are unavailable in this build; use text_layer or replace_text_layer (or send an image)".to_owned(),
            Some("ocr_pdf_raster_unavailable"),
        );
    }
    // One cache identity per engine: the key builder is shared, the engine
    // token and the model identity differ. A `tesseract` job whose
    // traineddata cannot be located has an unknown identity and never
    // touches the cache (a `?`-tagged key could replay another install).
    let cacheable = tesseract
        .as_ref()
        .is_none_or(|plan| plan.identity.is_some());
    let cache_key = OcrCacheKey {
        source_sha256: hex_sha256(&bytes),
        engine: tesseract
            .as_ref()
            .map_or(OCR_CACHE_ENGINE, |_| TESSERACT_CACHE_ENGINE),
        model_version: match &tesseract {
            Some(plan) => plan.cache_model_version(),
            None => ocr_model_version(),
        },
        language: match &tesseract {
            Some(plan) => Some(plan.languages.join("+")),
            None => req.language.clone(),
        },
        dpi: req.dpi,
        mode: Some(req.mode.as_str().to_owned()),
    }
    .as_persistent_key(env!("CARGO_PKG_VERSION"));
    let Some(data_dir) = config.data_dir.clone() else {
        return openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "no data dir: OCR job bundles are disabled".to_owned(),
            Some("ocr_storage_unavailable"),
        );
    };
    // An unknown traineddata identity never reads the cache.
    let cache = if cacheable {
        open_cache(&data_dir)
    } else {
        None
    };
    let cached = cache
        .as_ref()
        .and_then(|cache| match cache.get::<OcrResult>(&cache_key) {
            Ok(result) => result,
            Err(err) => {
                tracing::warn!(kind = "ocr", "persistent cache read missed: {err}");
                None
            }
        });
    let cache_miss = cached.is_none();
    let pipeline = Arc::clone(&config.recognition);
    // Admission first, registration second. A cache hit is a pure replay:
    // it registers a job for observability but takes NO GPU/CPU lease.
    let (lease, guard) = if cached.is_some() {
        (
            None,
            crate::jobs_registry::global().register(crate::jobs_registry::JobKind::Ocr, None, true),
        )
    } else {
        match admit_then_register(
            crate::jobs_registry::global(),
            crate::admission::acquire(honkbox_residency::ResourceKind::Ocr).await,
            crate::jobs_registry::JobKind::Ocr,
            None,
            true,
        ) {
            Ok((lease, guard)) => (Some(lease), guard),
            Err((status, message)) => {
                return openai_error(status_from(status.as_u16()), message, Some("ocr_busy"));
            }
        }
    };
    let job_id = guard.id().to_owned();
    let token = guard.token().clone();
    let mode = req.mode;
    let language = req.language;
    let work_dir = ocr_tesseract::work_dir(&job_id);
    tokio::task::spawn_blocking(move || {
        let _guard = guard;
        let started = Instant::now();
        // The lease lives for the whole job on every path: the replay and
        // in-process paths keep it in scope, the supervised engine holds it
        // until its child is reaped.
        // Only an image page reaches the engine: a PDF text layer is
        // extraction, whatever engine the request named.
        let supervised = tesseract.as_ref().filter(|_| kind == InputKind::Image);
        let (result, successful, log) = match (&cached, supervised) {
            (Some(hit), _) => {
                let _lease = lease;
                let mut replay = hit.clone();
                replay.cache_hit = true;
                (replay, true, None)
            }
            (None, Some(plan)) => {
                let outcome = ocr_tesseract::run(plan, &bytes, &work_dir, &token, lease);
                let result = tesseract_result(plan, mode, &outcome);
                (result, outcome.successful, Some(outcome.log))
            }
            (None, None) => {
                let _lease = lease;
                let (result, successful) =
                    run_job(&bytes, kind, mode, language.as_deref(), &pipeline, &token);
                (result, successful, None)
            }
        };
        if successful
            && !result.cancelled
            && cache_miss
            && let Some(cache) = cache.as_ref()
            && let Err(err) = cache.put(&cache_key, &result)
        {
            tracing::warn!(kind = "ocr", "persistent cache write missed: {err}");
        }
        // The supervised engine stamps its own id; the in-process paths keep
        // the id of the configured pipeline.
        let backend_id = match supervised {
            Some(_) => ocr_tesseract::ENGINE_ID,
            None => pipeline.backend_id(),
        };
        commit(&data_dir, &result, backend_id, log.as_deref(), started);
    });
    with_job_id(
        json_response(
            StatusCode::ACCEPTED,
            &OcrJobAccepted {
                job_id: job_id.clone(),
                status: "queued".to_owned(),
            },
        ),
        &job_id,
    )
}

/// The private persistent result cache, when the data dir can host one.
fn open_cache(data_dir: &std::path::Path) -> Option<PersistentCache> {
    match PersistentCache::try_new(
        data_dir,
        OCR_CACHE_NAMESPACE,
        OCR_CACHE_MAX_ENTRIES,
        OCR_CACHE_MAX_BYTES,
        OCR_CACHE_TTL,
    ) {
        Ok(cache) => Some(cache),
        Err(err) => {
            tracing::warn!(kind = "ocr", "persistent cache unavailable: {err}");
            None
        }
    }
}

/// Map a pre-admission `Tesseract` rejection: a malformed language hint is
/// a 400; a language without installed traineddata is a named 501.
fn tesseract_rejection(reject: TesseractReject) -> Response {
    match reject {
        TesseractReject::InvalidLanguage(reason) => openai_error(
            StatusCode::BAD_REQUEST,
            format!(
                "{reason}; use +-joined Tesseract language codes such as \"eng\" or \"chi_sim+eng\""
            ),
            Some("ocr_tesseract_language_invalid"),
        ),
        TesseractReject::LanguageUnavailable(missing) => openai_error(
            StatusCode::NOT_IMPLEMENTED,
            format!(
                "tesseract traineddata is not installed for language(s) {}; see GET /v1/external-tools/tesseract",
                missing.join("+")
            ),
            Some("ocr_tesseract_language_unavailable"),
        ),
    }
}

/// Map one supervised `Tesseract` outcome onto the job result. The engine
/// reports real boxes AND confidence — the honest opposite of `ocrs` — and
/// carries its failure reason in `engine_note`.
fn tesseract_result(
    plan: &TesseractPlan,
    mode: OcrIngestMode,
    outcome: &ocr_tesseract::RunOutcome,
) -> OcrResult {
    OcrResult {
        engine: OcrEngineMeta {
            id: ocr_tesseract::ENGINE_ID.to_owned(),
            version: Some(plan.version.clone()),
            bbox_support: true,
            confidence_support: true,
        },
        mode,
        page_count: u32::try_from(outcome.pages.len()).unwrap_or(u32::MAX),
        pages: outcome.pages.clone(),
        cache_hit: false,
        cancelled: outcome.cancelled,
        engine_note: outcome.note.clone(),
    }
}

/// Decode the path-free `data:` URI. Only an inline PDF or an image the
/// format registry knows is accepted; no fetch, no filesystem resolution.
fn decode_ocr_input(uri: &str) -> Result<(Vec<u8>, InputKind), (StatusCode, &'static str, String)> {
    let invalid = |message: String| (StatusCode::BAD_REQUEST, "invalid_ocr_input", message);
    let trimmed = uri.trim();
    let Some(rest) = trimmed.strip_prefix("data:") else {
        return Err(invalid(
            "OCR input must be a data URI (`data:application/pdf;base64,…` or an image data URI); paths and remote URLs are never fetched".to_owned(),
        ));
    };
    let Some((header, payload)) = rest.split_once(',') else {
        return Err(invalid(
            "data URI is missing the `,<base64 payload>` part".to_owned(),
        ));
    };
    let Some(mime) = header.strip_suffix(";base64") else {
        return Err(invalid("data URI must declare `;base64`".to_owned()));
    };
    let kind = if mime.eq_ignore_ascii_case("application/pdf") {
        InputKind::Pdf
    } else if crate::formats::image_ops_by_mime(mime).is_some() {
        InputKind::Image
    } else {
        return Err((
            StatusCode::BAD_REQUEST,
            "unsupported_ocr_container",
            format!(
                "unsupported OCR container {mime:?}: expected application/pdf or a supported image type"
            ),
        ));
    };
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(payload.trim()))
        .map_err(|e| invalid(format!("data URI is not valid base64: {e}")))?;
    if bytes.is_empty() {
        return Err(invalid("OCR input payload is empty".to_owned()));
    }
    if bytes.len() > OCR_MAX_INPUT_BYTES {
        return Err((
            StatusCode::PAYLOAD_TOO_LARGE,
            "ocr_input_too_large",
            format!(
                "OCR input is {} bytes; the cap is {OCR_MAX_INPUT_BYTES}",
                bytes.len()
            ),
        ));
    }
    Ok((bytes, kind))
}

/// Lowercase hex sha256 of the source bytes: the first field of
/// [`OcrCacheKey`]. No path, name, or payload enters the cache key.
fn hex_sha256(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// One job's work. `successful` is false only for an engine/extraction
/// failure — a cancelled or empty result is a valid job outcome and must
/// still be committed to the bundle.
fn run_job(
    bytes: &[u8],
    kind: InputKind,
    mode: OcrIngestMode,
    language: Option<&str>,
    pipeline: &Arc<dyn RecognitionPipeline>,
    token: &CancellationToken,
) -> (OcrResult, bool) {
    let (pages, engine, cancelled, successful) = match kind {
        InputKind::Pdf => {
            let engine = OcrEngineMeta {
                id: pipeline.backend_id().to_owned(),
                version: engine_version(pipeline.backend_id()),
                bbox_support: false,
                confidence_support: false,
            };
            match pdf_extract::extract_text_from_mem_by_pages(bytes) {
                Ok(texts) => {
                    let (pages, cancelled) = text_pages(texts, |_index| token.is_cancelled());
                    (pages, engine, cancelled, true)
                }
                Err(_err) => {
                    tracing::warn!(kind = "ocr", "PDF text layer extraction failed");
                    (Vec::new(), engine, token.is_cancelled(), false)
                }
            }
        }
        InputKind::Image => {
            if token.is_cancelled() {
                return (empty_result(pipeline, mode, true), true);
            }
            let request = WorkerRecognizeRequest {
                kind: WorkerRecKind::Ocr,
                image: bytes.to_vec(),
                language: language.map(str::to_owned),
                mode: Some(mode.as_str().to_owned()),
                engine: None,
            };
            match pipeline.recognize(&request) {
                Ok(out) => {
                    let engine = OcrEngineMeta {
                        id: out.engine.id.to_owned(),
                        version: engine_version(out.engine.id),
                        bbox_support: out.engine.bbox_support,
                        confidence_support: false,
                    };
                    let cancelled = token.is_cancelled();
                    let pages = out
                        .pages
                        .into_iter()
                        .enumerate()
                        .map(|(index, page)| OcrPage {
                            index: u32::try_from(index).unwrap_or(u32::MAX),
                            text: page.text,
                            regions: page
                                .regions
                                .into_iter()
                                .map(|region| OcrRegion {
                                    bbox: Some(region.bbox),
                                    text: region.text,
                                    // ocrs 0.14 has no score: never invent one.
                                    confidence: region.confidence,
                                })
                                .collect(),
                        })
                        .collect();
                    (pages, engine, cancelled, true)
                }
                Err(err) => {
                    tracing::warn!(kind = "ocr", "image OCR engine failed: {err}");
                    (
                        Vec::new(),
                        engine_meta(pipeline),
                        token.is_cancelled(),
                        false,
                    )
                }
            }
        }
    };
    (
        OcrResult {
            engine,
            mode,
            page_count: u32::try_from(pages.len()).unwrap_or(u32::MAX),
            pages,
            cache_hit: false,
            cancelled,
            engine_note: None,
        },
        successful,
    )
}

/// Engine metadata before any result exists (error/cancel shortcut).
fn engine_meta(pipeline: &Arc<dyn RecognitionPipeline>) -> OcrEngineMeta {
    OcrEngineMeta {
        id: pipeline.backend_id().to_owned(),
        version: engine_version(pipeline.backend_id()),
        bbox_support: false,
        confidence_support: false,
    }
}

fn empty_result(
    pipeline: &Arc<dyn RecognitionPipeline>,
    mode: OcrIngestMode,
    cancelled: bool,
) -> OcrResult {
    OcrResult {
        engine: engine_meta(pipeline),
        mode,
        page_count: 0,
        pages: Vec::new(),
        cache_hit: false,
        cancelled,
        engine_note: None,
    }
}

/// Deterministic line grouping for a PDF text layer: one region per
/// non-empty line in source order, no boxes and no confidence. The `stop`
/// predicate is checked BEFORE each page, so cancellation halts mid-document
/// and the result reports exactly how many pages were processed.
pub(crate) fn text_pages<F: Fn(usize) -> bool>(
    texts: Vec<String>,
    stop: F,
) -> (Vec<OcrPage>, bool) {
    let mut pages = Vec::with_capacity(texts.len());
    for (index, text) in texts.into_iter().enumerate() {
        if stop(index) {
            return (pages, true);
        }
        let lines: Vec<String> = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .map(str::to_owned)
            .collect();
        let page_text = lines.join("\n");
        pages.push(OcrPage {
            index: u32::try_from(index).unwrap_or(u32::MAX),
            text: page_text,
            regions: lines
                .into_iter()
                .map(|line| OcrRegion {
                    bbox: None,
                    text: line,
                    confidence: None,
                })
                .collect(),
        });
    }
    (pages, false)
}

/// Commit the result and the canonical sidecars. `write_bundle` owns all
/// atomic writes (`<name>.part` + fsync + rename); a supervised engine log
/// is written first — on every outcome — and the OCR payload itself is a
/// separate atomic file in the same job directory.
fn commit(
    data_dir: &std::path::Path,
    result: &OcrResult,
    backend_id: &'static str,
    log: Option<&str>,
    started: Instant,
) {
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let inputs = crate::jobs::BundleInputs {
        model_slug: result.engine.id.clone(),
        prompt: String::new(),
        seed: 0,
        steps: 0,
        width: 0,
        height: 0,
        format: honkbox_sd_core::OutputFormat::Png,
        backend_id,
        model_sha256: None,
        engine_version: None,
        sampler: String::new(),
        executed_kernel: None,
        scheduler: String::new(),
        cfg_scale: 0.0,
        negative_prompt: None,
        loras: Vec::new(),
        strength: None,
        mask_mode: None,
        mask_sha256: None,
        checkpoint_base_model: None,
        recipe: Some(result.mode.as_str().to_owned()),
        hires: None,
        annotations: Vec::new(),
        provenance: None,
    };
    let payload = serde_json::to_vec_pretty(result);
    match crate::jobs::write_bundle(data_dir, &inputs, &[], elapsed_ms) {
        Ok(dir) => {
            if let Some(log) = log
                && let Err(err) =
                    crate::jobs::write_atomic(&dir, ocr_tesseract::LOG_NAME, log.as_bytes())
            {
                tracing::warn!(kind = "ocr", "cannot write the tesseract log: {err}");
            }
            match payload {
                Ok(bytes) => {
                    if crate::jobs::write_atomic(&dir, "ocr_result.json", &bytes).is_err() {
                        tracing::warn!(kind = "ocr", "cannot write OCR result bundle file");
                    }
                }
                Err(err) => tracing::warn!(kind = "ocr", "cannot encode OCR result: {err}"),
            }
        }
        Err(err) => tracing::warn!(kind = "ocr", "cannot write OCR job bundle: {err}"),
    }
}
