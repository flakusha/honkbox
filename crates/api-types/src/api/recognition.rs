//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Deserialize, Serialize, TS, ToSchema};

/// Recognition surface kind (`POST /v1/recognize`, recognition tickets).
/// Snake-case wire names are the worker crate's `RecKind::as_str` spellings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum RecKind {
    /// Barcode/QR decode (symbology + payload + corner-derived bbox).
    Barcode,
    /// Document/scene OCR, served by the in-process `ocrs`/`rten` backend
    /// when weights are present; otherwise a named 501.
    Ocr,
    /// Face/person detection (bbox + landmarks + confidence, no text).
    /// Gated policy surface: served only when the build compiles the
    /// non-default `face` feature, weights are loaded, the operator opted
    /// in, and the request carries a consent assertion; otherwise a named
    /// 501/403, never a silent fallback.
    Face,
}

/// Fixed prompt/sampling profile for the `vlm-mtmd` OCR engine. The wire
/// spelling is part of the contract; clients select what the engine should
/// extract instead of injecting arbitrary prompt text (which never reaches
/// labels or capability ids).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum VlmOcrProfile {
    /// Faithful full-page transcription, including printed text.
    Quality,
    /// Handwriting-focused transcription (the VLM quality-mode fallback).
    Handwriting,
    /// Chart/diagram description instead of verbatim transcription.
    Chart,
}

impl VlmOcrProfile {
    /// Every profile in stable wire order.
    pub const ALL: &'static [VlmOcrProfile] = &[
        VlmOcrProfile::Quality,
        VlmOcrProfile::Handwriting,
        VlmOcrProfile::Chart,
    ];

    /// Stable wire name.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            VlmOcrProfile::Quality => "quality",
            VlmOcrProfile::Handwriting => "handwriting",
            VlmOcrProfile::Chart => "chart",
        }
    }
}

/// One externally discovered engine (TASK-external-tool-registry). Every
/// field is derived from the startup/reload probe; nothing is user-supplied.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ExternalTool {
    /// Stable lowercase tool id (`"blender"` / `"comfyui"`).
    pub id: String,
    /// Version the tool reported; absent when it never reported one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Capabilities the probe actually proved: the tool capabilities plus the
    /// probed add-on (`addon:<id>`) and headless operator (`op:<id>`) ids.
    pub capabilities: Vec<String>,
    /// Probed device names; never credentials or paths.
    pub devices: Vec<String>,
    /// Whether the tool can serve work right now.
    pub available: bool,
    /// Why it cannot serve work; absent when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unavailable: Option<String>,
}

/// Externally discovered engines reported by `GET /v1/external-tools` and
/// the top-level capabilities document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ExternalToolsCapability {
    /// Every known tool, in the registry's stable order, available or not.
    pub tools: Vec<ExternalTool>,
}

/// Recognition capability (`Capabilities::recognition`): probe-driven flags
/// per kind — a `true` here is the same compile probe the route's 501/200
/// behavior keys on, so the document cannot drift from the binary.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct RecognitionFeature {
    /// Barcode/QR decode is compiled and served by `POST /v1/recognize`.
    pub barcode: bool,
    /// OCR availability plus the engines that can actually serve it.
    /// `available` mirrors the route's gate; `engines` is the engine list
    /// (local `ocrs-rten` and/or the `vlm-mtmd` vision path). An empty list
    /// with `available: false` is the honest stub answer.
    pub ocr: OcrRecognitionCapability,
    /// Face/person detection is live: compiled (`face` feature), weights
    /// loaded, operator opt-in set, and a data dir present (local-only).
    /// `true` only when every gate passes — the same predicate the route
    /// 501/403s on, so the document cannot drift from the binary.
    pub face: bool,
}

/// OCR half of [`RecognitionFeature`]. The nested `engines` list is the
/// capability source clients should use before sending an `engine` override;
/// `vlm-mtmd` is present only when a vision-capable model exists.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct OcrRecognitionCapability {
    /// At least one OCR engine can serve `kind=ocr` right now.
    pub available: bool,
    /// Engines in stable order, each carrying its honest `bbox_support`.
    pub engines: Vec<RecognitionEngineMeta>,
}

/// One recognition request over one image (`POST /v1/recognize`).
///
/// Stage 1 is synchronous: barcode-class latency is sub-millisecond.
/// Document ingest is the job-based `POST /v1/ocr/ingest`; this request
/// shape is its already-compatible single-image prefix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct RecognizeRequest {
    /// Which recognition work to run.
    pub kind: RecKind,
    /// One image as a data URI (`data:image/png;base64,…`) — no paths, no
    /// URLs, nothing is ever fetched (no SSRF surface, same policy as
    /// `/v1/image-ops`).
    pub image: String,
    /// Language hint (BCP-47); barcode decode ignores it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Mode hint (`text_layer` | `layout_regions` | `full_page` |
    /// `replace_text_layer`); barcode decode ignores it. Unparsed beyond
    /// presence in stage 1 — the OCR ticket owns the vocabulary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    /// Optional engine override (`"rxing"`, `"vlm-mtmd"`, …); `None` = the
    /// server's default backend for the kind. Unknown engines answer the
    /// named 501 naming the engine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// Prompt profile for the `vlm-mtmd` engine (`quality` by default).
    /// Native OCR engines ignore it; an unknown spelling is a typed 400.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<VlmOcrProfile>,
    /// Per-subject consent assertion, REQUIRED for Face (policy gate 1):
    /// the operator application collected consent out of band and asserts
    /// it here. honkbox never infers consent: None or false on a face
    /// request answers the named 403 before any bytes are decoded. Ignored
    /// by barcode/OCR.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub consent: Option<bool>,
}

/// One located region: axis-aligned pixel bbox + text. `confidence` is
/// absent when the engine produces none (rxing does not).
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct RecognitionRegion {
    /// Pixel bbox `[x_min, y_min, x_max, y_max]` in source-image
    /// coordinates; meaningful only when the engine's `bbox_support` is
    /// `true`.
    pub bbox: [f32; 4],
    /// Recognized text for this region (barcode: the full payload).
    pub text: String,
    /// Engine confidence in `0.0..=1.0`, absent when unknown.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
    /// Face landmarks as `[x, y]` source-image points (5-point SCRFD order),
    /// present only on face detections. Additive: barcode/OCR regions leave
    /// it absent and older clients ignore it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub landmarks: Option<Vec<[f32; 2]>>,
}

/// One page of recognition output; barcode decode yields exactly one.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct RecognitionPage {
    /// Full recognized text.
    pub text: String,
    /// Located regions; empty when the engine cannot localize or nothing
    /// was found.
    pub regions: Vec<RecognitionRegion>,
}

/// Which engine produced a result, and what its output honestly contains.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct RecognitionEngineMeta {
    /// Stable backend id (`"rxing"`, `"stub-recognition"`, …).
    pub id: String,
    /// Engine dependency version this build linked; absent when unknown
    /// (the stub has none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// `true` only when `regions[].bbox` carries real coordinates — a
    /// client must not treat regions as located otherwise (VLM rule).
    pub bbox_support: bool,
    /// Prompt profiles this engine accepts. Empty for local OCR engines;
    /// the three VLM profiles for `vlm-mtmd`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profiles: Vec<VlmOcrProfile>,
    /// Observed end-to-end inference time in milliseconds, when the engine
    /// reports one. `None` for local engines and for capability entries,
    /// where no request has run yet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub millis: Option<u64>,
}

/// Recognition result. `pages: []` is the honest "processed, found
/// nothing" answer — never an error for a valid image.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct RecognizeResult {
    /// The kind that was served.
    pub kind: RecKind,
    /// Producing engine metadata.
    pub engine: RecognitionEngineMeta,
    /// One entry per processed page.
    pub pages: Vec<RecognitionPage>,
}

/// Ingest mode (`POST /v1/ocr/ingest`). The vocabulary is closed; an
/// unknown name is a typed deserialization 400.
///
/// - `text_layer`: extract the existing PDF text layer (no rendering, no
///   OCR engine inference), one region per non-empty text line, no boxes.
/// - `replace_text_layer`: same extraction, for clients that overlay the
///   recovered text onto a broken layer; honkbox never rewrites the PDF.
/// - `layout_regions` / `full_page`: need rasterization. PDF inputs answer
///   the named 501 `ocr_pdf_raster_unavailable` — this pure-Rust build has
///   no MIT/Apache PDF rasterizer. Image inputs run `ocrs` in-process.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum OcrIngestMode {
    /// Extract the existing PDF text layer; no rendering and no OCR.
    TextLayer,
    /// Raster-based layout analysis (image inputs only in this build).
    LayoutRegions,
    /// Whole-page OCR with word boxes (image inputs only in this build).
    FullPage,
    /// Recover text for clients to overlay onto a broken PDF layer.
    ReplaceTextLayer,
}

impl OcrIngestMode {
    /// Stable wire spelling, also used in the cache key and job metadata.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TextLayer => "text_layer",
            Self::LayoutRegions => "layout_regions",
            Self::FullPage => "full_page",
            Self::ReplaceTextLayer => "replace_text_layer",
        }
    }

    /// Whether this mode needs a PDF rasterizer (unavailable in this build).
    #[must_use]
    pub fn needs_raster(self) -> bool {
        matches!(self, Self::LayoutRegions | Self::FullPage)
    }
}

/// Start one OCR ingest job (`POST /v1/ocr/ingest`).
///
/// Input is PATH-FREE by design: a single `data:` URI — either
/// `data:application/pdf;base64,…` or `data:image/<container>;base64,…`.
/// Nothing is fetched from a path, URL or artifact store, so there is no
/// SSRF or host-path surface. The decoded bytes are capped by the server;
/// `dpi` is bounded and recorded in the cache key even when the current
/// backend does not need it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct OcrIngestRequest {
    /// Path-free input: `data:application/pdf;base64,…` or an image data URI.
    pub data_uri: String,
    /// Which extraction/recognition mode to run.
    pub mode: OcrIngestMode,
    /// Language hint for the recognition engine; `None` = the backend
    /// default. The in-process backend takes BCP-47 (default Latin for
    /// `ocrs`); `engine: "tesseract"` takes a `+`-joined list of Tesseract
    /// language codes (`eng`, `chi_sim+eng`; default `eng`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    /// Requested render DPI, bounded by the server; unused by the PDF text
    /// layer and by `ocrs` (which reads native pixels) but part of the key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dpi: Option<u32>,
    /// Engine override: "tesseract" runs the supervised external
    /// `Tesseract` CLI (100+ languages, word boxes and confidence); absent
    /// keeps the in-process `ocrs` backend. An unknown name is the named 501
    /// `ocr_engine_unsupported`; a missing tool is the named 501
    /// `ocr_engine_unavailable` naming `tesseract`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
}

/// One OCR region. A PDF text layer has no boxes, so `bbox` is optional;
/// `confidence` is absent because `ocrs` 0.14 emits no score (never guessed).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
pub struct OcrRegion {
    /// `[x_min, y_min, x_max, y_max]` in page pixels, or `None` when the
    /// source has no geometry (PDF text layer).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<[f32; 4]>,
    /// Recognized text for this region (one text line for a PDF layer).
    pub text: String,
    /// Absent when the engine produces none (`ocrs`, PDF text layer);
    /// `tesseract` reports its per-word score in `0.0..=1.0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

/// One processed page of an OCR ingest result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
pub struct OcrPage {
    /// Zero-based page index in source order.
    pub index: u32,
    /// Full page text (regions joined with `\n`, in deterministic order).
    pub text: String,
    /// Located regions, in reading order; `bbox`/`confidence` may be absent.
    pub regions: Vec<OcrRegion>,
}

/// The engine that produced an [`OcrResult`], with an honest account of
/// what its output contains.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct OcrEngineMeta {
    /// Stable backend id (`"ocrs-rten"` when OCR weights are loaded).
    pub id: String,
    /// Dependency/model version pin, absent when the engine reports none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// Whether region boxes are real coordinates (false for PDF text layer).
    pub bbox_support: bool,
    /// `true` only for an engine that fills `regions[].confidence`
    /// (`tesseract`); false for `ocrs` 0.14 (no per-word confidence API) and
    /// the PDF text layer — a client must not interpret missing scores as
    /// zero or full confidence.
    pub confidence_support: bool,
}

/// Result of one OCR ingest job, also stored in the job bundle as
/// `ocr_result.json`. Replaying an unchanged request sets `cache_hit` and
/// consumes no admission lease.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
pub struct OcrResult {
    /// Producing engine and the honesty flags for its output.
    pub engine: OcrEngineMeta,
    /// Mode that actually ran.
    pub mode: OcrIngestMode,
    /// Number of pages processed before completion or cancellation.
    pub page_count: u32,
    /// Processed pages, in source order.
    pub pages: Vec<OcrPage>,
    /// `true` when a bounded TTL cache replayed a previous identical job.
    pub cache_hit: bool,
    /// `true` when the job's cancel token stopped it between pages.
    pub cancelled: bool,
    /// Why the engine produced no pages (failure, timeout, memory cap);
    /// absent once the pages were processed — including when they held no
    /// text — and on cache replays of clean runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_note: Option<String>,
}

/// `202` acceptance body (`POST /v1/ocr/ingest`). The job id is also sent
/// as `X-Job-Id`, so it can be cancelled through `POST /v1/jobs/{id}/cancel`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct OcrJobAccepted {
    /// Registry id of the accepted job.
    pub job_id: String,
    /// Fixed `"queued"` acceptance state.
    pub status: String,
}
