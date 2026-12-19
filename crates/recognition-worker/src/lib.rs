//! Sync recognition pipelines (barcode/QR decode, optional OCR engines,
//! optional gated face detection, `tag` classification spike).
//!
//! CPU-only, tokio-free, std (+ `serde` for the wire DTOs). `barcode`
//! (default) pulls in `rxing`; non-default features add pure-Rust
//! `ocrs`/`rten` OCR, PP-OCR ONNX (`ocr-onnx`) and `MobileNet` tagging (`tag`).
//! Stubs keep builds without a compiled backend honest.

use std::fmt;

#[cfg(feature = "barcode")]
mod barcode;

#[cfg(feature = "barcode")]
pub use barcode::{BarcodeRecognition, RXING_BACKEND_ID, RXING_VERSION};

#[cfg(feature = "ocr-ocrs")]
mod ocr;
#[cfg(feature = "ocr-ocrs")]
pub use ocr::{OCRS_BACKEND_ID, OCRS_VERSION, OcrRecognition, RTEN_VERSION};

#[cfg(feature = "face")]
mod face;
#[cfg(feature = "face")]
pub use face::{FACE_BACKEND_ID, FACE_ORT_VERSION, FaceDetection};

#[cfg(feature = "ocr-onnx")]
mod ocr_onnx;
#[cfg(feature = "ocr-onnx")]
mod sha256;
#[cfg(feature = "ocr-onnx")]
pub use ocr_onnx::{
    OCR_ONNX_BACKEND_ID, OCR_ONNX_CACHE_ENGINE, OCR_ONNX_ORT_VERSION, OcrOnnxRecognition,
};

#[cfg(feature = "tag")]
mod tag;
#[cfg(feature = "tag")]
pub use tag::{TAG_BACKEND_ID, TAG_ORT_VERSION, TagRecognition};

/// `true` when THIS build compiles the ocrs/rten OCR backend (`ocr-ocrs`
/// feature). The capability block and the route both key on the backend's
/// runtime `serves(Ocr)`; this probe names the compiled surface only.
pub const OCR_COMPILED: bool = cfg!(feature = "ocr-ocrs");

/// `true` when THIS build compiles the rxing barcode backend (`barcode`
/// feature) — the same compile probe the capability advertisement reports
/// as `features.recognition.barcode`, so the document cannot drift from
/// the binary (`VAD_COMPILED` pattern).
pub const BARCODE_COMPILED: bool = cfg!(feature = "barcode");

/// `true` when THIS build compiles the gated face detector (`face` feature).
/// The capability block and the route key on the backend runtime
/// `serves(Face)` plus the operator opt-in; this probe names the compiled
/// surface only.
pub const FACE_COMPILED: bool = cfg!(feature = "face");

/// `true` when THIS build compiles the PP-OCR ONNX engine (`ocr-onnx`).
pub const OCR_ONNX_COMPILED: bool = cfg!(feature = "ocr-onnx");

/// `true` when THIS build compiles the tagging spike. The wire route is
/// deliberately not wired until the spike is promoted.
pub const TAG_COMPILED: bool = cfg!(feature = "tag");

/// Which recognition work a request asks for. The vocabulary is closed:
/// kinds without a compiled backend answer the named 501
/// (`recognition_kind_unsupported`) rather than pretending.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecKind {
    /// Barcode/QR decode (symbology + payload + corner bbox).
    Barcode,
    /// Document/scene OCR (text, regions, confidence). Served only by a
    /// build with the `ocr-ocrs` feature AND user-downloaded weights.
    Ocr,
    /// Face/person detection (bbox + landmarks + confidence, no text).
    /// Gated policy surface: served only by a build with the `face` feature
    /// AND loaded weights AND operator opt-in with a consent assertion.
    Face,
    /// Whole-image classification (`tag` feature): top-k labels with scores
    /// and no bboxes. Worker-side vocabulary only — no wire route until the
    /// spike is promoted (TASK-image-tagging-spike).
    Tag,
}

impl RecKind {
    /// Every kind in the wire vocabulary, in stable order.
    pub const ALL: &'static [RecKind] =
        &[RecKind::Barcode, RecKind::Ocr, RecKind::Face, RecKind::Tag];

    /// Stable wire name (matches the `api-types` `RecKind` serde spelling).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            RecKind::Barcode => "barcode",
            RecKind::Ocr => "ocr",
            RecKind::Face => "face",
            RecKind::Tag => "tag",
        }
    }
}

impl fmt::Display for RecKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Worker-internal recognition request (not an API type; the server maps
/// its DTO onto this). `image` is DECODED image-container bytes (PNG/JPEG),
/// never a path or URL — the caller resolves input before this seam.
#[derive(Debug, Clone)]
pub struct RecognizeRequest {
    /// Which recognition work to run.
    pub kind: RecKind,
    /// Image-container bytes (PNG/JPEG/WebP).
    pub image: Vec<u8>,
    /// Language hint (BCP-47); OCR engines use it, barcode decode ignores it.
    pub language: Option<String>,
    /// Free-form mode hint (`text_layer`/`layout_regions`/`full_page`);
    /// barcode decode ignores it.
    pub mode: Option<String>,
    /// Optional engine override (`None` = the configured default backend).
    pub engine: Option<String>,
}

/// One located recognition hit: axis-aligned pixel bbox plus its text.
#[derive(Debug, Clone, PartialEq)]
pub struct RecRegion {
    /// Pixel bbox `[x_min, y_min, x_max, y_max]` in source-image coordinates.
    pub bbox: [f32; 4],
    /// Recognized text for this region (barcode: the full payload).
    pub text: String,
    /// Engine confidence in `0.0..=1.0`; `None` when the engine does not
    /// produce one (rxing does not).
    pub confidence: Option<f32>,
    /// Face landmarks as `[x, y]` source-image points (5-point SCRFD order).
    /// `None` for every non-face kind — additive, barcode/OCR output is
    /// byte-identical.
    pub landmarks: Option<Vec<[f32; 2]>>,
}

/// One page of recognition output. Barcode decode yields exactly one page.
#[derive(Debug, Clone, PartialEq)]
pub struct RecPage {
    /// Full recognized text (regions concatenated in engine order for OCR;
    /// the barcode payload for barcode decode).
    pub text: String,
    /// Located regions; empty when the engine cannot localize (VLM) or
    /// nothing was found.
    pub regions: Vec<RecRegion>,
}

/// Which engine produced a result, and what its output honestly contains.
#[derive(Debug, Clone, PartialEq)]
pub struct RecEngine {
    /// Stable backend id (`"stub-recognition"` | `"rxing"` | ...).
    pub id: &'static str,
    /// Engine/version pin (the DEPENDENCY version this build linked, not a
    /// runtime-reported value); `None` when the backend has no meaningful
    /// version (stub).
    pub version: Option<&'static str>,
    /// `true` only when this engine fills `RecRegion::bbox` with real
    /// coordinates — a client must not treat regions as located otherwise.
    pub bbox_support: bool,
}

/// Recognition result (worker-internal; the server DTO mirrors this shape).
#[derive(Debug, Clone, PartialEq)]
pub struct RecognizeOutput {
    /// The kind that was served.
    pub kind: RecKind,
    /// Producing engine metadata.
    pub engine: RecEngine,
    /// One entry per processed page; `pages: []` is the honest
    /// "nothing recognized" result (never an error) for no-hit inputs.
    pub pages: Vec<RecPage>,
}

/// Errors from [`RecognitionPipeline`] backends (hand-rolled, no thiserror,
/// matching the other workers).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecError {
    /// Valid request for a kind this backend does not serve — the server
    /// maps this to the named 501 `recognition_kind_unsupported`.
    Unsupported {
        /// The refused kind.
        kind: RecKind,
        /// The refusing backend id.
        backend: &'static str,
    },
    /// Malformed request (empty image, undecodable container for a backend
    /// that must decode to run) — the server maps this to a named 400.
    Invalid(String),
    /// The engine ran but failed — the server maps this to a named 500.
    Engine(String),
}

impl fmt::Display for RecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { kind, backend } => {
                write!(
                    f,
                    "backend {backend:?} does not serve kind {:?}",
                    kind.as_str()
                )
            }
            Self::Invalid(e) => write!(f, "invalid recognition input: {e}"),
            Self::Engine(e) => write!(f, "recognition engine failure: {e}"),
        }
    }
}

impl std::error::Error for RecError {}

/// Hard ceiling on one decoded image's edge, in pixels. The backends work at
/// far smaller fixed inputs (640-edge letterboxes, 224 tag blobs), so this
/// bounds only the container decode, not the pipelines.
pub(crate) const IMAGE_MAX_EDGE: u32 = 4096;

/// Hard ceiling on the decode buffer, in bytes (a full 4096×4096 RGB8 fits
/// with headroom). Hostile container headers cannot push the decoder past
/// this allocation.
pub(crate) const IMAGE_MAX_ALLOC_BYTES: u64 = 64 * 1024 * 1024;

/// The one image-container decode behind every recognition backend
/// (barcode/OCR/face/tag): `ImageReader` with hard `Limits` so a hostile
/// header (a PNG claiming 100k×100k) is a named [`RecError::Invalid`] —
/// never an unbounded allocation inside `spawn_blocking`.
pub(crate) fn decode_limited(bytes: &[u8]) -> Result<image::DynamicImage, RecError> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| RecError::Invalid(format!("image container did not decode: {e}")))?;
    // `image::Limits` is `#[non_exhaustive]`: build it from the default
    // and set the caps instead of a struct literal.
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(IMAGE_MAX_EDGE);
    limits.max_image_height = Some(IMAGE_MAX_EDGE);
    limits.max_alloc = Some(IMAGE_MAX_ALLOC_BYTES);
    reader.limits(limits);
    reader.decode().map_err(|e| {
        RecError::Invalid(format!(
            "image container did not decode (or exceeds the \
                 {IMAGE_MAX_EDGE}px/{IMAGE_MAX_ALLOC_BYTES}B decode cap): {e}"
        ))
    })
}

/// Stable cache-engine token for FEAT-ocr-ingest (`sha256(source)` +
/// `ocrs` + model version + language + dpi + mode).
pub const OCR_CACHE_ENGINE: &str = "ocrs";

/// The one canonical OCR cache identity, owned here and built by the server
/// ingest route. No parallel builder exists. The caller owns `source_sha256`;
/// no image data enters the key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OcrCacheKey {
    /// sha256 of the source image bytes, computed by the caller.
    pub source_sha256: String,
    /// Fixed engine token [`OCR_CACHE_ENGINE`] (`"ocrs"`).
    pub engine: &'static str,
    /// Engine/model version pin; `None` means the identity is unknown.
    pub model_version: Option<String>,
    /// BCP-47 language hint, when one was supplied.
    pub language: Option<String>,
    /// Effective render DPI, when one was supplied.
    pub dpi: Option<u32>,
    /// Recognition mode hint (`text_layer`/`layout_regions`/`full_page`).
    pub mode: Option<String>,
}

impl OcrCacheKey {
    /// Unambiguous single-string cache key. Every field is length-prefixed
    /// (`<byte length>:<value>`), so a free-form `language`/`mode` value can
    /// never imitate a field break and two different field tuples always
    /// render different keys. Absent optional fields are empty. The model
    /// identity is tagged (`v` for a known version, `?` when unknown) so no
    /// literal version string can equal an unknown engine identity.
    #[must_use]
    pub fn as_key(&self) -> String {
        let (identity_tag, model_version) = match &self.model_version {
            Some(version) => ("v", version.as_str()),
            None => ("?", ""),
        };
        let identity = format!("{identity_tag}{model_version}");
        let dpi = self.dpi.map_or_else(String::new, |d| d.to_string());
        [
            self.source_sha256.as_str(),
            self.engine,
            identity.as_str(),
            self.language.as_deref().unwrap_or(""),
            dpi.as_str(),
            self.mode.as_deref().unwrap_or(""),
        ]
        .iter()
        .map(|field| format!("{}:{field}", field.len()))
        .collect::<Vec<_>>()
        .join("\u{1f}")
    }

    /// Complete server-side persistent key: release prefix + worker key.
    /// This is the sole entry point used by the OCR ingest route; the old
    /// inline prefix assembly is gone.
    #[must_use]
    pub fn as_persistent_key(&self, server_version: &str) -> String {
        format!("server\0{server_version}\0{}", self.as_key())
    }
}

/// Sync recognition pipeline.
///
/// Backend ids: `"stub-recognition"` | `"rxing"` (`barcode`) |
/// `"ocrs-rten"` (`ocr-ocrs`) | `"paddle-onnx"` (`ocr-onnx`) |
/// `"scrfd-ort"` (`face`) | `"mobilenet-tag"` (`tag`).
pub trait RecognitionPipeline: Send + Sync {
    /// Stable backend id.
    fn backend_id(&self) -> &'static str;
    /// Backend that actually serves `kind`. A kind-dispatching router must
    /// override this; the default is correct for single-kind backends.
    fn backend_id_for(&self, _kind: RecKind) -> &'static str {
        self.backend_id()
    }
    /// The kinds THIS backend can serve — the honesty source for the
    /// capabilities `recognition` block and the route's named 501.
    fn kinds(&self) -> &'static [RecKind];
    /// Whether THIS binary actually serves `kind`. Backends with a
    /// compile-time gate override this; the default trusts `kinds()`.
    /// Capabilities and the route both key on this one predicate.
    fn serves(&self, kind: RecKind) -> bool {
        self.kinds().contains(&kind)
    }
    /// Run one recognition request over one image.
    ///
    /// A successful return with `pages: []` means the engine processed the
    /// input and found nothing; failures come back as [`RecError`].
    fn recognize(&self, req: &RecognizeRequest) -> Result<RecognizeOutput, RecError>;
    /// Best-effort cancel of any in-flight recognition on this pipeline.
    ///
    /// Contract (mirrors `LlmPipeline::cancel`):
    /// - returns promptly (atomics only; no locks the worker holds, no join);
    /// - the in-flight `recognize` call returns its normal error path soon
    ///   after (best effort — stage-1 backends are sub-millisecond and may
    ///   simply finish);
    /// - safe to call from any thread, any number of times.
    fn cancel(&self);
}

/// Always-compiling stub: deterministic canned barcode output for tests and
/// stub builds; every other kind is an honest [`RecError::Unsupported`] so
/// capability advertisement can key on [`RecognitionPipeline::kinds`].
#[derive(Debug, Default)]
pub struct StubRecognition;

/// Deterministic stub payload — stable across versions on purpose (test
/// assertions pin it).
pub const STUB_BARCODE_TEXT: &str = "HONKBOX-STUB-BARCODE";

impl RecognitionPipeline for StubRecognition {
    fn backend_id(&self) -> &'static str {
        "stub-recognition"
    }

    fn kinds(&self) -> &'static [RecKind] {
        &[RecKind::Barcode]
    }

    /// The stub is test scaffolding, never a served backend: in a build that
    /// falls back to it, the route must answer 501 and capabilities must say
    /// `false` even though the wire vocabulary still lists Barcode.
    fn serves(&self, _kind: RecKind) -> bool {
        false
    }

    fn recognize(&self, req: &RecognizeRequest) -> Result<RecognizeOutput, RecError> {
        if req.kind != RecKind::Barcode {
            return Err(RecError::Unsupported {
                kind: req.kind,
                backend: self.backend_id(),
            });
        }
        if req.image.is_empty() {
            return Err(RecError::Invalid("image input is empty".to_owned()));
        }
        Ok(RecognizeOutput {
            kind: RecKind::Barcode,
            engine: RecEngine {
                id: self.backend_id(),
                version: None,
                bbox_support: true,
            },
            pages: vec![RecPage {
                text: STUB_BARCODE_TEXT.to_owned(),
                regions: vec![RecRegion {
                    bbox: [0.0, 0.0, 1.0, 1.0],
                    text: STUB_BARCODE_TEXT.to_owned(),
                    confidence: Some(1.0),
                    landmarks: None,
                }],
            }],
        })
    }

    fn cancel(&self) {}
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
