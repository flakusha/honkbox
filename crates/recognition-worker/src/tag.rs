//! Image-tagging spike: one MobileNet-class ONNX classifier on the
//! workspace-pinned `ort`, behind the non-default `tag` feature. CPU only,
//! no residency lease, no bboxes — whole-image class scores live in
//! `RecRegion.text` / `RecRegion.confidence` with `bbox_support = false`.
//!
//! honkbox bundles neither weights nor labels. Both are operator-supplied;
//! missing/unloadable files leave the engine absent, so `serves(Tag)` is
//! false. There is deliberately NO server route for `RecKind::Tag` in this
//! spike (TASK-image-tagging-spike): promoting the wire surface is a
//! separate decision after latency and license evidence are recorded.

use std::path::Path;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

use image::imageops::FilterType;
use ort::value::Tensor;

use super::{
    RecEngine, RecError, RecKind, RecPage, RecRegion, RecognitionPipeline, RecognizeOutput,
    RecognizeRequest,
};

/// Stable backend id (worker-side only until the spike is promoted).
pub const TAG_BACKEND_ID: &str = "mobilenet-tag";
/// The linked `ort` DEPENDENCY version (shared with VAD/face/OCR).
pub const TAG_ORT_VERSION: &str = "2.0.0-rc.15";

const INPUT_EDGE: u32 = 224;
const DEFAULT_TOP_K: usize = 5;

/// Loaded classifier plus its user-supplied label list.
pub struct TagRecognition {
    session: Option<Mutex<ort::session::Session>>,
    labels: Vec<String>,
    top_k: usize,
    cancelled: AtomicBool,
}

impl std::fmt::Debug for TagRecognition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TagRecognition")
            .field("available", &self.available())
            .field("labels", &self.labels.len())
            .field("top_k", &self.top_k)
            .finish_non_exhaustive()
    }
}

impl TagRecognition {
    /// Build from already-located weights and a newline-delimited label
    /// file. Missing files or label mismatch leave the engine absent.
    #[must_use]
    pub fn new(weights: Option<&Path>, labels: Option<&Path>, top_k: Option<usize>) -> Self {
        let env = ort::init().with_name("honkbox-tag").build().ok();
        let session = weights
            .zip(env.as_ref())
            .and_then(|(weights, env)| {
                if !weights.is_file() {
                    return None;
                }
                ort::session::Session::builder(env)
                    .ok()?
                    .commit_from_file(weights)
                    .ok()
            })
            .map(Mutex::new);
        let labels = labels
            .and_then(|path| std::fs::read_to_string(path).ok())
            .map(|text| {
                text.lines()
                    .map(str::trim)
                    .filter(|line| !line.is_empty())
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        Self {
            session,
            labels,
            top_k: top_k.unwrap_or(DEFAULT_TOP_K),
            cancelled: AtomicBool::new(false),
        }
    }

    /// True only when the classifier and a non-empty label list are live.
    #[must_use]
    pub fn available(&self) -> bool {
        self.session.is_some() && !self.labels.is_empty()
    }

    fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

/// Stable softmax + descending top-k with index tie-break. A malformed
/// output (length mismatch or non-finite scores) returns nothing rather
/// than inventing tags.
fn top_k_scores(logits: &[f32], labels: &[String], top_k: usize) -> Vec<(usize, f32)> {
    if labels.is_empty() || logits.len() != labels.len() {
        return Vec::new();
    }
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exponentials = logits
        .iter()
        .map(|&value| (value - maximum).exp())
        .collect::<Vec<_>>();
    let total: f32 = exponentials.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Vec::new();
    }
    let mut scored = exponentials
        .iter()
        .enumerate()
        .map(|(index, &value)| (index, value / total))
        .collect::<Vec<_>>();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scored.truncate(top_k.clamp(1, labels.len()));
    scored
}

/// Resize into the MobileNet CHW blob with the same `(x - 0.5) / 0.5`
/// convention the other CPU ONNX backends use.
fn rgb_blob(rgb: &image::RgbImage) -> Vec<f32> {
    let resized = image::imageops::resize(rgb, INPUT_EDGE, INPUT_EDGE, FilterType::Triangle);
    let mut blob = Vec::with_capacity(3 * INPUT_EDGE as usize * INPUT_EDGE as usize);
    for c in 0..3 {
        for y in 0..INPUT_EDGE {
            for x in 0..INPUT_EDGE {
                let pixel = resized.get_pixel(x, y);
                blob.push((f32::from(pixel.0[c]) / 255.0 - 0.5) / 0.5);
            }
        }
    }
    blob
}

impl RecognitionPipeline for TagRecognition {
    fn backend_id(&self) -> &'static str {
        TAG_BACKEND_ID
    }

    fn kinds(&self) -> &'static [RecKind] {
        &[RecKind::Tag]
    }

    fn serves(&self, kind: RecKind) -> bool {
        kind == RecKind::Tag && self.available()
    }

    fn recognize(&self, req: &RecognizeRequest) -> Result<RecognizeOutput, RecError> {
        if req.kind != RecKind::Tag || !self.available() {
            return Err(RecError::Unsupported {
                kind: req.kind,
                backend: self.backend_id(),
            });
        }
        if req.image.is_empty() {
            return Err(RecError::Invalid("image input is empty".to_owned()));
        }
        self.cancelled.store(false, Ordering::Relaxed);
        let rgb = image::load_from_memory(&req.image)
            .map_err(|e| RecError::Invalid(format!("undecodable image: {e}")))?
            .to_rgb8();
        if rgb.width() == 0 || rgb.height() == 0 {
            return Err(RecError::Invalid(
                "decoded image has zero dimensions".to_owned(),
            ));
        }
        let input = Tensor::from_array((
            [1usize, 3, INPUT_EDGE as usize, INPUT_EDGE as usize],
            rgb_blob(&rgb).into_boxed_slice(),
        ))
        .map_err(|e| RecError::Engine(format!("tag input tensor: {e}")))?
        .into_dyn();
        let output = {
            let mut session = self
                .session
                .as_ref()
                .ok_or(RecError::Unsupported {
                    kind: RecKind::Tag,
                    backend: self.backend_id(),
                })?
                .lock()
                .map_err(|e| RecError::Engine(format!("tag session poisoned: {e}")))?;
            session
                .run(ort::inputs!["input" => input])
                .map_err(|e| RecError::Engine(format!("tag inference: {e}")))?
        };
        if self.cancelled() {
            return Err(RecError::Engine("cancelled".to_owned()));
        }
        let value = output
            .get("output")
            .or_else(|| output.get("outputs"))
            .ok_or_else(|| RecError::Engine("tag model has no `output` tensor".to_owned()))?;
        let (_, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| RecError::Engine(format!("tag output: {e}")))?;
        let scored = top_k_scores(data, &self.labels, self.top_k);
        let regions = scored
            .into_iter()
            .filter_map(|(index, score)| {
                self.labels.get(index).map(|label| RecRegion {
                    // Whole-image labels have no geometry; never fake a box.
                    bbox: [0.0; 4],
                    text: label.clone(),
                    confidence: Some(score),
                    landmarks: None,
                })
            })
            .collect::<Vec<_>>();
        let pages = if regions.is_empty() {
            Vec::new()
        } else {
            let text = regions
                .iter()
                .map(|region| region.text.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            vec![RecPage { text, regions }]
        };
        Ok(RecognizeOutput {
            kind: RecKind::Tag,
            engine: RecEngine {
                id: TAG_BACKEND_ID,
                version: Some(TAG_ORT_VERSION),
                bbox_support: false,
            },
            pages,
        })
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
#[path = "tag/tests.rs"]
mod tests;
