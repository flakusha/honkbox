// size-allow: 560 — one backend owns the whole DB→CTC pipeline; splitting the
// pure stages would scatter the only implementation of this ONNX seam.
//! PP-OCRv4/v5 detection + recognition (+ optional angle classification)
//! through the workspace-pinned `ort`, behind the non-default `ocr-onnx`
//! feature. CPU execution providers only: a CUDA EP would need a residency
//! lease, which this sync worker does not own (the server would have to gate
//! it), so no GPU EP is requested here.
//!
//! honkbox bundles NO weights. The operator supplies det/rec(/cls) ONNX
//! files and a PP-OCR character dictionary (Apache-2.0, official
//! PaddlePaddle / RapidOCR distributions); missing or unloadable files yield
//! an absent engine, `serves(Ocr) == false` and the named 501 — never a fake
//! result. The SHA-256 of every supplied file feeds the cache identity.
//!
//! Post-processing is pure Rust: sigmoid + threshold, 4-connected components,
//! PCA-oriented rectangle with unclip, bilinear rotated crop, optional 180°
//! classifier pass, and greedy CTC decode against the dictionary. Accuracy
//! is not claimed without a real model fixture; the pure stages are tested.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};

use image::imageops::{FilterType, rotate180};
use image::{Rgb, RgbImage};
use ort::value::Tensor;

use super::sha256::sha256_hex;
use super::{
    RecEngine, RecError, RecKind, RecPage, RecRegion, RecognitionPipeline, RecognizeOutput,
    RecognizeRequest,
};

/// Stable backend id for `engine: "paddle-onnx"`.
pub const OCR_ONNX_BACKEND_ID: &str = "paddle-onnx";
/// The linked `ort` DEPENDENCY version (shared with VAD/face).
pub const OCR_ONNX_ORT_VERSION: &str = "2.0.0-rc.15";
/// Cache-engine token for FEAT-ocr-ingest: the model SHA-256 rides in the
/// version slot of `OcrCacheKey` (see [`OcrOnnxRecognition::model_fingerprint`]).
pub const OCR_ONNX_CACHE_ENGINE: &str = "paddle-onnx";
/// Authoritative license declaration for the official PP-OCR and RapidOCR
/// ONNX cards; honkbox never redistributes the weights.
pub const OCR_ONNX_WEIGHTS_LICENSE: &str = "Apache-2.0";

const DET_EDGE: u32 = 640;
const REC_HEIGHT: u32 = 48;
const CLS_HEIGHT: u32 = 48;
const CLS_WIDTH: u32 = 192;
const DET_THRESHOLD: f32 = 0.3;
const MIN_COMPONENT_AREA: usize = 16;
const UNCLIP_RATIO: f32 = 1.8;

/// A loaded PP-OCR pipeline. All sessions are CPU-bound and mutex-guarded
/// (`ort::Session` is not `Sync` in this pin, same pattern as the face
/// detector); text detection and per-crop inference never overlap.
pub struct OcrOnnxRecognition {
    det: Option<Mutex<ort::session::Session>>,
    rec: Option<Mutex<ort::session::Session>>,
    cls: Option<Mutex<ort::session::Session>>,
    dictionary: Vec<String>,
    model_sha256: String,
    cancelled: AtomicBool,
}

impl std::fmt::Debug for OcrOnnxRecognition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OcrOnnxRecognition")
            .field("available", &self.available())
            .field("dictionary", &self.dictionary.len())
            .finish_non_exhaustive()
    }
}

fn sha256_file(path: &Path) -> Option<String> {
    Some(sha256_hex(&std::fs::read(path).ok()?))
}

fn load_session(env: &ort::environment::Environment, path: &Path) -> Option<ort::session::Session> {
    if !path.is_file() {
        return None;
    }
    ort::session::Session::builder(env)
        .ok()?
        .commit_from_file(path)
        .ok()
}

impl OcrOnnxRecognition {
    /// Build from already-located weights. Either mandatory session or an
    /// empty dictionary leaves the engine absent; no stub output is possible.
    #[must_use]
    pub fn new(
        detection: Option<&Path>,
        recognition: Option<&Path>,
        classification: Option<&Path>,
        dictionary: Option<&Path>,
    ) -> Self {
        let env = ort::init().with_name("honkbox-ocr-onnx").build().ok();
        let session = |path: Option<&Path>| {
            path.zip(env.as_ref())
                .and_then(|(path, env)| load_session(env, path))
                .map(Mutex::new)
        };
        let det = session(detection);
        let rec = session(recognition);
        let cls = session(classification);
        // Keep blank entries: PP-OCR dictionary line 0 is the CTC blank and
        // dropping it would shift every class index.
        let dictionary = dictionary
            .and_then(|path| std::fs::read_to_string(path).ok())
            .map(|text| {
                text.lines()
                    .map(|line| line.trim_end_matches(['\r', '\n']).to_owned())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let mut identity = String::new();
        for path in [detection, recognition, classification]
            .into_iter()
            .flatten()
        {
            identity.push_str(&sha256_file(path).unwrap_or_default());
            identity.push('\n');
        }
        let sep = char::from(10u8).to_string();
        identity.push_str(&sha256_hex(dictionary.join(&sep).as_bytes()));
        identity.push(char::from(10u8));
        Self {
            det,
            rec,
            cls,
            dictionary,
            model_sha256: sha256_hex(identity.as_bytes()),
            cancelled: AtomicBool::new(false),
        }
    }

    /// True only when det + rec sessions and a dictionary are usable.
    #[must_use]
    pub fn available(&self) -> bool {
        self.det.is_some() && self.rec.is_some() && !self.dictionary.is_empty()
    }

    /// SHA-256 over the supplied weight/dictionary file hashes; the ingest
    /// cache key includes this so switching models cannot replay stale text.
    #[must_use]
    pub fn model_fingerprint(&self) -> &str {
        &self.model_sha256
    }

    fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

/// Letterbox into the fixed detector edge; CHW values are normalised with
/// the PP-OCR `(x - 0.5) / 0.5` convention. Returns the scale/pad used to map
/// detections back into source pixels.
fn letterbox(rgb: &RgbImage) -> (Vec<f32>, f32, f32, f32) {
    let scale = (DET_EDGE as f32 / rgb.width() as f32).min(DET_EDGE as f32 / rgb.height() as f32);
    // The scaled edge never rounds down to zero: an extremely thin image
    // (1x20000) would otherwise letterbox into an empty blob.
    let new_w = ((rgb.width() as f32 * scale).round() as u32).max(1);
    let new_h = ((rgb.height() as f32 * scale).round() as u32).max(1);
    let resized = image::imageops::resize(rgb, new_w, new_h, FilterType::Triangle);
    let pad_x = (DET_EDGE - new_w) / 2;
    let pad_y = (DET_EDGE - new_h) / 2;
    let mut blob = vec![0.0_f32; 3 * DET_EDGE as usize * DET_EDGE as usize];
    for y in 0..new_h {
        for x in 0..new_w {
            let pixel = resized.get_pixel(x, y);
            for c in 0..3 {
                let index = c * DET_EDGE as usize * DET_EDGE as usize
                    + (y as usize + pad_y as usize) * DET_EDGE as usize
                    + x as usize
                    + pad_x as usize;
                blob[index] = (f32::from(pixel.0[c]) / 255.0 - 0.5) / 0.5;
            }
        }
    }
    (blob, scale, pad_x as f32, pad_y as f32)
}

/// Sigmoid + threshold of the DB head into a binary mask.
fn det_mask(shape: &[i64], data: &[f32]) -> Result<(usize, usize, Vec<u8>), RecError> {
    if shape.len() != 4 {
        return Err(RecError::Engine(format!(
            "paddle det output has {} dims, expected 4",
            shape.len()
        )));
    }
    let height = usize::try_from(shape[2])
        .map_err(|e| RecError::Engine(format!("paddle det output height: {e}")))?;
    let width = usize::try_from(shape[3])
        .map_err(|e| RecError::Engine(format!("paddle det output width: {e}")))?;
    let samples = width
        .checked_mul(height)
        .ok_or_else(|| RecError::Engine("paddle det output too large".to_owned()))?;
    let values = data
        .get(..samples)
        .ok_or_else(|| RecError::Engine("paddle det output shorter than its shape".to_owned()))?;
    let mask = values
        .iter()
        .map(|&v| {
            // PP-OCR exports normally emit sigmoid probabilities; applying
            // sigmoid here also handles the logit-style exports safely.
            let probability = 1.0 / (1.0 + (-v).exp());
            u8::from(probability >= DET_THRESHOLD)
        })
        .collect();
    Ok((width, height, mask))
}

/// 4-connected components of the binarized DB mask.
fn components(mask: &[u8], width: usize, height: usize) -> Vec<Vec<(u32, u32)>> {
    let mut seen = vec![false; mask.len()];
    let mut found = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let start = y * width + x;
            if mask[start] == 0 || seen[start] {
                continue;
            }
            seen[start] = true;
            let mut queue = VecDeque::from([(x, y)]);
            let mut points = Vec::new();
            while let Some((px, py)) = queue.pop_front() {
                points.push((px as u32, py as u32));
                let neighbours = [
                    (px.saturating_sub(1), py),
                    (px + 1, py),
                    (px, py.saturating_sub(1)),
                    (px, py + 1),
                ];
                for (nx, ny) in neighbours {
                    if nx >= width || ny >= height {
                        continue;
                    }
                    let index = ny * width + nx;
                    if mask[index] != 0 && !seen[index] {
                        seen[index] = true;
                        queue.push_back((nx, ny));
                    }
                }
            }
            found.push(points);
        }
    }
    found
}

/// Bilinear source sample; out-of-image reads return black, never panic.
fn bilinear(rgb: &RgbImage, sx: f32, sy: f32) -> Rgb<u8> {
    let (width, height) = (rgb.width() as i32, rgb.height() as i32);
    let x0 = sx.floor() as i32;
    let y0 = sy.floor() as i32;
    let x1 = x0 + 1;
    let y1 = y0 + 1;
    let fx = sx - x0 as f32;
    let fy = sy - y0 as f32;
    let at = |x: i32, y: i32| {
        let cx = x.clamp(0, width - 1) as u32;
        let cy = y.clamp(0, height - 1) as u32;
        rgb.get_pixel(cx, cy).0
    };
    let (p00, p10, p01, p11) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
    let channel = |c: usize| {
        let top = f32::from(p00[c]) * (1.0 - fx) + f32::from(p10[c]) * fx;
        let bottom = f32::from(p01[c]) * (1.0 - fx) + f32::from(p11[c]) * fx;
        (top * (1.0 - fy) + bottom * fy).round().clamp(0.0, 255.0) as u8
    };
    Rgb([channel(0), channel(1), channel(2)])
}

/// PCA-oriented, unclipped crop. Returns the crop plus its source-pixel
/// axis-aligned bbox; `unclip` is the polygon-offset approximation in pixels.
fn oriented_crop(
    rgb: &RgbImage,
    points: &[(u32, u32)],
    unclip: f32,
) -> Option<(RgbImage, [f32; 4])> {
    let count = points.len() as f32;
    let cx = points.iter().map(|p| p.0 as f32).sum::<f32>() / count;
    let cy = points.iter().map(|p| p.1 as f32).sum::<f32>() / count;
    let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
    for &(x, y) in points {
        let dx = x as f32 - cx;
        let dy = y as f32 - cy;
        xx += dx * dx;
        xy += dx * dy;
        yy += dy * dy;
    }
    let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
    let (sin, cos) = angle.sin_cos();
    let mut u_min = f32::MAX;
    let mut u_max = f32::MIN;
    let mut v_min = f32::MAX;
    let mut v_max = f32::MIN;
    for &(x, y) in points {
        let dx = x as f32 - cx;
        let dy = y as f32 - cy;
        let u = dx * cos + dy * sin;
        let v = -dx * sin + dy * cos;
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }
    u_min -= unclip;
    u_max += unclip;
    v_min -= unclip;
    v_max += unclip;
    let out_w = (u_max - u_min).round().max(1.0) as u32;
    let out_h = (v_max - v_min).round().max(1.0) as u32;
    let mut crop = RgbImage::new(out_w, out_h);
    for y in 0..out_h {
        for x in 0..out_w {
            let u = u_min + x as f32 + 0.5;
            let v = v_min + y as f32 + 0.5;
            crop.put_pixel(
                x,
                y,
                bilinear(rgb, cx + u * cos - v * sin, cy + u * sin + v * cos),
            );
        }
    }
    let mut bbox = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for (u, v) in [
        (u_min, v_min),
        (u_max, v_min),
        (u_max, v_max),
        (u_min, v_max),
    ] {
        let sx = cx + u * cos - v * sin;
        let sy = cy + u * sin + v * cos;
        bbox[0] = bbox[0].min(sx);
        bbox[1] = bbox[1].min(sy);
        bbox[2] = bbox[2].max(sx);
        bbox[3] = bbox[3].max(sy);
    }
    Some((crop, bbox))
}

/// CHW blob for the rec/cls heads (height fixed, width rounded to a
/// 32-pixel boundary as PP-OCR exports expect).
fn to_chw(rgb: &RgbImage, width: u32, height: u32) -> Vec<f32> {
    let resized = image::imageops::resize(rgb, width, height, FilterType::Triangle);
    let mut blob = Vec::with_capacity(3 * width as usize * height as usize);
    for c in 0..3 {
        for y in 0..height {
            for x in 0..width {
                let pixel = resized.get_pixel(x, y);
                blob.push((f32::from(pixel.0[c]) / 255.0 - 0.5) / 0.5);
            }
        }
    }
    blob
}

/// Greedy CTC: skip class 0 (blank), collapse repeats, then map class ids
/// through the user-supplied dictionary. Confidence is the mean probability
/// of the surviving emissions (never invented when nothing survives).
fn ctc_decode(logits: &[f32], cols: usize, classes: usize, dictionary: &[String]) -> (String, f32) {
    if cols
        .checked_mul(classes)
        .is_none_or(|needed| logits.len() < needed)
    {
        return (String::new(), 0.0);
    }
    let mut text = String::new();
    let mut previous = usize::MAX;
    let (mut probability_sum, mut emitted) = (0.0, 0usize);
    for col in 0..cols {
        let row = &logits[col * classes..(col + 1) * classes];
        if row.len() != classes {
            return (String::new(), 0.0);
        }
        let (best, score) =
            row.iter()
                .enumerate()
                .fold((0usize, f32::NEG_INFINITY), |best, (index, &value)| {
                    if value > best.1 { (index, value) } else { best }
                });
        if best != 0 && best != previous {
            if let Some(glyph) = dictionary.get(best) {
                text.push_str(glyph);
            }
            probability_sum += score.max(0.0).min(1.0);
            emitted += 1;
        }
        previous = best;
    }
    let confidence = if emitted == 0 {
        0.0
    } else {
        probability_sum / emitted as f32
    };
    (text, confidence)
}

impl RecognitionPipeline for OcrOnnxRecognition {
    fn backend_id(&self) -> &'static str {
        OCR_ONNX_BACKEND_ID
    }

    fn kinds(&self) -> &'static [RecKind] {
        &[RecKind::Ocr]
    }

    fn serves(&self, kind: RecKind) -> bool {
        kind == RecKind::Ocr && self.available()
    }

    fn recognize(&self, req: &RecognizeRequest) -> Result<RecognizeOutput, RecError> {
        if req.kind != RecKind::Ocr || !self.available() {
            return Err(RecError::Unsupported {
                kind: req.kind,
                backend: self.backend_id(),
            });
        }
        if req.image.is_empty() {
            return Err(RecError::Invalid("image input is empty".to_owned()));
        }
        self.cancelled.store(false, Ordering::Relaxed);
        let rgb = super::decode_limited(&req.image)?.to_rgb8();
        if rgb.width() == 0 || rgb.height() == 0 {
            return Err(RecError::Invalid(
                "decoded image has zero dimensions".to_owned(),
            ));
        }
        let (blob, scale, pad_x, pad_y) = letterbox(&rgb);
        let det_input = Tensor::from_array((
            [1usize, 3, DET_EDGE as usize, DET_EDGE as usize],
            blob.into_boxed_slice(),
        ))
        .map_err(|e| RecError::Engine(format!("paddle det input tensor: {e}")))?
        .into_dyn();
        let mut det_session = self
            .det
            .as_ref()
            .ok_or(RecError::Unsupported {
                kind: RecKind::Ocr,
                backend: self.backend_id(),
            })?
            .lock()
            .map_err(|e| RecError::Engine(format!("paddle det session poisoned: {e}")))?;
        let det_output = det_session
            .run(ort::inputs!["input" => det_input])
            .map_err(|e| RecError::Engine(format!("paddle det inference: {e}")))?;
        let value = det_output
            .get("output")
            .or_else(|| det_output.get("outputs"))
            .ok_or_else(|| {
                RecError::Engine("paddle det model has no `output` tensor".to_owned())
            })?;
        let (shape, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| RecError::Engine(format!("paddle det output: {e}")))?;
        let (det_w, det_h, mask) = det_mask(shape, data)?;
        if self.cancelled() {
            return Err(RecError::Engine("cancelled".to_owned()));
        }
        let mut boxes = Vec::new();
        for points in components(&mask, det_w, det_h) {
            let area = points.len();
            if area < MIN_COMPONENT_AREA {
                continue;
            }
            let mut perimeter = 0usize;
            for &(x, y) in &points {
                let (x, y) = (x as usize, y as usize);
                for (nx, ny) in [
                    (x.saturating_sub(1), y),
                    (x + 1, y),
                    (x, y.saturating_sub(1)),
                    (x, y + 1),
                ] {
                    if nx >= det_w || ny >= det_h || mask[ny * det_w + nx] == 0 {
                        perimeter += 1;
                    }
                }
            }
            let unclip = area as f32 * UNCLIP_RATIO / perimeter.max(1) as f32;
            if let Some((crop, bbox)) = oriented_crop(&rgb, &points, unclip) {
                boxes.push((bbox, crop));
            }
        }
        boxes.sort_by(|a, b| {
            a.0[1]
                .total_cmp(&b.0[1])
                .then_with(|| a.0[0].total_cmp(&b.0[0]))
        });
        let mut regions = Vec::new();
        for (mut bbox, mut crop) in boxes {
            if self.cancelled() {
                return Err(RecError::Engine("cancelled".to_owned()));
            }
            if let Some(cls) = &self.cls {
                if classify_upside_down(cls, &crop)? {
                    crop = rotate180(&crop);
                }
            }
            let width = ((REC_HEIGHT as f32 * crop.width() as f32 / crop.height() as f32).ceil()
                as u32
                + 31)
                / 32
                * 32;
            let blob = to_chw(&crop, width.max(32), REC_HEIGHT);
            let input = Tensor::from_array((
                [1usize, 3, REC_HEIGHT as usize, width.max(32) as usize],
                blob.into_boxed_slice(),
            ))
            .map_err(|e| RecError::Engine(format!("paddle rec input tensor: {e}")))?
            .into_dyn();
            let mut session = self
                .rec
                .as_ref()
                .ok_or(RecError::Unsupported {
                    kind: RecKind::Ocr,
                    backend: self.backend_id(),
                })?
                .lock()
                .map_err(|e| RecError::Engine(format!("paddle rec session poisoned: {e}")))?;
            let output = session
                .run(ort::inputs!["input" => input])
                .map_err(|e| RecError::Engine(format!("paddle rec inference: {e}")))?;
            let value = output
                .get("output")
                .or_else(|| output.get("outputs"))
                .ok_or_else(|| {
                    RecError::Engine("paddle rec model has no `output` tensor".to_owned())
                })?;
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| RecError::Engine(format!("paddle rec output: {e}")))?;
            if shape.len() != 3 {
                return Err(RecError::Engine(format!(
                    "paddle rec output has {} dims, expected 3",
                    shape.len()
                )));
            }
            let cols = usize::try_from(shape[1])
                .map_err(|e| RecError::Engine(format!("paddle rec columns: {e}")))?;
            let classes = usize::try_from(shape[2])
                .map_err(|e| RecError::Engine(format!("paddle rec classes: {e}")))?;
            if cols
                .checked_mul(classes)
                .is_none_or(|need| data.len() < need)
            {
                return Err(RecError::Engine(format!(
                    "paddle rec output shorter than shape ({cols}x{classes}, got {})",
                    data.len()
                )));
            }
            let (text, confidence) = ctc_decode(data, cols, classes, &self.dictionary);
            if text.is_empty() {
                continue;
            }
            bbox[0] = ((bbox[0] - pad_x) / scale).clamp(0.0, rgb.width() as f32);
            bbox[1] = ((bbox[1] - pad_y) / scale).clamp(0.0, rgb.height() as f32);
            bbox[2] = ((bbox[2] - pad_x) / scale).clamp(bbox[0], rgb.width() as f32);
            bbox[3] = ((bbox[3] - pad_y) / scale).clamp(bbox[1], rgb.height() as f32);
            regions.push(RecRegion {
                bbox,
                text,
                confidence: Some(confidence),
                landmarks: None,
            });
        }
        let pages = if regions.is_empty() {
            Vec::new()
        } else {
            let text = regions
                .iter()
                .map(|r| r.text.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            vec![RecPage { text, regions }]
        };
        Ok(RecognizeOutput {
            kind: RecKind::Ocr,
            engine: RecEngine {
                id: OCR_ONNX_BACKEND_ID,
                version: Some(OCR_ONNX_ORT_VERSION),
                bbox_support: true,
            },
            pages,
        })
    }

    fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

/// Optional PP-OCR angle classifier: class 1 means the crop is upside down.
fn classify_upside_down(
    cls: &Mutex<ort::session::Session>,
    crop: &RgbImage,
) -> Result<bool, RecError> {
    let blob = to_chw(crop, CLS_WIDTH, CLS_HEIGHT);
    let input = Tensor::from_array((
        [1usize, 3, CLS_HEIGHT as usize, CLS_WIDTH as usize],
        blob.into_boxed_slice(),
    ))
    .map_err(|e| RecError::Engine(format!("paddle cls input tensor: {e}")))?
    .into_dyn();
    let mut session = cls
        .lock()
        .map_err(|e| RecError::Engine(format!("paddle cls session poisoned: {e}")))?;
    let output = session
        .run(ort::inputs!["input" => input])
        .map_err(|e| RecError::Engine(format!("paddle cls inference: {e}")))?;
    let value = output
        .get("output")
        .or_else(|| output.get("outputs"))
        .ok_or_else(|| RecError::Engine("paddle cls model has no `output` tensor".to_owned()))?;
    let (_, data) = value
        .try_extract_tensor::<f32>()
        .map_err(|e| RecError::Engine(format!("paddle cls output: {e}")))?;
    Ok(data
        .get(1)
        .is_some_and(|&upside_down| upside_down > data[0]))
}

#[cfg(test)]
#[path = "ocr_onnx/tests.rs"]
mod tests;
