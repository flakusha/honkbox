//! Pure silhouette validation metrics (TASK-silhouette-validation-harness-metrics).
//!
//! This module MEASURES silhouette agreement between a reference mask and a
//! rendered mask; it never judges it. No pass/fail threshold is defined here:
//! `tau_px` is a declared metric input (the boundary tolerance), and the
//! verdict vocabulary is descriptive (`consistent` / `outline_differs` /
//! `incomparable`). A pair that cannot be compared — missing camera, missing
//! reference mask, mismatched resolution, a degenerate bbox axis, or an
//! aligned render that loses all foreground — is `incomparable`, never a pass.
//!
//! The module is pure and panic-free: empty masks, zero-sized resolutions,
//! buffer-length mismatches, non-finite tau or camera values and hostile
//! dimensions all yield a report with named rejections, never a panic.
//!
//! Alignment rule: center-to-center bbox normalization uses one scale per
//! axis. Both bboxes must span at least one pixel on an axis to normalize it;
//! when both spans are zero the single coordinate is center-mapped without
//! scaling, and when only one span is zero the pair is rejected as
//! `DegenerateBboxAxis` instead of inventing a scale. Sampling is restricted
//! to reference coordinates inside the reference bbox; cells outside it stay
//! false.
//!
//! Metric definitions:
//! - `silhouette_iou`: intersection / union of the reference mask and the
//!   bbox-normalized render mask, sampled on the reference grid inside the
//!   reference bbox.
//! - `contour_chamfer_px`: symmetric mean nearest-contour distance in pixels at
//!   the declared working resolution (4-connected mask boundary).
//! - `boundary_f_score`: F1 of contour points within `tau_px` of the other
//!   contour; precision is render→reference, recall is reference→render.
//! - `mask_area_ratio`: raw render foreground pixel count / reference
//!   foreground pixel count, before bbox normalization.
//!
//! Not wired into the server pipeline; reachable only through the `#[path]`
//! include in `crates/server/tests/silhouette_metrics.rs`.

// Pixel indices and areas stay far below 2^53; conversion to f64 is exact.
#![allow(clippy::cast_precision_loss)]

use std::fmt;

/// Named rejection codes produced by [`evaluate`] and estimated-map builders.
///
/// Each variant names one measured violation or incomparability reason. The
/// codes are stable strings so a caller can log them without depending on the
/// enum layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SilhouetteReject {
    /// The view has no declared camera.
    MissingCamera,
    /// A declared camera has a non-finite focal or principal value.
    InvalidCamera,
    /// No reference mask was supplied.
    MissingReferenceMask,
    /// No render mask was supplied.
    MissingRenderMask,
    /// A mask resolution differs from the declared working resolution.
    MismatchedResolution,
    /// The working resolution has a zero dimension or overflows a pixel count.
    InvalidResolution,
    /// A mask's pixel buffer length does not match its declared resolution.
    MaskBufferMismatch,
    /// A bbox axis has a zero span on only one side, so no honest scale exists.
    DegenerateBboxAxis,
    /// The reference mask has no foreground pixel, so no bbox or contour exists.
    EmptyReferenceMask,
    /// The render mask has no foreground pixel, so no bbox or contour exists.
    EmptyRenderMask,
    /// The aligned render mask has no foreground pixel, so no contour exists.
    EmptyAlignedRenderMask,
    /// The boundary tolerance `tau_px` is non-finite or negative.
    InvalidTau,
    /// An input digest is missing.
    MissingInputDigest,
    /// An estimated map carries no own sha256 digest.
    MissingMapSha256,
    /// An estimated map carries no estimator id/version pin.
    MissingEstimatorPin,
}

impl SilhouetteReject {
    /// The stable wire/code name of this rejection.
    pub fn code(self) -> &'static str {
        match self {
            Self::MissingCamera => "silhouette_missing_camera",
            Self::InvalidCamera => "silhouette_invalid_camera",
            Self::MissingReferenceMask => "silhouette_missing_reference_mask",
            Self::MissingRenderMask => "silhouette_missing_render_mask",
            Self::MismatchedResolution => "silhouette_mismatched_resolution",
            Self::InvalidResolution => "silhouette_invalid_resolution",
            Self::MaskBufferMismatch => "silhouette_mask_buffer_mismatch",
            Self::DegenerateBboxAxis => "silhouette_degenerate_bbox_axis",
            Self::EmptyReferenceMask => "silhouette_empty_reference_mask",
            Self::EmptyRenderMask => "silhouette_empty_render_mask",
            Self::EmptyAlignedRenderMask => "silhouette_empty_aligned_render_mask",
            Self::InvalidTau => "silhouette_invalid_tau",
            Self::MissingInputDigest => "silhouette_missing_input_digest",
            Self::MissingMapSha256 => "silhouette_missing_map_sha256",
            Self::MissingEstimatorPin => "silhouette_missing_estimator_pin",
        }
    }
}

impl fmt::Display for SilhouetteReject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// Descriptive verdict vocabulary. There is no pass/fail value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Verdict {
    /// The bbox-normalized masks are identical.
    Consistent,
    /// The masks are comparable but their bbox-normalized outlines differ.
    OutlineDiffers,
    /// The pair cannot be compared; never a pass.
    Incomparable,
}

impl Verdict {
    /// The stable wire/code name of this verdict.
    pub fn code(self) -> &'static str {
        match self {
            Self::Consistent => "consistent",
            Self::OutlineDiffers => "outline_differs",
            Self::Incomparable => "incomparable",
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// A declared working resolution in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resolution {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
}

impl Resolution {
    /// Pixel count when the dimensions do not overflow.
    fn pixel_count(self) -> Option<usize> {
        self.width.checked_mul(self.height)
    }
}

/// The declared view whose camera is being validated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraView {
    /// Front view.
    Front,
    /// Side view.
    Side,
    /// Top view.
    Top,
}

/// A declared camera for one view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// Which view this camera declares.
    pub view: CameraView,
    /// Focal length in pixels, `[x, y]`.
    pub focal_px: [f64; 2],
    /// Principal point in pixels, `[x, y]`.
    pub principal_px: [f64; 2],
}

impl Camera {
    fn is_finite(self) -> bool {
        self.focal_px.iter().all(|v| v.is_finite())
            && self.principal_px.iter().all(|v| v.is_finite())
    }
}

/// A binary mask with its declared resolution, row-major.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mask<'a> {
    /// Resolution of the mask buffer.
    pub resolution: Resolution,
    /// Foreground flags, `resolution.width * resolution.height` long.
    pub pixels: &'a [bool],
}

/// 2×3 affine transform mapping reference pixel coordinates to render pixel
/// coordinates: `x_render = row0[0] * x_ref + row0[1] * y_ref + row0[2]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlignmentMatrix {
    /// First affine row `[a, b, tx]`.
    pub row0: [f64; 3],
    /// Second affine row `[c, d, ty]`.
    pub row1: [f64; 3],
}

impl AlignmentMatrix {
    /// Identity transform, reported when no alignment was computed.
    pub const IDENTITY: Self = Self {
        row0: [1.0, 0.0, 0.0],
        row1: [0.0, 1.0, 0.0],
    };

    /// Apply the transform to a reference pixel coordinate.
    pub fn apply(self, x: f64, y: f64) -> (f64, f64) {
        (
            self.row0[0] * x + self.row0[1] * y + self.row0[2],
            self.row1[0] * x + self.row1[1] * y + self.row1[2],
        )
    }
}

/// The four reported metrics. No threshold field exists.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SilhouetteMetrics {
    /// Silhouette intersection / union after bbox normalization.
    pub silhouette_iou: f64,
    /// Symmetric mean nearest-contour distance in pixels.
    pub contour_chamfer_px: f64,
    /// Boundary F1 at the declared `tau_px`.
    pub boundary_f_score: f64,
    /// Raw render foreground area / reference foreground area.
    pub mask_area_ratio: f64,
}

/// Inputs for one silhouette comparison.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SilhouetteRequest<'a> {
    /// Declared camera for the rendered view; missing makes the pair incomparable.
    pub camera: Option<Camera>,
    /// Reference silhouette mask.
    pub reference_mask: Option<Mask<'a>>,
    /// Rendered silhouette mask.
    pub render_mask: Option<Mask<'a>>,
    /// Declared working resolution both masks must match.
    pub working_resolution: Resolution,
    /// Declared boundary tolerance in pixels (a metric input, not a threshold).
    pub tau_px: f64,
    /// Digest of the reference input.
    pub reference_sha256: &'a str,
    /// Digest of the rendered input.
    pub render_sha256: &'a str,
}

/// The report of one silhouette comparison.
#[derive(Debug, Clone, PartialEq)]
pub struct SilhouetteReport {
    /// Descriptive outcome vocabulary.
    pub verdict: Verdict,
    /// The four measurements, or `None` when the pair is incomparable.
    pub metrics: Option<SilhouetteMetrics>,
    /// The declared boundary tolerance in pixels.
    pub tau_px: f64,
    /// The declared working resolution.
    pub working_resolution: Resolution,
    /// Bbox-normalization matrix; identity when the pair is incomparable.
    pub alignment: AlignmentMatrix,
    /// Digest of the reference input.
    pub reference_sha256: String,
    /// Digest of the rendered input.
    pub render_sha256: String,
    /// Named violations/incomparability reasons, deduplicated and sorted by code.
    pub rejections: Vec<SilhouetteReject>,
}

/// Evaluate a reference/render silhouette pair and report measurements only.
///
/// Pure and panic-free. Missing camera, missing reference mask and mismatched
/// resolution (among other hostile inputs) return `incomparable` with named
/// rejections and no metrics. No threshold is applied and no verdict claims a
/// match.
#[allow(clippy::too_many_lines)] // one linear validate → align → measure pipeline
pub fn evaluate(request: &SilhouetteRequest<'_>) -> SilhouetteReport {
    let mut rejections: Vec<SilhouetteReject> = Vec::new();

    match request.camera {
        None => push_rejection(&mut rejections, SilhouetteReject::MissingCamera),
        Some(camera) if !camera.is_finite() => {
            push_rejection(&mut rejections, SilhouetteReject::InvalidCamera);
        }
        Some(_) => {}
    }

    if !request.tau_px.is_finite() || request.tau_px < 0.0 {
        push_rejection(&mut rejections, SilhouetteReject::InvalidTau);
    }

    let working = request.working_resolution;
    if working.width == 0 || working.height == 0 || working.pixel_count().is_none() {
        push_rejection(&mut rejections, SilhouetteReject::InvalidResolution);
    }

    if request.reference_sha256.trim().is_empty() || request.render_sha256.trim().is_empty() {
        push_rejection(&mut rejections, SilhouetteReject::MissingInputDigest);
    }

    let reference = validate_mask(
        request.reference_mask,
        SilhouetteReject::MissingReferenceMask,
        SilhouetteReject::EmptyReferenceMask,
        working,
        &mut rejections,
    );
    let render = validate_mask(
        request.render_mask,
        SilhouetteReject::MissingRenderMask,
        SilhouetteReject::EmptyRenderMask,
        working,
        &mut rejections,
    );

    if !rejections.is_empty() {
        return incomparable(request, working, rejections);
    }

    // Validation guarantees both masks are present, well-shaped, non-empty and
    // at the working resolution.
    let (Some(reference), Some(render), Some(total)) = (reference, render, working.pixel_count())
    else {
        return incomparable(
            request,
            working,
            vec![SilhouetteReject::MismatchedResolution],
        );
    };

    let Some(reference_bbox) = mask_bbox(reference) else {
        return incomparable(request, working, vec![SilhouetteReject::EmptyReferenceMask]);
    };
    let Some(render_bbox) = mask_bbox(render) else {
        return incomparable(request, working, vec![SilhouetteReject::EmptyRenderMask]);
    };

    let Some(alignment) = bbox_alignment(reference_bbox, render_bbox) else {
        return incomparable(request, working, vec![SilhouetteReject::DegenerateBboxAxis]);
    };
    let aligned_render = align_render_to_reference(working, reference_bbox, render, alignment);
    if !aligned_render.iter().any(|&on| on) {
        return incomparable(
            request,
            working,
            vec![SilhouetteReject::EmptyAlignedRenderMask],
        );
    }

    let mut intersection = 0usize;
    let mut union = 0usize;
    for index in 0..total {
        let reference_on = reference.pixels.get(index).copied().unwrap_or(false);
        let render_on = aligned_render.get(index).copied().unwrap_or(false);
        if reference_on && render_on {
            intersection += 1;
        }
        if reference_on || render_on {
            union += 1;
        }
    }
    let silhouette_iou = if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    };

    let reference_contour = contour_points(reference.pixels, working);
    let render_contour = contour_points(&aligned_render, working);
    let (Some(reference_to_render), Some(render_to_reference)) = (
        mean_nearest_distance(&reference_contour, &render_contour),
        mean_nearest_distance(&render_contour, &reference_contour),
    ) else {
        return incomparable(
            request,
            working,
            vec![SilhouetteReject::EmptyAlignedRenderMask],
        );
    };
    let contour_chamfer_px = f64::midpoint(reference_to_render, render_to_reference);

    let tau_sq = request.tau_px * request.tau_px;
    let (Some(recall), Some(precision)) = (
        fraction_within(&reference_contour, &render_contour, tau_sq),
        fraction_within(&render_contour, &reference_contour, tau_sq),
    ) else {
        return incomparable(
            request,
            working,
            vec![SilhouetteReject::EmptyAlignedRenderMask],
        );
    };
    let boundary_f_score = if precision + recall == 0.0 {
        0.0
    } else {
        2.0 * precision * recall / (precision + recall)
    };

    let reference_area = reference.pixels.iter().filter(|&&on| on).count();
    let render_area = render.pixels.iter().filter(|&&on| on).count();
    let mask_area_ratio = if reference_area == 0 {
        0.0
    } else {
        render_area as f64 / reference_area as f64
    };

    let verdict = if intersection == union {
        Verdict::Consistent
    } else {
        Verdict::OutlineDiffers
    };

    SilhouetteReport {
        verdict,
        metrics: Some(SilhouetteMetrics {
            silhouette_iou,
            contour_chamfer_px,
            boundary_f_score,
            mask_area_ratio,
        }),
        tau_px: request.tau_px,
        working_resolution: working,
        alignment,
        reference_sha256: request.reference_sha256.to_owned(),
        render_sha256: request.render_sha256.to_owned(),
        rejections,
    }
}

/// Build an incomparable report with rejections deduplicated and sorted by
/// stable code name (not enum declaration order).
fn incomparable(
    request: &SilhouetteRequest<'_>,
    working: Resolution,
    mut rejections: Vec<SilhouetteReject>,
) -> SilhouetteReport {
    rejections.sort_by_key(|code| code.code());
    rejections.dedup();
    SilhouetteReport {
        verdict: Verdict::Incomparable,
        metrics: None,
        tau_px: request.tau_px,
        working_resolution: working,
        alignment: AlignmentMatrix::IDENTITY,
        reference_sha256: request.reference_sha256.to_owned(),
        render_sha256: request.render_sha256.to_owned(),
        rejections,
    }
}

/// Validate one mask and record its named rejection, returning it when usable.
fn validate_mask<'a>(
    mask: Option<Mask<'a>>,
    missing: SilhouetteReject,
    empty: SilhouetteReject,
    working: Resolution,
    rejections: &mut Vec<SilhouetteReject>,
) -> Option<Mask<'a>> {
    let Some(mask) = mask else {
        push_rejection(rejections, missing);
        return None;
    };
    let expected = mask.resolution.pixel_count();
    if expected != Some(mask.pixels.len()) {
        push_rejection(rejections, SilhouetteReject::MaskBufferMismatch);
        return None;
    }
    if mask.resolution != working {
        push_rejection(rejections, SilhouetteReject::MismatchedResolution);
        return None;
    }
    if !mask.pixels.iter().any(|&on| on) {
        push_rejection(rejections, empty);
        return None;
    }
    Some(mask)
}

/// Inclusive pixel bounding box of the foreground.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Bbox {
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
}

fn mask_bbox(mask: Mask<'_>) -> Option<Bbox> {
    let mut bbox: Option<Bbox> = None;
    for y in 0..mask.resolution.height {
        for x in 0..mask.resolution.width {
            let index = y * mask.resolution.width + x;
            if mask.pixels.get(index).copied() != Some(true) {
                continue;
            }
            bbox = Some(match bbox {
                Some(current) => Bbox {
                    min_x: current.min_x.min(x),
                    min_y: current.min_y.min(y),
                    max_x: current.max_x.max(x),
                    max_y: current.max_y.max(y),
                },
                None => Bbox {
                    min_x: x,
                    min_y: y,
                    max_x: x,
                    max_y: y,
                },
            });
        }
    }
    bbox
}

/// Center-to-center bbox normalization: maps reference coordinates to render
/// coordinates, with independent x/y scale and no rotation.
///
/// A zero-span axis is only normalized when both bboxes share it (mapping
/// one coordinate to one coordinate, no scale needed). If only one bbox has
/// zero span on an axis, no honest scale exists and `None` is returned.
fn bbox_alignment(reference: Bbox, render: Bbox) -> Option<AlignmentMatrix> {
    let reference_span_x = reference.max_x as f64 - reference.min_x as f64;
    let reference_span_y = reference.max_y as f64 - reference.min_y as f64;
    let render_span_x = render.max_x as f64 - render.min_x as f64;
    let render_span_y = render.max_y as f64 - render.min_y as f64;
    let scale_x = axis_scale(reference_span_x, render_span_x)?;
    let scale_y = axis_scale(reference_span_y, render_span_y)?;
    let reference_center_x = f64::midpoint(reference.min_x as f64, reference.max_x as f64);
    let reference_center_y = f64::midpoint(reference.min_y as f64, reference.max_y as f64);
    let render_center_x = f64::midpoint(render.min_x as f64, render.max_x as f64);
    let render_center_y = f64::midpoint(render.min_y as f64, render.max_y as f64);
    Some(AlignmentMatrix {
        row0: [scale_x, 0.0, render_center_x - scale_x * reference_center_x],
        row1: [0.0, scale_y, render_center_y - scale_y * reference_center_y],
    })
}

/// One axis scale: both spans positive → ratio; both zero → center-only 1.0;
/// exactly one zero → no honest scale (`None`).
fn axis_scale(reference_span: f64, render_span: f64) -> Option<f64> {
    match (reference_span > 0.0, render_span > 0.0) {
        (true, true) => Some(render_span / reference_span),
        (false, false) => Some(1.0),
        (true, false) | (false, true) => None,
    }
}

/// Nearest-neighbor sample of the render mask onto the reference grid, only
/// inside `reference_bbox`; cells outside it stay false.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // round() yields integral finite non-negative coordinates, bounds checked next
fn align_render_to_reference(
    reference_resolution: Resolution,
    reference_bbox: Bbox,
    render: Mask<'_>,
    alignment: AlignmentMatrix,
) -> Vec<bool> {
    let total = reference_resolution.pixel_count().unwrap_or(0);
    let mut aligned = vec![false; total];
    for y in reference_bbox.min_y..=reference_bbox.max_y {
        for x in reference_bbox.min_x..=reference_bbox.max_x {
            let (render_x, render_y) = alignment.apply(x as f64, y as f64);
            let render_x = render_x.round();
            let render_y = render_y.round();
            if !render_x.is_finite() || !render_y.is_finite() || render_x < 0.0 || render_y < 0.0 {
                continue;
            }
            let render_x = render_x as usize;
            let render_y = render_y as usize;
            if render_x >= render.resolution.width || render_y >= render.resolution.height {
                continue;
            }
            let render_index = render_y * render.resolution.width + render_x;
            let reference_index = y * reference_resolution.width + x;
            if let (Some(&on), Some(slot)) = (
                render.pixels.get(render_index),
                aligned.get_mut(reference_index),
            ) {
                *slot = on;
            }
        }
    }
    aligned
}

/// 4-connected boundary pixels of a mask.
fn contour_points(pixels: &[bool], resolution: Resolution) -> Vec<(usize, usize)> {
    let mut points = Vec::new();
    if resolution.width == 0 || resolution.height == 0 {
        return points;
    }
    for y in 0..resolution.height {
        for x in 0..resolution.width {
            let index = y * resolution.width + x;
            if pixels.get(index).copied() != Some(true) {
                continue;
            }
            let on_boundary = x == 0
                || y == 0
                || x + 1 == resolution.width
                || y + 1 == resolution.height
                || pixels.get(index - 1).copied() != Some(true)
                || pixels.get(index + 1).copied() != Some(true)
                || pixels.get(index - resolution.width).copied() != Some(true)
                || pixels.get(index + resolution.width).copied() != Some(true);
            if on_boundary {
                points.push((x, y));
            }
        }
    }
    points
}

/// Squared Euclidean nearest distance from one point to a contour point set.
// ponytail: O(|A|·|B|) nearest-contour scan; revisit with a distance
// transform only if masks grow past harness fixtures.
fn nearest_distance_sq(point: (usize, usize), contour: &[(usize, usize)]) -> f64 {
    let mut best = f64::INFINITY;
    for &(other_x, other_y) in contour {
        let dx = point.0 as f64 - other_x as f64;
        let dy = point.1 as f64 - other_y as f64;
        let distance_sq = dx * dx + dy * dy;
        if distance_sq < best {
            best = distance_sq;
        }
    }
    best
}

/// Mean nearest-contour distance from `from` to `to`, in pixels; `None` when
/// either contour is empty (an empty contour never reads as a perfect match).
fn mean_nearest_distance(from: &[(usize, usize)], to: &[(usize, usize)]) -> Option<f64> {
    if from.is_empty() || to.is_empty() {
        return None;
    }
    let total: f64 = from
        .iter()
        .map(|&point| nearest_distance_sq(point, to).sqrt())
        .sum();
    Some(total / from.len() as f64)
}

/// Fraction of `from` points within `tau_sq` of `to`; `None` when either
/// contour is empty.
fn fraction_within(from: &[(usize, usize)], to: &[(usize, usize)], tau_sq: f64) -> Option<f64> {
    if from.is_empty() || to.is_empty() {
        return None;
    }
    let matched = from
        .iter()
        .filter(|&&point| nearest_distance_sq(point, to) <= tau_sq)
        .count();
    Some(matched as f64 / from.len() as f64)
}

/// Record a rejection once without duplicates; reports sort by stable code.
fn push_rejection(rejections: &mut Vec<SilhouetteReject>, code: SilhouetteReject) {
    if !rejections.contains(&code) {
        rejections.push(code);
    }
}

/// Estimator identity pinned to an estimated map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EstimatorPin {
    id: String,
    version: String,
}

impl EstimatorPin {
    /// Build a non-empty estimator pin, or return the named rejection.
    pub fn new(id: &str, version: &str) -> Result<Self, SilhouetteReject> {
        if id.trim().is_empty() || version.trim().is_empty() {
            return Err(SilhouetteReject::MissingEstimatorPin);
        }
        Ok(Self {
            id: id.to_owned(),
            version: version.to_owned(),
        })
    }

    /// Estimator identifier.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Estimator version or immutable pin.
    pub fn version(&self) -> &str {
        &self.version
    }

    fn is_valid(&self) -> bool {
        !self.id.trim().is_empty() && !self.version.trim().is_empty()
    }
}

/// An estimated map admitted to the pipeline: its own sha256 plus the
/// estimator pin travel with it as a first-class artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EstimatedMap {
    sha256: String,
    estimator_pin: EstimatorPin,
}

impl EstimatedMap {
    /// Build an estimated-map artifact, or return the named rejection.
    /// Revalidates the estimator pin so an empty pin cannot enter the artifact.
    pub fn new(sha256: &str, estimator_pin: EstimatorPin) -> Result<Self, SilhouetteReject> {
        if sha256.trim().is_empty() {
            return Err(SilhouetteReject::MissingMapSha256);
        }
        if !estimator_pin.is_valid() {
            return Err(SilhouetteReject::MissingEstimatorPin);
        }
        Ok(Self {
            sha256: sha256.to_owned(),
            estimator_pin,
        })
    }

    /// Digest of the estimated map bytes.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// Estimator identity that produced the map.
    pub fn estimator_pin(&self) -> &EstimatorPin {
        &self.estimator_pin
    }
}
