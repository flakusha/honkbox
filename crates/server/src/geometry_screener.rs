//! Pure geometry screener metrics (FEAT-geometry-screener-metrics).
//!
//! This module MEASURES geometry; it never judges it. There is no corpus of
//! accepted models yet, so no threshold and no pass/fail verdict is defined
//! here — every output is a number or a named rejection, and the corpus work
//! is what will turn measurements into bounds later.
//!
//! The module is pure: no I/O, no globals, no mutation of its inputs. Any
//! input — empty arrays, out-of-range indices, NaN/Inf coordinates,
//! degenerate triangles — yields measurements and named rejections, never a
//! panic. Every rejection code is owned by this module; the model-format
//! gate's `ModelReject` enum is deliberately not reused, because these codes
//! describe geometry and not a file container.
//!
//! The metric names below are the contract: `docs/decisions/geometry-screener-metrics.md`
//! names exactly these fields and nothing else.
//!
//! Wired through the model-format gate: the bounded GLB geometry decoder
//! (`model_formats/geometry.rs`) decodes POSITION + triangle indices and
//! calls [`screen`] on the blender ingest seam
//! (`routes/blender.rs::validate_input_artifact`), which persists the
//! measurements and rejection codes in the validation sidecar.

use std::collections::HashMap;

/// Named rejection codes produced by [`screen`].
///
/// Each variant names one measured violation. The codes are stable strings so
/// a caller can log them without depending on the enum layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum GeometryReject {
    /// A coordinate is NaN.
    NanCoordinate,
    /// A coordinate is infinite.
    InfiniteCoordinate,
    /// A triangle references a vertex index that does not exist.
    IndexOutOfRange,
    /// The index list ends with one or two indices that form no triangle.
    DanglingIndex,
    /// A triangle repeats a vertex or encloses zero area.
    DegenerateTriangle,
    /// An edge is shared by three or more triangles.
    NonManifoldEdge,
}

impl GeometryReject {
    /// The stable wire/code name of this rejection.
    pub fn code(self) -> &'static str {
        match self {
            Self::NanCoordinate => "geometry_nan_coordinate",
            Self::InfiniteCoordinate => "geometry_infinite_coordinate",
            Self::IndexOutOfRange => "geometry_index_out_of_range",
            Self::DanglingIndex => "geometry_dangling_index",
            Self::DegenerateTriangle => "geometry_degenerate_triangle",
            Self::NonManifoldEdge => "geometry_non_manifold_edge",
        }
    }
}

impl std::fmt::Display for GeometryReject {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.code())
    }
}

/// Axis-aligned bounding box of the finite coordinates.
///
/// `None` when there is no finite coordinate to bound (empty mesh, or every
/// coordinate non-finite).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundingBox {
    /// Per-axis minimum of the finite coordinates.
    pub min: [f64; 3],
    /// Per-axis maximum of the finite coordinates.
    pub max: [f64; 3],
}

/// Every measurement the screener reports.
///
/// Field names are the metric names; `docs/decisions/geometry-screener-metrics.md`
/// lists exactly these.
#[derive(Debug, Clone, PartialEq)]
pub struct GeometryMetrics {
    /// Axis-aligned bounds of the finite coordinates.
    pub bounding_box: Option<BoundingBox>,
    /// Number of coordinates that are NaN.
    pub nan_coordinate_count: usize,
    /// Number of coordinates that are infinite.
    pub infinite_coordinate_count: usize,
    /// Smallest vertex index referenced by any triangle.
    pub min_referenced_index: Option<u32>,
    /// Largest vertex index referenced by any triangle.
    pub max_referenced_index: Option<u32>,
    /// Number of triangle corners whose vertex index is out of range.
    pub out_of_range_index_count: usize,
    /// Number of edges incident to exactly one triangle (mesh boundary).
    pub boundary_edge_count: usize,
    /// Number of edges incident to exactly two triangles.
    pub manifold_edge_count: usize,
    /// Number of edges incident to three or more triangles.
    pub non_manifold_edge_count: usize,
    /// Number of triangles that repeat a vertex or enclose zero area.
    pub degenerate_triangle_count: usize,
}

/// The result of screening one mesh: measurements plus named rejections.
#[derive(Debug, Clone, PartialEq)]
pub struct GeometryScreening {
    /// The measurements.
    pub metrics: GeometryMetrics,
    /// The named violations found, deduplicated and sorted by code.
    pub rejections: Vec<GeometryReject>,
}

/// Screen a mesh: positions plus triangle indices.
///
/// Pure and panic-free: an empty mesh, out-of-range indices, NaN/Inf
/// coordinates and degenerate triangles all produce measurements and named
/// rejections. No threshold is applied — the caller decides what the numbers
/// mean once a corpus exists.
#[allow(clippy::many_single_char_names)] // a, b, c are the triangle corners; u, v its edge vectors
pub fn screen(positions: &[[f64; 3]], indices: &[u32]) -> GeometryScreening {
    let mut metrics = GeometryMetrics {
        bounding_box: None,
        nan_coordinate_count: 0,
        infinite_coordinate_count: 0,
        min_referenced_index: None,
        max_referenced_index: None,
        out_of_range_index_count: 0,
        boundary_edge_count: 0,
        manifold_edge_count: 0,
        non_manifold_edge_count: 0,
        degenerate_triangle_count: 0,
    };
    let mut rejections: Vec<GeometryReject> = Vec::new();

    // Bounding box and non-finite presence.
    let (bounding_box, nan_coordinate_count, infinite_coordinate_count) =
        measure_coordinates(positions);
    metrics.bounding_box = bounding_box;
    metrics.nan_coordinate_count = nan_coordinate_count;
    metrics.infinite_coordinate_count = infinite_coordinate_count;
    if nan_coordinate_count > 0 {
        push_rejection(&mut rejections, GeometryReject::NanCoordinate);
    }
    if infinite_coordinate_count > 0 {
        push_rejection(&mut rejections, GeometryReject::InfiniteCoordinate);
    }

    // A trailing incomplete triangle is a named violation, not a silent
    // drop: the index list must be whole triangles.
    if !indices.len().is_multiple_of(3) {
        push_rejection(&mut rejections, GeometryReject::DanglingIndex);
    }

    // Index range and edge incidence, per triangle.
    let mut edge_counts: HashMap<(u32, u32), usize> = HashMap::new();
    let vertex_count = u32::try_from(positions.len()).unwrap_or(u32::MAX);
    for triangle in indices.as_chunks::<3>().0 {
        let (a, b, c) = (triangle[0], triangle[1], triangle[2]);

        let mut in_range = true;
        for index in [a, b, c] {
            if index >= vertex_count {
                metrics.out_of_range_index_count += 1;
                in_range = false;
                push_rejection(&mut rejections, GeometryReject::IndexOutOfRange);
            }
            metrics.min_referenced_index = Some(match metrics.min_referenced_index {
                Some(current) => current.min(index),
                None => index,
            });
            metrics.max_referenced_index = Some(match metrics.max_referenced_index {
                Some(current) => current.max(index),
                None => index,
            });
        }

        // Degenerate triangle: repeated vertex, or zero enclosed area.
        let repeats_vertex = a == b || b == c || a == c;
        let mut zero_area = false;
        if in_range && !repeats_vertex {
            let (pa, pb, pc) = (
                positions[a as usize],
                positions[b as usize],
                positions[c as usize],
            );
            let u = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
            let v = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
            let cross = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            zero_area = cross[0] == 0.0 && cross[1] == 0.0 && cross[2] == 0.0;
        }
        let is_degenerate = repeats_vertex || zero_area;
        if is_degenerate {
            metrics.degenerate_triangle_count += 1;
            push_rejection(&mut rejections, GeometryReject::DegenerateTriangle);
        }

        // Edge incidence: only triangles whose corners all exist and which are
        // not degenerate contribute — a degenerate triangle's edges are not
        // real mesh edges.
        if !in_range || is_degenerate {
            continue;
        }
        for (from, to) in [(a, b), (b, c), (c, a)] {
            let key = if from <= to { (from, to) } else { (to, from) };
            *edge_counts.entry(key).or_insert(0) += 1;
        }
    }

    for count in edge_counts.values() {
        match count {
            1 => metrics.boundary_edge_count += 1,
            2 => metrics.manifold_edge_count += 1,
            _ => {
                metrics.non_manifold_edge_count += 1;
                push_rejection(&mut rejections, GeometryReject::NonManifoldEdge);
            }
        }
    }

    rejections.sort();
    GeometryScreening {
        metrics,
        rejections,
    }
}

/// Measure the coordinate stream: the bounding box of the finite
/// coordinates, the NaN count and the infinite count.
fn measure_coordinates(positions: &[[f64; 3]]) -> (Option<BoundingBox>, usize, usize) {
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    let mut has_finite = false;
    let mut nan_coordinate_count = 0usize;
    let mut infinite_coordinate_count = 0usize;
    for position in positions {
        for axis in 0..3 {
            let value = position[axis];
            if value.is_nan() {
                nan_coordinate_count += 1;
            } else if value.is_finite() {
                has_finite = true;
                if value < min[axis] {
                    min[axis] = value;
                }
                if value > max[axis] {
                    max[axis] = value;
                }
            } else {
                infinite_coordinate_count += 1;
            }
        }
    }
    let bounding_box = has_finite.then_some(BoundingBox { min, max });
    (
        bounding_box,
        nan_coordinate_count,
        infinite_coordinate_count,
    )
}

/// Record a rejection once, keeping the list deduplicated and ordered.
fn push_rejection(rejections: &mut Vec<GeometryReject>, code: GeometryReject) {
    if !rejections.contains(&code) {
        rejections.push(code);
    }
}
