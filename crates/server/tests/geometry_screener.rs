//! Geometry screener metrics (FEAT-geometry-screener-metrics).
//!
//! The screener MEASURES; it does not judge. There is no corpus of accepted
//! models yet, so these tests assert measurements and named rejection codes
//! only — never a pass/fail verdict and never a threshold.
//!
//! No lib target on this binary crate, so include the module directly, the
//! same way `crates/server/tests/model_formats.rs` does.
#[path = "../src/geometry_screener.rs"]
mod geometry_screener;

use geometry_screener::{GeometryReject, screen};

/// A unit cube: 8 vertices, 12 triangles.
fn cube() -> (Vec<[f64; 3]>, Vec<u32>) {
    let positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    // Every quad of the cube split into two triangles (6 faces x 2).
    let quads = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];
    let mut indices = Vec::new();
    for [a, b, c, d] in quads {
        indices.extend_from_slice(&[a, b, c, a, c, d]);
    }
    (positions, indices)
}

#[test]
fn empty_mesh_measures_nothing_and_rejects_nothing() {
    let result = screen(&[], &[]);
    assert_eq!(result.metrics.bounding_box, None);
    assert_eq!(result.metrics.nan_coordinate_count, 0);
    assert_eq!(result.metrics.infinite_coordinate_count, 0);
    assert_eq!(result.metrics.min_referenced_index, None);
    assert_eq!(result.metrics.max_referenced_index, None);
    assert_eq!(result.metrics.out_of_range_index_count, 0);
    assert_eq!(result.metrics.boundary_edge_count, 0);
    assert_eq!(result.metrics.manifold_edge_count, 0);
    assert_eq!(result.metrics.non_manifold_edge_count, 0);
    assert_eq!(result.metrics.degenerate_triangle_count, 0);
    assert!(result.rejections.is_empty(), "{:?}", result.rejections);
}

#[test]
fn bounding_box_covers_every_finite_coordinate() {
    let positions = vec![[-1.0, 2.0, 0.0], [3.0, -4.0, 5.0], [0.5, 0.5, 0.5]];
    let result = screen(&positions, &[]);
    let box_ = result
        .metrics
        .bounding_box
        .expect("finite coordinates bound a box");
    assert_eq!(box_.min, [-1.0, -4.0, 0.0]);
    assert_eq!(box_.max, [3.0, 2.0, 5.0]);
}

#[test]
fn non_finite_coordinates_are_counted_and_named() {
    let positions = vec![
        [f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
        [1.0, 1.0, 1.0],
    ];
    let result = screen(&positions, &[]);
    assert_eq!(result.metrics.nan_coordinate_count, 1);
    assert_eq!(result.metrics.infinite_coordinate_count, 2);
    let box_ = result
        .metrics
        .bounding_box
        .expect("the finite coordinate still bounds");
    assert_eq!(box_.min, [1.0, 1.0, 1.0]);
    assert_eq!(box_.max, [1.0, 1.0, 1.0]);
    assert!(
        result.rejections.contains(&GeometryReject::NanCoordinate),
        "{:?}",
        result.rejections
    );
    assert!(
        result
            .rejections
            .contains(&GeometryReject::InfiniteCoordinate),
        "{:?}",
        result.rejections
    );
}

#[test]
fn out_of_range_indices_are_counted_and_named() {
    let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    // The third corner does not exist.
    let indices = vec![0, 1, 9];
    let result = screen(&positions, &indices);
    assert_eq!(result.metrics.out_of_range_index_count, 1);
    assert_eq!(result.metrics.min_referenced_index, Some(0));
    assert_eq!(result.metrics.max_referenced_index, Some(9));
    assert_eq!(result.rejections, vec![GeometryReject::IndexOutOfRange]);
}

#[test]
fn degenerate_triangles_are_counted_and_named() {
    let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
    // A repeated vertex, and three collinear vertices (zero area).
    let indices = vec![0, 1, 1, 0, 1, 2];
    let result = screen(&positions, &indices);
    assert_eq!(result.metrics.degenerate_triangle_count, 2);
    assert!(
        result
            .rejections
            .contains(&GeometryReject::DegenerateTriangle),
        "{:?}",
        result.rejections
    );
}

#[test]
fn edge_incidence_counts_boundary_manifold_and_non_manifold_edges() {
    // A single triangle: every edge is a boundary edge.
    let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let single = screen(&positions, &[0, 1, 2]);
    assert_eq!(single.metrics.boundary_edge_count, 3);
    assert_eq!(single.metrics.manifold_edge_count, 0);
    assert_eq!(single.metrics.non_manifold_edge_count, 0);

    // Two triangles sharing edge (0,1): that edge is manifold, the rest are
    // boundary edges.
    let quad_positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let quad = screen(&quad_positions, &[0, 1, 2, 0, 2, 3]);
    assert_eq!(quad.metrics.manifold_edge_count, 1);
    assert_eq!(quad.metrics.boundary_edge_count, 4);
    assert_eq!(quad.metrics.non_manifold_edge_count, 0);

    // Three triangles sharing edge (0,1): that edge is non-manifold.
    let fan_positions = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    let fan = screen(&fan_positions, &[0, 1, 2, 0, 1, 3, 0, 1, 4]);
    assert_eq!(fan.metrics.non_manifold_edge_count, 1);
    assert!(
        fan.rejections.contains(&GeometryReject::NonManifoldEdge),
        "{:?}",
        fan.rejections
    );
}

#[test]
fn cube_is_measured_without_any_violation() {
    let (positions, indices) = cube();
    let result = screen(&positions, &indices);
    let box_ = result.metrics.bounding_box.expect("cube bounds");
    assert_eq!(box_.min, [0.0, 0.0, 0.0]);
    assert_eq!(box_.max, [1.0, 1.0, 1.0]);
    assert_eq!(result.metrics.out_of_range_index_count, 0);
    assert_eq!(result.metrics.degenerate_triangle_count, 0);
    assert_eq!(result.metrics.non_manifold_edge_count, 0);
    assert_eq!(result.metrics.manifold_edge_count, 18);
    assert_eq!(result.metrics.boundary_edge_count, 0);
    assert!(result.rejections.is_empty(), "{:?}", result.rejections);
}

#[test]
fn rejection_codes_are_stable_names() {
    assert_eq!(
        GeometryReject::NanCoordinate.code(),
        "geometry_nan_coordinate"
    );
    assert_eq!(
        GeometryReject::InfiniteCoordinate.code(),
        "geometry_infinite_coordinate"
    );
    assert_eq!(
        GeometryReject::IndexOutOfRange.code(),
        "geometry_index_out_of_range"
    );
    assert_eq!(
        GeometryReject::DanglingIndex.code(),
        "geometry_dangling_index"
    );
    assert_eq!(
        GeometryReject::DegenerateTriangle.code(),
        "geometry_degenerate_triangle"
    );
    assert_eq!(
        GeometryReject::NonManifoldEdge.code(),
        "geometry_non_manifold_edge"
    );
}

#[test]
fn hostile_inputs_never_panic() {
    // Indices without positions, an index far beyond the vertex count, a
    // trailing partial triangle, and every coordinate non-finite.
    let result = screen(&[], &[0, 1, 2]);
    assert_eq!(result.metrics.out_of_range_index_count, 3);
    assert_eq!(result.rejections, vec![GeometryReject::IndexOutOfRange]);

    let partial = screen(&[[0.0, 0.0, 0.0]], &[0, 0]);
    assert_eq!(partial.metrics.degenerate_triangle_count, 0);
    assert_eq!(partial.rejections, vec![GeometryReject::DanglingIndex]);

    let all_non_finite = screen(&[[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]], &[]);
    assert_eq!(all_non_finite.metrics.bounding_box, None);
    assert_eq!(all_non_finite.metrics.nan_coordinate_count, 1);
    assert_eq!(all_non_finite.metrics.infinite_coordinate_count, 2);

    let huge = screen(&[[0.0, 0.0, 0.0]], &[u32::MAX, u32::MAX, u32::MAX]);
    assert_eq!(huge.metrics.out_of_range_index_count, 3);
    assert_eq!(huge.metrics.degenerate_triangle_count, 1);
}
