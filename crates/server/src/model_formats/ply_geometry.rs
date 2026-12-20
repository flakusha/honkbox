//! Bounded PLY geometry decode + screener hand-off — the follow-up named in
//! [FEAT-geometry-screener-metrics] ("ASCII-PLY decode remains future work").
//!
//! Runs AFTER the PLY header gate (`ply.rs`) has proven the header grammar
//! and the declared-count budgets: `ply_elements` re-walks the header for
//! the property NAMES and types, `ply_payload` decodes the two streams
//! the screener needs — x/y/z float-or-double vertex properties and one
//! face list property of corner indices, `ascii` and
//! `binary_little_endian` only — and the results feed
//! [`geometry_screener::screen`].
//!
//! Honesty: a PLY whose layout is not exactly this decoder's contract
//! (no x/y/z floats, no single integer face list, a list-carrying element
//! before the face data, big-endian — already refused by the gate) yields
//! `Ok(None)` — nothing decoded, never a fabricated pass. Screening
//! rejections are measurements, not verdicts: they never reject the file.

use serde_json::Value;

use super::common::ModelReject;
use super::ply_elements::{header_layout, roles};
use super::ply_payload::{decode_ascii, decode_binary};
use crate::container::ContainerLimits;

// The pure screener, included RELATIVELY like `geometry.rs` does, so every
// `#[path]` harness that compiles `model_formats` gets the same pair.
// The file is intentionally loaded twice (here and inside `geometry.rs`,
// which this lane must not modify): each copy lives under a different
// module path, which `duplicate_mod` cannot see.
#[allow(clippy::duplicate_mod)]
#[path = "../geometry_screener.rs"]
mod geometry_screener;

/// Decode and screen the first decodable mesh of an already header-valid
/// PLY. `Ok(None)` = nothing decoded (honest, not a fake pass).
pub(super) fn screen_ply(
    bytes: &[u8],
    limits: ContainerLimits,
) -> Result<Option<Value>, ModelReject> {
    let Some((header_end, ascii, elems)) = header_layout(bytes) else {
        return Ok(None);
    };
    let Some((vertex, faces)) = roles(&elems) else {
        return Ok(None);
    };
    let payload = &bytes[header_end..];
    let decoded = if ascii {
        decode_ascii(payload, &elems, vertex, faces, &limits)?
    } else {
        decode_binary(payload, &elems, vertex, faces, &limits)?
    };
    let Some((positions, indices)) = decoded else {
        return Ok(None);
    };
    let screening = geometry_screener::screen(&positions, &indices);
    Ok(Some(record(positions.len(), indices.len() / 3, &screening)))
}

/// The sidecar `geometry_screening` section — the same `record()` shape as
/// the GLB lane (`geometry.rs`), so both formats serialize identically.
fn record(
    vertex_count: usize,
    triangle_count: usize,
    screening: &geometry_screener::GeometryScreening,
) -> Value {
    let metrics = &screening.metrics;
    serde_json::json!({
        "decoded": true,
        "vertex_count": vertex_count,
        "triangle_count": triangle_count,
        "metrics": {
            "bounding_box": metrics.bounding_box.map(|bounds| serde_json::json!({
                "min": bounds.min,
                "max": bounds.max,
            })),
            "nan_coordinate_count": metrics.nan_coordinate_count,
            "infinite_coordinate_count": metrics.infinite_coordinate_count,
            "min_referenced_index": metrics.min_referenced_index,
            "max_referenced_index": metrics.max_referenced_index,
            "out_of_range_index_count": metrics.out_of_range_index_count,
            "boundary_edge_count": metrics.boundary_edge_count,
            "manifold_edge_count": metrics.manifold_edge_count,
            "non_manifold_edge_count": metrics.non_manifold_edge_count,
            "degenerate_triangle_count": metrics.degenerate_triangle_count,
        },
        "rejections": screening
            .rejections
            .iter()
            .map(|reject| reject.code())
            .collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits(max_entries: u64) -> ContainerLimits {
        ContainerLimits {
            max_entries,
            max_entry_bytes: u64::MAX,
            max_total_bytes: u64::MAX,
        }
    }

    /// A tetrahedron: 4 vertices, 4 closed triangles.
    fn tetra_ascii() -> Vec<u8> {
        b"ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\n\
property float z\nelement face 4\nproperty list uchar int vertex_indices\nend_header\n\
0 0 0\n1 0 0\n0 1 0\n0 0 1\n3 0 1 2\n3 0 3 1\n3 0 2 3\n3 1 3 2\n"
            .to_vec()
    }

    fn tetra_binary() -> Vec<u8> {
        let mut out = b"ply\nformat binary_little_endian 1.0\nelement vertex 4\n\
property double x\nproperty double y\nproperty double z\nelement face 4\n\
property list uchar uint vertex_indices\nend_header\n"
            .to_vec();
        for v in [
            [0.0f64, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ] {
            for c in v {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
        for f in [[0u8, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]] {
            out.push(3);
            for i in f {
                out.extend_from_slice(&u32::from(i).to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn ascii_tetrahedron_screens() {
        let value = screen_ply(&tetra_ascii(), limits(u64::MAX))
            .expect("decode")
            .expect("decoded");
        assert_eq!(value["decoded"], true);
        assert_eq!(value["vertex_count"], 4);
        assert_eq!(value["triangle_count"], 4);
        assert_eq!(value["metrics"]["manifold_edge_count"], 6);
        assert!(
            value["rejections"]
                .as_array()
                .expect("rejections")
                .is_empty(),
            "a closed mesh carries no rejections"
        );
    }

    #[test]
    fn binary_tetrahedron_screens() {
        let value = screen_ply(&tetra_binary(), limits(u64::MAX))
            .expect("decode")
            .expect("decoded");
        assert_eq!(value["vertex_count"], 4);
        assert_eq!(value["triangle_count"], 4);
        assert_eq!(value["metrics"]["boundary_edge_count"], 0);
    }

    #[test]
    fn truncated_ascii_payload_is_truncated() {
        let mut bytes = tetra_ascii();
        bytes.truncate(bytes.len() - 6); // drops the last face row
        assert!(matches!(
            screen_ply(&bytes, limits(u64::MAX)),
            Err(ModelReject::Truncated { .. })
        ));
    }

    #[test]
    fn truncated_binary_payload_is_truncated() {
        let mut bytes = tetra_binary();
        bytes.truncate(bytes.len() - 3);
        assert!(matches!(
            screen_ply(&bytes, limits(u64::MAX)),
            Err(ModelReject::Truncated { .. })
        ));
    }

    #[test]
    fn oversized_face_list_is_too_large() {
        let mut bytes = tetra_ascii();
        let tail = b"3 1 3 2\n";
        let at = bytes.len() - tail.len();
        bytes.splice(
            at..at + tail.len(),
            b"9 0 1 2 3 0 3 1 0 2 3\n".iter().copied(),
        );
        assert!(matches!(
            screen_ply(&bytes, limits(4)),
            Err(ModelReject::TooLarge { .. })
        ));
    }

    #[test]
    fn unknown_layout_is_none() {
        // colors-only vertex element: no x/y/z floats, so nothing decodes.
        let bytes = b"ply\nformat ascii 1.0\nelement vertex 1\nproperty uchar red\n\
property uchar green\nproperty uchar blue\nend_header\n1 2 3\n";
        assert_eq!(screen_ply(bytes, limits(u64::MAX)).expect("ok"), None);
    }
}
