//! Bounded GLB geometry decode + screener hand-off
//! ([FEAT-geometry-screener-metrics] route wiring).
//!
//! The accessor gate (`glb_accessors`) proves the accessor TABLES; this
//! module decodes the two data streams the screener needs — the
//! POSITION vec3-f32 stream of the first usable triangle primitive and
//! its triangle-index stream — out of the already-validated BIN chunk,
//! then hands them to [`geometry_screener::screen`].
//!
//! Bounds before bytes: every offset, stride, count and span is checked
//! against the bufferView and BIN chunk lengths (and the container
//! budgets, the same `TooLarge` vocabulary the rest of the gate uses)
//! BEFORE any slice is taken or any buffer allocated. Every failure is a
//! named existing [`ModelReject`] — the admission vocabulary and its wire
//! codes are unchanged.
//!
//! Honesty: a GLB with no decodable triangle mesh (no BIN chunk, no
//! meshes, a non-triangle mode, no POSITION, sparse/normalized accessors)
//! yields `Ok(None)` — nothing decoded, never a fabricated pass.
//! Screening rejections are measurements, not verdicts: they never reject
//! the artifact (the ticket's non-goal).

use serde_json::{Map, Value};

// The crate-root `ContainerLimits` is only reachable when the whole bin
// module tree is present; the harnesses that include `model_formats.rs`
// standalone still get it via the relative facade re-export below.
use crate::container::ContainerLimits;

use super::common::ModelReject;

// The pure screener is included RELATIVELY — not via the crate root — so
// every `#[path]` harness that compiles `model_formats`, with or without
// the full bin module tree, gets the same decoder + screener pair.
#[path = "../geometry_screener.rs"]
mod geometry_screener;

/// The glTF componentType ids this decoder reads.
const FLOAT: u64 = 5126;
const U8: u64 = 5121;
const U16: u64 = 5123;
const U32: u64 = 5125;

/// Decode and screen the first usable triangle mesh of an already
/// container- and document-valid GLB. `Ok(None)` = nothing decoded.
pub(super) fn screen_glb(
    bytes: &[u8],
    limits: ContainerLimits,
) -> Result<Option<Value>, ModelReject> {
    let Some(chunks) = chunks(bytes) else {
        return Err(ModelReject::HeaderInvalid {
            detail: "the glb chunk table is unreadable".to_owned(),
        });
    };
    let Some(bin) = chunks.bin else {
        return Ok(None);
    };
    // The JSON chunk is padded to a four-byte boundary: trim spaces and
    // NUL padding before parsing (the same rule glb_doc applies).
    let end = chunks
        .json
        .iter()
        .rposition(|&byte| byte != b' ' && byte != 0)
        .map_or(0, |idx| idx + 1);
    let parsed = serde_json::from_slice::<Value>(&chunks.json[..end]).ok();
    let root =
        parsed
            .as_ref()
            .and_then(Value::as_object)
            .ok_or_else(|| ModelReject::HeaderInvalid {
                detail: "the glb JSON chunk does not parse".to_owned(),
            })?;
    let views = buffer_views(root, bin)?;
    let Some(prim) = triangle_primitive(root) else {
        return Ok(None);
    };
    let Some(pos_index) = prim
        .get("attributes")
        .and_then(Value::as_object)
        .and_then(|attributes| attributes.get("POSITION"))
        .and_then(Value::as_u64)
    else {
        return Ok(None);
    };
    let positions = read_positions(root, &views, bin, limits, pos_index)?;
    let indices = match prim.get("indices").and_then(Value::as_u64) {
        // Non-indexed triangles: every vertex is a corner, in order.
        None => (0..positions.len())
            .map(|step| u32::try_from(step).map_err(|_| index_budget(positions.len())))
            .collect::<Result<Vec<_>, _>>()?,
        Some(index) => read_indices(root, &views, bin, limits, index)?,
    };
    let screening = geometry_screener::screen(&positions, &indices);
    Ok(Some(record(positions.len(), indices.len() / 3, &screening)))
}

/// The JSON chunk slice and the BIN chunk slice, re-walked from the
/// container bytes (the same four-byte-boundary rule the container walk
/// applies).
struct Chunks<'a> {
    json: &'a [u8],
    bin: Option<&'a [u8]>,
}

fn chunks(bytes: &[u8]) -> Option<Chunks<'_>> {
    if bytes.len() < 12 {
        return None;
    }
    let total = usize::try_from(u32::from_le_bytes(bytes[8..12].try_into().ok()?)).ok()?;
    let mut offset = 12usize;
    let mut json = None;
    let mut bin = None;
    while offset + 8 <= total {
        let len = usize::try_from(u32::from_le_bytes(
            bytes.get(offset..offset + 4)?.try_into().ok()?,
        ))
        .ok()?;
        let chunk_type = u32::from_le_bytes(bytes.get(offset + 4..offset + 8)?.try_into().ok()?);
        let start = offset.checked_add(8)?;
        let end = start.checked_add(len)?;
        if end > bytes.len() {
            return None;
        }
        if json.is_none() {
            json = bytes.get(start..end);
        } else if chunk_type == 0x004E_4942 && bin.is_none() {
            bin = bytes.get(start..end);
        }
        offset = start.checked_add(len.div_ceil(4) * 4)?;
    }
    Some(Chunks { json: json?, bin })
}

/// One validated bufferView, resolved against the BIN chunk: the absolute
/// `[start, end)` byte range inside the chunk and the declared stride.
struct View {
    start: usize,
    end: usize,
    stride: Option<usize>,
}

/// Resolve every bufferView against the BIN chunk BEFORE any accessor is
/// read: a view that spans past the chunk (or overflows its own
/// arithmetic) is an out-of-bounds verdict, not a slice.
fn buffer_views(root: &Map<String, Value>, bin: &[u8]) -> Result<Vec<View>, ModelReject> {
    let rows = root
        .get("bufferViews")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut views = Vec::with_capacity(rows.len());
    for (index, view) in rows.iter().enumerate() {
        let row = view
            .as_object()
            .ok_or_else(|| invalid_at("bufferViews", index, " is not a JSON object"))?;
        let offset = row.get("byteOffset").map_or(Ok(0), |value| {
            value.as_u64().ok_or_else(|| {
                invalid_at(
                    "bufferViews",
                    index,
                    ".byteOffset is not a non-negative integer",
                )
            })
        })?;
        let length = row
            .get("byteLength")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                invalid_at(
                    "bufferViews",
                    index,
                    ".byteLength is not a non-negative integer",
                )
            })?;
        let start = usize::try_from(offset)
            .map_err(|_| too_large(offset, u64::try_from(bin.len()).unwrap_or(u64::MAX)))?;
        let end = start
            .checked_add(usize::try_from(length).unwrap_or(usize::MAX))
            .ok_or_else(|| too_large(length, u64::try_from(bin.len()).unwrap_or(u64::MAX)))?;
        if end > bin.len() {
            return Err(out_of_bounds(format!(
                "bufferViews[{index}] spans bytes {start}..{end} past the {}-byte BIN chunk",
                bin.len()
            )));
        }
        let stride = row
            .get("byteStride")
            .and_then(Value::as_u64)
            .map(|stride| usize::try_from(stride).unwrap_or(usize::MAX));
        views.push(View { start, end, stride });
    }
    Ok(views)
}

/// The first primitive this decoder can honestly read: `mode` 4 (or the
/// spec default), a POSITION reference, and accessors without a `sparse`
/// overlay or a `normalized` flag (this decoder links no overlay solver).
fn triangle_primitive(root: &Map<String, Value>) -> Option<&Map<String, Value>> {
    let accessors = root.get("accessors")?.as_array()?;
    let readable = |index: Option<u64>| {
        index
            .and_then(|index| usize::try_from(index).ok())
            .and_then(|index| accessors.get(index))
            .and_then(Value::as_object)
            .is_some_and(|row| {
                row.get("sparse").is_none() && row.get("normalized") != Some(&Value::Bool(true))
            })
    };
    for mesh in root.get("meshes")?.as_array()? {
        for prim in mesh.get("primitives")?.as_array()? {
            let mode = prim.get("mode").and_then(Value::as_u64).unwrap_or(4);
            let pos_index = prim
                .get("attributes")
                .and_then(Value::as_object)
                .and_then(|attributes| attributes.get("POSITION"))
                .and_then(Value::as_u64);
            let indices = prim.get("indices").and_then(Value::as_u64);
            // A PRESENT indices accessor must be readable too, or
            // `decoded: true` would overstate what was actually read.
            if mode == 4 && readable(pos_index) && indices.is_none_or(|index| readable(Some(index)))
            {
                return prim.as_object();
            }
        }
    }
    None
}

/// Read one accessor stream's bounds and return the byte position of
/// element 0, the element count and the element stride — every bound
/// proved against `views`/`bin`/`limits` BEFORE any allocation.
fn accessor_span(
    root: &Map<String, Value>,
    views: &[View],
    bin: &[u8],
    limits: ContainerLimits,
    key: &str,
    index: u64,
    element_bytes: u64,
) -> Result<(usize, u64, usize), ModelReject> {
    let row = accessor_row(root, key, index)?;
    let count = row
        .get("count")
        .and_then(Value::as_u64)
        .filter(|&count| count >= 1)
        .ok_or_else(|| invalid_at(key, index, ".count is missing, zero or not an integer"))?;
    if count > limits.max_entries {
        return Err(too_large(count, limits.max_entries));
    }
    let view_index = row
        .get("bufferView")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            invalid_at(
                key,
                index,
                ".bufferView is missing or not a non-negative integer",
            )
        })?;
    let view = views
        .get(usize::try_from(view_index).unwrap_or(usize::MAX))
        .ok_or_else(|| {
            out_of_bounds(format!(
                "{key} accessor {index} names bufferView {view_index} ({} declared)",
                views.len()
            ))
        })?;
    let offset = row.get("byteOffset").map_or(Ok(0), |value| {
        value
            .as_u64()
            .ok_or_else(|| invalid_at(key, index, ".byteOffset is not a non-negative integer"))
    })?;
    let stride = view
        .stride
        .unwrap_or(usize::try_from(element_bytes).unwrap_or(usize::MAX));
    let span = count
        .checked_sub(1)
        .and_then(|last| last.checked_mul(u64::try_from(stride).unwrap_or(u64::MAX)))
        .and_then(|tail| tail.checked_add(element_bytes));
    let span = span.ok_or_else(|| too_large(count, limits.max_entries))?;
    if span > limits.max_entry_bytes {
        return Err(too_large(span, limits.max_entry_bytes));
    }
    let offset = usize::try_from(offset)
        .map_err(|_| too_large(offset, u64::try_from(bin.len()).unwrap_or(u64::MAX)))?;
    // The END of the accessor span inside the BIN chunk: element 0 sits
    // at `view.start + offset`, the whole stream ends `span` bytes later.
    let end = view
        .start
        .checked_add(offset)
        .and_then(|from| from.checked_add(usize::try_from(span).unwrap_or(usize::MAX)));
    let end = end.ok_or_else(|| too_large(span, u64::try_from(bin.len()).unwrap_or(u64::MAX)))?;
    if end > view.end || end > bin.len() {
        return Err(out_of_bounds(format!(
            "{key} accessor {index} spans past its bufferView (view bytes {}..{}, \
             accessor offset {offset}, count {count}, stride {stride})",
            view.start, view.end
        )));
    }
    Ok((view.start + offset, count, stride))
}

/// The POSITION accessor row, confirmed VEC3 f32 (the accessor gate
/// already proved this; a drift here is named, never decoded wrongly).
fn position_row(root: &Map<String, Value>, index: u64) -> Result<(), ModelReject> {
    let row = accessor_row(root, "POSITION", index)?;
    let matches = row.get("componentType").and_then(Value::as_u64) == Some(FLOAT)
        && row.get("type").and_then(Value::as_str) == Some("VEC3");
    if matches {
        Ok(())
    } else {
        Err(ModelReject::AccessorInvalid {
            detail: format!(
                "POSITION accessor {index} is not a VEC3 f32 accessor (this decoder reads \
                 POSITION f32 only)"
            ),
        })
    }
}

fn read_positions(
    root: &Map<String, Value>,
    views: &[View],
    bin: &[u8],
    limits: ContainerLimits,
    index: u64,
) -> Result<Vec<[f64; 3]>, ModelReject> {
    position_row(root, index)?;
    let (base, count, stride) = accessor_span(root, views, bin, limits, "POSITION", index, 12)?;
    let mut positions = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
    for step in 0..count {
        let at = base + usize::try_from(step).unwrap_or(usize::MAX) * stride;
        let mut point = [0.0_f64; 3];
        for (lane, slot) in point.iter_mut().enumerate() {
            let bytes = bin.get(at + lane * 4..at + lane * 4 + 4).ok_or_else(|| {
                out_of_bounds(format!("POSITION accessor {index} element {step}"))
            })?;
            *slot = f64::from(f32::from_le_bytes(bytes.try_into().expect("4 bytes")));
        }
        positions.push(point);
    }
    Ok(positions)
}

/// The triangle-index stream: SCALAR u8/u16/u32 widened to u32.
fn read_indices(
    root: &Map<String, Value>,
    views: &[View],
    bin: &[u8],
    limits: ContainerLimits,
    index: u64,
) -> Result<Vec<u32>, ModelReject> {
    let component = accessor_row(root, "indices", index)?
        .get("componentType")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid_at("indices", index, ".componentType is missing"))?;
    let width: usize = match component {
        U8 => 1,
        U16 => 2,
        U32 => 4,
        _ => {
            return Err(ModelReject::AccessorInvalid {
                detail: format!(
                    "indices accessor {index}.componentType is not one of 5121, 5123, 5125"
                ),
            });
        }
    };
    let (base, count, stride) = accessor_span(
        root,
        views,
        bin,
        limits,
        "indices",
        index,
        u64::try_from(width).unwrap_or(u64::MAX),
    )?;
    let mut indices = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
    for step in 0..count {
        let at = base + usize::try_from(step).unwrap_or(usize::MAX) * stride;
        let bytes = bin
            .get(at..at + width)
            .ok_or_else(|| out_of_bounds(format!("indices accessor {index} element {step}")))?;
        let raw = match width {
            1 => u32::from(bytes[0]),
            2 => u32::from(u16::from_le_bytes(bytes.try_into().expect("2 bytes"))),
            _ => u32::from_le_bytes(bytes.try_into().expect("4 bytes")),
        };
        indices.push(raw);
    }
    Ok(indices)
}

/// One `accessors` row by index.
fn accessor_row<'a>(
    root: &'a Map<String, Value>,
    key: &str,
    index: u64,
) -> Result<&'a Map<String, Value>, ModelReject> {
    root.get("accessors")
        .and_then(Value::as_array)
        .and_then(|rows| rows.get(usize::try_from(index).ok()?))
        .and_then(Value::as_object)
        .ok_or_else(|| out_of_bounds(format!("{key} accessor {index} is out of range")))
}

fn invalid_at(key: &str, index: impl std::fmt::Display, detail: &str) -> ModelReject {
    ModelReject::AccessorInvalid {
        detail: format!("{key}[{index}]{detail}"),
    }
}

fn out_of_bounds(detail: String) -> ModelReject {
    ModelReject::AccessorOutOfBounds { detail }
}

fn too_large(found: u64, limit: u64) -> ModelReject {
    ModelReject::TooLarge { limit, found }
}

fn index_budget(count: usize) -> ModelReject {
    too_large(
        u64::try_from(count).unwrap_or(u64::MAX),
        u64::from(u32::MAX),
    )
}

/// The sidecar `geometry_screening` section: decode facts, the ten
/// metrics, and the named rejection codes — READ back here and
/// serialized, never dropped, so the rejection vocabulary stays live.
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

    fn limits() -> ContainerLimits {
        ContainerLimits {
            max_entries: u64::MAX,
            max_entry_bytes: u64::MAX,
            max_total_bytes: u64::MAX,
        }
    }

    fn chunk(bytes: &[u8], kind: [u8; 4]) -> Vec<u8> {
        let mut out = u32::try_from(bytes.len())
            .expect("chunk fits")
            .to_le_bytes()
            .to_vec();
        out.extend_from_slice(&kind);
        out.extend_from_slice(bytes);
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
        out
    }

    /// A minimal GLB: padded JSON chunk + an optional BIN chunk.
    fn glb(json: &serde_json::Value, bin: &[u8]) -> Vec<u8> {
        let mut json_bytes = json.to_string().into_bytes();
        while !json_bytes.len().is_multiple_of(4) {
            json_bytes.push(0);
        }
        let mut out = b"glTF".to_vec();
        out.extend_from_slice(&2u32.to_le_bytes());
        // 12-byte header + JSON chunk (header + padded data) + BIN chunk.
        let total = 12 + 8 + json_bytes.len() + usize::from(!bin.is_empty()) * (8 + bin.len());
        out.extend_from_slice(&u32::try_from(total).expect("glb fits").to_le_bytes());
        out.extend_from_slice(&chunk(&json_bytes, *b"JSON"));
        if !bin.is_empty() {
            out.extend_from_slice(&chunk(bin, *b"BIN\0"));
        }
        out
    }

    /// A closed tetrahedron: 4 vertices, 4 closed triangles (every edge
    /// shared by exactly two triangles).
    fn tetra() -> (serde_json::Value, Vec<u8>) {
        let positions: [[f32; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let indices: [u32; 12] = [0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2];
        let mut bin = Vec::new();
        for point in &positions {
            for lane in point {
                bin.extend_from_slice(&lane.to_le_bytes());
            }
        }
        for index in &indices {
            bin.extend_from_slice(&index.to_le_bytes());
        }
        let doc = serde_json::json!({
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": 96}],
            "bufferViews": [
                {"buffer": 0, "byteLength": 48},
                {"buffer": 0, "byteOffset": 48, "byteLength": 48},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5125, "count": 12, "type": "SCALAR"},
            ],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        });
        (doc, bin)
    }

    fn screened(doc: &serde_json::Value, bin: &[u8]) -> Result<Option<Value>, ModelReject> {
        screen_glb(&glb(doc, bin), limits())
    }

    #[test]
    fn a_closed_mesh_decodes_and_measures() {
        let (doc, bin) = tetra();
        let record = screened(&doc, &bin)
            .expect("decodes")
            .expect("mesh decoded");
        assert_eq!(record["decoded"], true);
        assert_eq!(record["vertex_count"], 4);
        assert_eq!(record["triangle_count"], 4);
        assert_eq!(
            record["metrics"]["bounding_box"]["min"],
            serde_json::json!([0.0, 0.0, 0.0])
        );
        assert_eq!(
            record["metrics"]["bounding_box"]["max"],
            serde_json::json!([1.0, 1.0, 1.0])
        );
        assert_eq!(record["metrics"]["manifold_edge_count"], 6);
        assert_eq!(record["metrics"]["boundary_edge_count"], 0);
        assert_eq!(record["metrics"]["degenerate_triangle_count"], 0);
        let rejections = record["rejections"].as_array().expect("rejections");
        assert!(rejections.is_empty(), "{rejections:?}");
    }

    #[test]
    fn no_bin_chunk_decodes_nothing() {
        let doc = serde_json::json!({"asset": {"version": "2.0"}});
        assert_eq!(screened(&doc, &[]), Ok(None));
    }

    #[test]
    fn a_mesh_without_triangles_decodes_nothing() {
        let (mut doc, bin) = tetra();
        doc["meshes"][0]["primitives"][0]["mode"] = serde_json::json!(5);
        assert_eq!(screened(&doc, &bin), Ok(None));
    }

    #[test]
    fn a_sparse_position_accessor_decodes_nothing() {
        let (mut doc, bin) = tetra();
        doc["accessors"][0]["sparse"] = serde_json::json!({});
        assert_eq!(screened(&doc, &bin), Ok(None));
    }

    #[test]
    fn a_sparse_index_accessor_decodes_nothing() {
        let (mut doc, bin) = tetra();
        doc["accessors"][1]["sparse"] = serde_json::json!({});
        assert_eq!(screened(&doc, &bin), Ok(None));
    }

    #[test]
    fn a_bin_span_past_the_chunk_is_named() {
        let (mut doc, bin) = tetra();
        // The index view now declares bytes the BIN chunk does not hold.
        doc["bufferViews"][1]["byteLength"] = serde_json::json!(64);
        let err = screened(&doc, &bin).expect_err("span is named");
        assert_eq!(err.code(), "model_accessor_out_of_bounds");
    }

    #[test]
    fn an_out_of_range_index_accessor_reference_decodes_nothing() {
        let (mut doc, bin) = tetra();
        // An unreadable indices accessor skips the whole primitive: the
        // decoder never claims a mesh it did not fully read.
        doc["meshes"][0]["primitives"][0]["indices"] = serde_json::json!(99);
        assert_eq!(screened(&doc, &bin), Ok(None));
    }

    #[test]
    fn an_oversized_count_hits_the_budget() {
        let (doc, bin) = tetra();
        let tight = ContainerLimits {
            max_entries: 4,
            max_entry_bytes: u64::MAX,
            max_total_bytes: u64::MAX,
        };
        let err = screen_glb(&glb(&doc, &bin), tight).expect_err("count is budgeted");
        assert_eq!(err.code(), "model_too_large");
    }

    #[test]
    fn an_out_of_range_index_is_measured_not_rejected() {
        let (mut doc, mut bin) = tetra();
        // One triangle corner points past the 4-vertex table.
        doc["accessors"][1]["count"] = serde_json::json!(12);
        let at = 48 + 4 * 4; // element 4 of the index stream
        bin[at..at + 4].copy_from_slice(&7u32.to_le_bytes());
        let record = screened(&doc, &bin)
            .expect("decodes")
            .expect("mesh decoded");
        assert_eq!(record["metrics"]["out_of_range_index_count"], 1);
        assert_eq!(record["metrics"]["max_referenced_index"], 7);
        let rejections = record["rejections"].as_array().expect("rejections");
        assert!(rejections.contains(&serde_json::json!("geometry_index_out_of_range")));
    }

    #[test]
    fn a_degenerate_triangle_is_measured_not_rejected() {
        let (doc, mut bin) = tetra();
        // Triangle 0 collapses onto the edge 0-1 (vertex 2 replaced by 1).
        let at = 48 + 4 * 2;
        bin[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
        let record = screened(&doc, &bin)
            .expect("decodes")
            .expect("mesh decoded");
        assert_eq!(record["metrics"]["degenerate_triangle_count"], 1);
        let rejections = record["rejections"].as_array().expect("rejections");
        assert!(rejections.contains(&serde_json::json!("geometry_degenerate_triangle")));
    }
}
