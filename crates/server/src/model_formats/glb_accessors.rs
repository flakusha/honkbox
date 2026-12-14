//! The glTF accessor rules of the accessor gate: component and element
//! types, counts, alignment, bufferView spans and `sparse` overlays
//! ([FEAT-glb-native-reader-accessor-validator]).
//!
//! Shared vocabulary lives in [`super::glb_doc`]; the table rules live in
//! [`super::glb_tables`].

#![allow(dead_code)]

use serde_json::Value;

use super::common::ModelReject;
use super::glb_doc::{BufferViewRow, GlbDoc, as_u64, invalid, optional_u64, out_of_bounds};

/// Validate the `accessors` table of an already table-checked document.
pub(super) fn validate_accessors(
    doc: &GlbDoc<'_>,
    views: &[BufferViewRow],
) -> Result<(), ModelReject> {
    let Some(rows) = doc.table("accessors")? else {
        return Ok(());
    };
    for (index, row) in rows.iter().enumerate() {
        let object = doc.object(row, "accessors")?;
        let key = format!("accessors[{index}]");
        let component_type = component_of(object.get("componentType")).ok_or_else(|| {
            invalid(format!(
                "{key}.componentType is not a valid glTF component type (one of \
                 5120, 5121, 5122, 5123, 5125, 5126)"
            ))
        })?;
        let element_type = object
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid(format!("{key}.type is not a string")))?;
        let components = num_components(element_type).ok_or_else(|| {
            invalid(format!(
                "{key}.type {element_type:?} is not one of SCALAR, VEC2..VEC4, MAT2..MAT4"
            ))
        })?;
        let element_size = gltf_element_size(components, component_type.1, element_type);
        let count = as_u64(object.get("count"))
            .ok_or_else(|| invalid(format!("{key}.count is not a non-negative integer")))?;
        if count == 0 {
            return Err(invalid(format!(
                "{key}.count must be at least 1 (glTF 2.0)"
            )));
        }
        let byte_offset = optional_u64(object.get("byteOffset"), &format!("{key}.byteOffset"))?;
        if byte_offset % component_type.1 != 0 {
            return Err(invalid(format!(
                "{key}.byteOffset {byte_offset} is not a multiple of the {}-byte component",
                component_type.1
            )));
        }
        if let Some(view_field) = object.get("bufferView") {
            span_within_view(
                &key,
                view_field,
                views,
                byte_offset,
                count,
                component_type.1,
                element_size,
            )?;
        }
        if let Some(sparse) = object.get("sparse") {
            validate_sparse(
                doc,
                &key,
                sparse,
                views,
                count,
                component_type.1,
                element_size,
            )?;
        }
    }
    Ok(())
}

/// The bufferView-bound checks of one accessor: the index is in range,
/// the stride (when declared) carries whole elements of whole components,
/// the accessor span fits the view, and the combined view+accessor offset
/// stays component-aligned.
#[allow(clippy::too_many_arguments)]
fn span_within_view(
    key: &str,
    view_field: &Value,
    views: &[BufferViewRow],
    byte_offset: u64,
    count: u64,
    component_size: u64,
    element_size: u64,
) -> Result<(), ModelReject> {
    let view_index = as_u64(Some(view_field))
        .ok_or_else(|| invalid(format!("{key}.bufferView is not a non-negative integer")))?;
    let Some(view) = usize::try_from(view_index)
        .ok()
        .and_then(|index| views.get(index))
    else {
        return Err(out_of_bounds(format!(
            "{key}.bufferView {view_index} is out of range ({} bufferViews declared)",
            views.len()
        )));
    };
    if let Some(stride) = view.byte_stride {
        if stride < element_size {
            return Err(invalid(format!(
                "{key} needs {element_size}-byte elements but bufferViews[{view_index}] \
                 declares a {stride}-byte stride"
            )));
        }
        if stride % component_size != 0 {
            return Err(invalid(format!(
                "bufferViews[{view_index}].byteStride {stride} is not a multiple of the \
                 {component_size}-byte component {key} uses"
            )));
        }
    }
    let stride = view.byte_stride.unwrap_or(element_size);
    let end = byte_offset
        .checked_add(
            (count - 1)
                .checked_mul(stride)
                .ok_or_else(|| out_of_bounds(format!("{key} span overflows its bufferView")))?,
        )
        .and_then(|last| last.checked_add(element_size));
    let fits = end.is_some_and(|end| end <= view.byte_length);
    if !fits {
        return Err(out_of_bounds(format!(
            "{key} spans past bufferViews[{view_index}] ({} bytes declared, offset \
             {byte_offset}, count {count}, stride {stride})",
            view.byte_length
        )));
    }
    let combined = view
        .byte_offset
        .checked_add(byte_offset)
        .ok_or_else(|| out_of_bounds(format!("{key} combined offset overflows its bufferView")))?;
    if combined % component_size != 0 {
        return Err(invalid(format!(
            "{key} combined offset is not aligned to its {component_size}-byte component"
        )));
    }
    Ok(())
}

/// Validate a `sparse` overlay: the substitute count, the index slice
/// (u8/u16/u32 component) and the value slice must all fit their
/// bufferViews and stay component-aligned.
#[allow(clippy::too_many_arguments)]
fn validate_sparse(
    doc: &GlbDoc<'_>,
    key: &str,
    sparse: &Value,
    views: &[BufferViewRow],
    count: u64,
    component_size: u64,
    element_size: u64,
) -> Result<(), ModelReject> {
    let object = doc.object(sparse, "accessors.sparse")?;
    let sparse_count = as_u64(object.get("count"))
        .ok_or_else(|| invalid(format!("{key}.sparse.count is not a non-negative integer")))?;
    if sparse_count == 0 {
        return Err(invalid(format!("{key}.sparse.count must be at least 1")));
    }
    if sparse_count > count {
        return Err(out_of_bounds(format!(
            "{key}.sparse.count {sparse_count} exceeds the accessor count {count}"
        )));
    }
    let indices = object
        .get("indices")
        .ok_or_else(|| invalid(format!("{key}.sparse is missing indices")))?;
    let indices = doc.object(indices, "accessors.sparse.indices")?;
    // Sparse indices allow only the integer component types 5121, 5123
    // and 5125 — NOT the float 5126 — so the raw id is filtered.
    let Some((5121 | 5123 | 5125, index_size)) = component_of(indices.get("componentType")) else {
        return Err(invalid(format!(
            "{key}.sparse.indices.componentType must be 5121, 5123 or 5125"
        )));
    };
    slice_fits(
        key,
        "sparse.indices",
        indices,
        views,
        sparse_count,
        index_size,
        index_size,
    )?;
    let values = object
        .get("values")
        .ok_or_else(|| invalid(format!("{key}.sparse is missing values")))?;
    let values = doc.object(values, "accessors.sparse.values")?;
    // The values slice carries whole accessor ELEMENTS: offset aligned to
    // the component, span held to the exact element size.
    slice_fits(
        key,
        "sparse.values",
        values,
        views,
        sparse_count,
        component_size,
        element_size,
    )
}

/// One sparse slice (`indices` or `values`): bufferView in range, offset
/// aligned to `align_size`, `count * span_size` within the view.
#[allow(clippy::too_many_arguments)]
fn slice_fits(
    key: &str,
    slice: &str,
    object: &serde_json::Map<String, Value>,
    views: &[BufferViewRow],
    sparse_count: u64,
    align_size: u64,
    span_size: u64,
) -> Result<(), ModelReject> {
    let view_index = as_u64(object.get("bufferView")).ok_or_else(|| {
        invalid(format!(
            "{key}.{slice}.bufferView is not a non-negative integer"
        ))
    })?;
    let Some(view) = usize::try_from(view_index)
        .ok()
        .and_then(|index| views.get(index))
    else {
        return Err(out_of_bounds(format!(
            "{key}.{slice}.bufferView {view_index} is out of range ({} bufferViews declared)",
            views.len()
        )));
    };
    let byte_offset = optional_u64(
        object.get("byteOffset"),
        &format!("{key}.{slice}.byteOffset"),
    )?;
    if byte_offset % align_size != 0 {
        return Err(invalid(format!(
            "{key}.{slice}.byteOffset {byte_offset} is not a multiple of the \
             {align_size}-byte entry"
        )));
    }
    let needed = byte_offset.checked_add(
        sparse_count
            .checked_mul(span_size)
            .ok_or_else(|| out_of_bounds(format!("{key}.{slice} span overflows")))?,
    );
    let fits = needed.is_some_and(|needed| needed <= view.byte_length);
    if !fits {
        return Err(out_of_bounds(format!(
            "{key}.{slice} spans past bufferViews[{view_index}] ({} bytes declared, \
             needs {})",
            view.byte_length,
            needed.unwrap_or(u64::MAX)
        )));
    }
    Ok(())
}

/// Map a JSON `componentType` onto its glTF numeric id and byte size.
/// 5120 (I8) and 5121 (U8) share the 1-byte size; 5122 (I16) and 5123
/// (U16) share 2; 5125 (U32) and 5126 (F32) share 4. The ID is returned
/// VERBATIM (not collapsed by size) because legality differs per use
/// site: sparse indices allow 5121/5123/5125 but reject the signed
/// 5120/5122 and the float 5126.
fn component_of(value: Option<&Value>) -> Option<(u64, u64)> {
    let id = as_u64(value)?;
    let size = match id {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => return None,
    };
    Some((id, size))
}

/// Components per glTF element type.
fn num_components(element_type: &str) -> Option<u64> {
    Some(match element_type {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" | "MAT2" => 4,
        "MAT3" => 9,
        "MAT4" => 16,
        _ => return None,
    })
}

/// The EXACT glTF 2.0 element byte size: matrix columns are padded to a
/// four-byte boundary (MAT2 with 1-byte components is 8 bytes, MAT3 with
/// 1-byte components is 12, MAT3 with 2-byte components is 24); every
/// other type is components × component size.
fn gltf_element_size(components: u64, component_size: u64, element_type: &str) -> u64 {
    let per_column = match element_type {
        "MAT2" => 2,
        "MAT3" => 3,
        "MAT4" => 4,
        _ => return components * component_size,
    };
    let column = (per_column * component_size).div_ceil(4) * 4;
    (components / per_column) * column
}
