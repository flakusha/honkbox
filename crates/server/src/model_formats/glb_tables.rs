//! The glTF table rules of the accessor gate: budgets, the
//! compressed-extension refusal, and the `buffers`/`bufferViews`/`meshes`
//! tables ([FEAT-glb-native-reader-accessor-validator]).
//!
//! Shared vocabulary lives in [`super::glb_doc`]; the accessor rules live
//! in [`super::glb_accessors`].

#![allow(dead_code)]

use serde_json::Value;

use super::common::ModelReject;
use super::glb_doc::{BufferViewRow, GlbDoc, as_u64, invalid, optional_u64, out_of_bounds};

/// The compressed-geometry extensions this gate refuses (no decoder is
/// linked; the wire code names the extension, never a generic failure).
const COMPRESSED_EXTENSIONS: [&str; 2] = ["KHR_draco_mesh_compression", "EXT_meshopt_compression"];

impl GlbDoc<'_> {
    /// Every table count and the total primitive count fit the entry
    /// budget.
    pub(super) fn check_counts(&self) -> Result<(), ModelReject> {
        let primitives: u64 = self
            .table("meshes")?
            .into_iter()
            .flatten()
            .filter_map(|mesh| mesh.as_object())
            .filter_map(|mesh| mesh.get("primitives"))
            .filter_map(Value::as_array)
            .map(|prims| prims.len() as u64)
            .sum();
        let buffers = self.table_len("buffers")?;
        let views = self.table_len("bufferViews")?;
        let accessors = self.table_len("accessors")?;
        let meshes = self.table_len("meshes")?;
        for count in [buffers, views, accessors, meshes, primitives] {
            if count > self.limits.max_entries {
                return Err(ModelReject::TooLarge {
                    limit: self.limits.max_entries,
                    found: count,
                });
            }
        }
        Ok(())
    }

    /// Refuse any compressed-geometry extension referenced anywhere this
    /// gate reads — root extension lists, `bufferViews[*].extensions`,
    /// `meshes[*].primitives[*].extensions` — naming the extension and
    /// whether it is required.
    pub(super) fn refuse_compressed(&self) -> Result<(), ModelReject> {
        let required = self.extension_names("extensionsRequired");
        let mut listed: Vec<&str> = Vec::new();
        for key in ["extensionsUsed", "extensionsRequired"] {
            for name in self.extension_names(key) {
                if COMPRESSED_EXTENSIONS.contains(&name) && !listed.contains(&name) {
                    listed.push(name);
                }
            }
        }
        for root_key in ["bufferViews", "meshes"] {
            let Some(rows) = self.table(root_key)? else {
                continue;
            };
            for (index, row) in rows.iter().enumerate() {
                if let Some(name) = Self::compressed_name(row.get("extensions")) {
                    return Err(compressed_reject(name, &required, root_key, index));
                }
            }
        }
        // A compressed PRIMITIVE: Draco declares itself on the primitive.
        for mesh in self.table("meshes")?.into_iter().flatten() {
            let Some(primitives) = mesh.get("primitives").and_then(Value::as_array) else {
                continue;
            };
            for (index, prim) in primitives.iter().enumerate() {
                if let Some(name) = Self::compressed_name(prim.get("extensions")) {
                    return Err(compressed_reject(
                        name,
                        &required,
                        "meshes primitives",
                        index,
                    ));
                }
            }
        }
        if let Some(name) = listed.first() {
            let name = static_extension_name(name);
            return Err(compressed_reject(
                name,
                &required,
                "the document extension lists",
                0,
            ));
        }
        Ok(())
    }

    /// The first compressed-extension key of an `extensions` object, if
    /// the value is one.
    fn compressed_name(extensions: Option<&Value>) -> Option<&'static str> {
        extensions?.as_object()?.keys().find_map(|name| {
            COMPRESSED_EXTENSIONS
                .contains(&name.as_str())
                .then(|| static_extension_name(name))
        })
    }

    /// Validate `buffers` and return their declared byteLengths. Buffer 0
    /// without a `uri` IS the glb BIN chunk, so its declared length must
    /// fit the BIN chunk actually present; `data:` URIs are fine (external
    /// URIs were already refused by the container walk).
    pub(super) fn buffers(&self) -> Result<Vec<u64>, ModelReject> {
        let Some(rows) = self.table("buffers")? else {
            return Ok(Vec::new());
        };
        let mut lengths = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            let object = self.object(row, "buffers")?;
            let key = format!("buffers[{index}]");
            let byte_length = as_u64(object.get("byteLength")).ok_or_else(|| {
                invalid(format!("{key}.byteLength is not a non-negative integer"))
            })?;
            if byte_length > self.limits.max_total_bytes {
                return Err(ModelReject::TooLarge {
                    limit: self.limits.max_total_bytes,
                    found: byte_length,
                });
            }
            match object.get("uri") {
                None if index == 0 && byte_length > self.bin_len => {
                    return Err(out_of_bounds(format!(
                        "{key}.byteLength {byte_length} exceeds the {}-byte glb BIN chunk",
                        self.bin_len
                    )));
                }
                // Only buffers[0] may omit a uri to reference the BIN chunk.
                None if index > 0 => {
                    return Err(invalid(format!(
                        "{key} must declare a uri (only buffers[0] may reference \
                         the glb BIN chunk)"
                    )));
                }
                Some(uri) if uri.as_str().is_none() => {
                    return Err(invalid(format!("{key}.uri is not a string")));
                }
                _ => {}
            }
            lengths.push(byte_length);
        }
        Ok(lengths)
    }

    /// Validate `bufferViews` (index in range, `byteLength >= 1`, span
    /// within the named buffer, stride in 4..=252 and a multiple of 4).
    pub(super) fn buffer_views(&self, buffers: &[u64]) -> Result<Vec<BufferViewRow>, ModelReject> {
        let Some(rows) = self.table("bufferViews")? else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            let object = self.object(row, "bufferViews")?;
            let key = format!("bufferViews[{index}]");
            let buffer = as_u64(object.get("buffer"))
                .ok_or_else(|| invalid(format!("{key}.buffer is not a non-negative integer")))?;
            let Some(&buffer_length) = usize::try_from(buffer)
                .ok()
                .and_then(|index| buffers.get(index))
            else {
                return Err(out_of_bounds(format!(
                    "{key}.buffer {buffer} is out of range ({} buffers declared)",
                    buffers.len()
                )));
            };
            let byte_length = as_u64(object.get("byteLength")).ok_or_else(|| {
                invalid(format!("{key}.byteLength is not a non-negative integer"))
            })?;
            if byte_length == 0 {
                return Err(invalid(format!(
                    "{key}.byteLength must be at least 1 (glTF 2.0)"
                )));
            }
            let byte_offset = optional_u64(object.get("byteOffset"), &format!("{key}.byteOffset"))?;
            let span = byte_offset
                .checked_add(byte_length)
                .ok_or_else(|| out_of_bounds(format!("{key} span overflows")))?;
            if span > buffer_length {
                return Err(out_of_bounds(format!(
                    "{key} spans bytes {byte_offset}..{span} past its buffer of {buffer_length} bytes"
                )));
            }
            let byte_stride = self.view_stride(&key, object.get("byteStride"))?;
            out.push(BufferViewRow {
                byte_offset,
                byte_length,
                byte_stride,
            });
        }
        Ok(out)
    }

    /// The optional `byteStride`: an integer multiple of 4 in 4..=252.
    #[allow(clippy::unused_self)] // keeps the GlbDoc method surface uniform
    fn view_stride(&self, key: &str, stride: Option<&Value>) -> Result<Option<u64>, ModelReject> {
        let Some(value) = stride else {
            return Ok(None);
        };
        let stride = as_u64(Some(value))
            .ok_or_else(|| invalid(format!("{key}.byteStride is not a non-negative integer")))?;
        if !(4..=252).contains(&stride) || stride % 4 != 0 {
            return Err(invalid(format!(
                "{key}.byteStride {stride} must be a multiple of 4 in 4..=252"
            )));
        }
        Ok(Some(stride))
    }

    /// Validate `meshes[*].primitives[*]`: every attribute and the index
    /// accessor must be an in-range accessor index. Returns the parsed
    /// bufferView rows for the accessor pass.
    pub(super) fn validate_tables(&self) -> Result<Vec<BufferViewRow>, ModelReject> {
        let buffers = self.buffers()?;
        let views = self.buffer_views(&buffers)?;
        let accessor_count = usize::try_from(self.table_len("accessors")?).unwrap_or(usize::MAX);
        self.meshes(accessor_count)?;
        Ok(views)
    }

    fn meshes(&self, accessor_count: usize) -> Result<(), ModelReject> {
        let Some(rows) = self.table("meshes")? else {
            return Ok(());
        };
        for (mesh_index, mesh) in rows.iter().enumerate() {
            let mesh_object = self.object(mesh, "meshes")?;
            let Some(primitives) = mesh_object.get("primitives") else {
                continue;
            };
            let key = format!("meshes[{mesh_index}]");
            let primitives = primitives.as_array().ok_or_else(|| {
                invalid(format!("{key}.primitives is present but not a JSON array"))
            })?;
            for (prim_index, prim) in primitives.iter().enumerate() {
                self.primitive(
                    &format!("{key}.primitives[{prim_index}]"),
                    prim,
                    accessor_count,
                )?;
            }
        }
        Ok(())
    }

    /// One primitive: attribute and index accessor references.
    fn primitive(&self, key: &str, prim: &Value, accessor_count: usize) -> Result<(), ModelReject> {
        let object = self.object(prim, "meshes primitives")?;
        if let Some(attributes) = object.get("attributes") {
            let attributes = self.object(attributes, "primitive attributes")?;
            for (name, accessor) in attributes {
                self.reference(key, &format!("attributes.{name}"), accessor, accessor_count)?;
            }
        }
        if let Some(indices) = object.get("indices") {
            self.reference(key, "indices", indices, accessor_count)?;
        }
        Ok(())
    }

    /// One accessor REFERENCE from a primitive: an integer index within
    /// the accessors table.
    #[allow(clippy::unused_self)] // keeps the GlbDoc method surface uniform
    fn reference(
        &self,
        prim_key: &str,
        field: &str,
        value: &Value,
        accessor_count: usize,
    ) -> Result<(), ModelReject> {
        let index = as_u64(Some(value)).ok_or_else(|| {
            invalid(format!(
                "{prim_key}.{field} is not a non-negative integer accessor index"
            ))
        })?;
        if !usize::try_from(index).is_ok_and(|idx| idx < accessor_count) {
            return Err(out_of_bounds(format!(
                "{prim_key}.{field} references accessor {index} out of range \
                 ({accessor_count} accessors declared)"
            )));
        }
        Ok(())
    }
}

/// The `&'static str` of a compressed-extension name (the match comes
/// from [`COMPRESSED_EXTENSIONS`], which holds the statics).
fn static_extension_name(name: &str) -> &'static str {
    COMPRESSED_EXTENSIONS
        .iter()
        .copied()
        .find(|candidate| *candidate == name)
        .unwrap_or("KHR_draco_mesh_compression")
}

/// The compressed-extension reject: names the extension, states honestly
/// whether it is listed in or missing from `extensionsRequired`, and says
/// no decoder is linked.
fn compressed_reject(
    name: &'static str,
    required: &[&str],
    where_: &str,
    index: usize,
) -> ModelReject {
    let is_required = required.contains(&name);
    let listed = if is_required {
        "listed in"
    } else {
        "missing from"
    };
    ModelReject::CompressedAccessor {
        extension: name,
        required: is_required,
        detail: format!(
            "{name} is referenced in {where_} (index {index}) and is {listed} \
             extensionsRequired; no decoder is linked"
        ),
    }
}
