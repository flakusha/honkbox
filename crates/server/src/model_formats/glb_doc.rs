//! The glTF document shell of the accessor gate
//! (FEAT-glb-native-reader-accessor-validator).
//!
//! The container walk ([`crate::container::validate_glb`]) proves the GLB
//! chunk LAYOUT; this module proves the CONTENT: the JSON chunk is parsed
//! with plain `serde_json` (no `gltf` crate, no decoder, no
//! `cc`/`bindgen`) into a [`GlbDoc`], whose table rules live in the
//! sibling modules — `glb_tables` (budgets, compressed-extension refusal,
//! buffers/bufferViews/meshes) and `glb_accessors` (accessor and sparse
//! validation) — and every reject is a named [`ModelReject`].

#![allow(dead_code)]

use serde_json::{Map, Value};

use crate::container::ContainerLimits;

use super::common::ModelReject;
use super::glb_accessors::validate_accessors;

/// The GLB JSON chunk type (`JSON`).
const GLB_CHUNK_JSON: u32 = 0x4E4F_534A;
/// The GLB binary chunk type (`BIN\0`).
const GLB_CHUNK_BIN: u32 = 0x004E_4942;

/// The JSON chunk slice and the binary chunk length, re-walked from the
/// container bytes AFTER the container walk proved the chunk table
/// well-formed — so every failure here is unreachable for a validated
/// container and maps to `HeaderInvalid` as a belt-and-braces verdict,
/// never a panic.
struct GlbChunks<'a> {
    json: &'a [u8],
    bin_len: u64,
}

fn chunk_views(bytes: &[u8]) -> Option<GlbChunks<'_>> {
    let total = usize::try_from(u32::from_le_bytes(bytes[8..12].try_into().ok()?)).ok()?;
    let mut offset = 12usize;
    let mut json = None::<&[u8]>;
    let mut bin_len = 0u64;
    while offset + 8 <= total {
        let len = usize::try_from(u32::from_le_bytes(
            bytes.get(offset..offset + 4)?.try_into().ok()?,
        ))
        .ok()?;
        let chunk_type = u32::from_le_bytes(bytes.get(offset + 4..offset + 8)?.try_into().ok()?);
        let start = offset + 8;
        let end = start.checked_add(len)?;
        if end > bytes.len() {
            return None;
        }
        if json.is_none() {
            if chunk_type != GLB_CHUNK_JSON {
                return None;
            }
            json = bytes.get(start..end);
        } else if chunk_type == GLB_CHUNK_BIN && bin_len == 0 {
            bin_len = u64::try_from(len).unwrap_or(u64::MAX);
        }
        // The next chunk starts on a four-byte boundary (the same rule the
        // container walk applies, in case a length omits its padding).
        offset = start + len.div_ceil(4) * 4;
    }
    Some(GlbChunks {
        json: json?,
        bin_len,
    })
}

/// Parse and validate the glTF JSON document of an already
/// container-valid GLB.
pub(super) fn validate_gltf_document(
    bytes: &[u8],
    limits: ContainerLimits,
) -> Result<(), ModelReject> {
    let chunks = chunk_views(bytes).ok_or_else(|| ModelReject::HeaderInvalid {
        detail: "the glb chunk table is unreadable".to_owned(),
    })?;
    // The JSON chunk is padded to the four-byte boundary: the GLB spec
    // says ASCII spaces, and NUL padding is also in the wild (the repo's
    // own fixture builder emits it) — trim both before parsing.
    let end = chunks
        .json
        .iter()
        .rposition(|&byte| byte != b' ' && byte != 0)
        .map_or(0, |idx| idx + 1);
    let root: Value =
        serde_json::from_slice(&chunks.json[..end]).map_err(|err| ModelReject::HeaderInvalid {
            detail: format!("the glb JSON chunk does not parse: {err}"),
        })?;
    let root = root.as_object().ok_or_else(|| ModelReject::HeaderInvalid {
        detail: "the glb JSON chunk root is not a JSON object".to_owned(),
    })?;
    let doc = GlbDoc {
        root,
        limits,
        bin_len: chunks.bin_len,
    };
    doc.check_counts()?;
    doc.refuse_compressed()?;
    let tables = doc.validate_tables()?;
    validate_accessors(&doc, &tables)
}

/// The parsed document plus the budgets every table count and declared
/// buffer size must honour. The table rules are split across the sibling
/// modules; the fields are `pub(super)` so those `impl` blocks reach them.
pub(super) struct GlbDoc<'a> {
    /// The JSON document root object.
    pub(super) root: &'a Map<String, Value>,
    /// The container budgets (entry ceiling, byte ceilings).
    pub(super) limits: ContainerLimits,
    /// The BIN chunk length (buffer 0 without a `uri` IS this chunk).
    pub(super) bin_len: u64,
}

/// One validated bufferView row: the fields the accessor checks need.
#[allow(clippy::struct_field_names)] // the glTF field names ARE byte_-prefixed
pub(super) struct BufferViewRow {
    /// The declared `byteOffset` (default 0).
    pub(super) byte_offset: u64,
    /// The declared `byteLength`.
    pub(super) byte_length: u64,
    /// The declared `byteStride`, when present and legal.
    pub(super) byte_stride: Option<u64>,
}

/// A glTF table entry that is structurally invalid even though it stays
/// in bounds.
pub(super) fn invalid(detail: String) -> ModelReject {
    ModelReject::AccessorInvalid { detail }
}

/// A glTF table entry that indexes or spans past the buffer/bufferView it
/// names.
pub(super) fn out_of_bounds(detail: String) -> ModelReject {
    ModelReject::AccessorOutOfBounds { detail }
}

/// A declared non-negative integer, or `None` (missing key, negative,
/// fractional, non-numeric — the caller names the rule it broke).
pub(super) fn as_u64(value: Option<&Value>) -> Option<u64> {
    value.and_then(Value::as_u64)
}

/// An OPTIONAL non-negative integer field: glTF 2.0 `byteOffset` fields
/// default to 0 when absent; a PRESENT non-integer is invalid.
pub(super) fn optional_u64(value: Option<&Value>, label: &str) -> Result<u64, ModelReject> {
    value.map_or(Ok(0), |value| {
        as_u64(Some(value)).ok_or_else(|| invalid(format!("{label} is not a non-negative integer")))
    })
}

impl<'a> GlbDoc<'a> {
    /// The named table as an array, or `None` when the key is absent. A
    /// PRESENT non-array is invalid.
    pub(super) fn table(&self, key: &str) -> Result<Option<&'a Vec<Value>>, ModelReject> {
        match self.root.get(key) {
            None => Ok(None),
            Some(Value::Array(array)) => Ok(Some(array)),
            Some(_) => Err(invalid(format!("{key} is present but not a JSON array"))),
        }
    }

    /// The named table's row count (0 when the table is absent).
    pub(super) fn table_len(&self, key: &str) -> Result<u64, ModelReject> {
        Ok(self.table(key)?.map_or(0, |rows| rows.len() as u64))
    }

    /// The value as a JSON object, named by `key` in the reject.
    #[allow(clippy::unused_self)] // keeps the GlbDoc method surface uniform
    pub(super) fn object<'v>(
        &self,
        value: &'v Value,
        key: &str,
    ) -> Result<&'v Map<String, Value>, ModelReject> {
        value
            .as_object()
            .ok_or_else(|| invalid(format!("{key} is present but not a JSON object")))
    }

    /// Every string entry of a root-level extension array
    /// (`extensionsRequired`/`extensionsUsed`).
    pub(super) fn extension_names(&self, key: &str) -> Vec<&'a str> {
        self.root
            .get(key)
            .and_then(Value::as_array)
            .map_or_default(|list| list.iter().filter_map(Value::as_str).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_u64_accepts_only_non_negative_integers() {
        assert_eq!(as_u64(Some(&Value::from(7u64))), Some(7));
        assert_eq!(as_u64(Some(&Value::from(0u64))), Some(0));
        assert_eq!(as_u64(None), None);
        assert_eq!(as_u64(Some(&Value::from("7"))), None);
        assert_eq!(as_u64(Some(&Value::from(-1))), None);
        assert_eq!(as_u64(Some(&serde_json::json!(1.5))), None);
    }

    #[test]
    fn optional_u64_defaults_to_zero_when_absent() {
        let label = "accessors[0].byteOffset";
        assert_eq!(optional_u64(None, label), Ok(0));
        assert_eq!(optional_u64(Some(&Value::from(4u64)), label), Ok(4));
    }

    #[test]
    fn optional_u64_names_the_field_when_present_but_invalid() {
        let label = "accessors[0].byteOffset";
        let err = optional_u64(Some(&Value::from("x")), label).expect_err("present non-integer");
        assert_eq!(
            err,
            invalid("accessors[0].byteOffset is not a non-negative integer".to_owned())
        );
    }

    #[test]
    fn reject_helpers_carry_the_stable_codes() {
        assert_eq!(invalid("d".to_owned()).code(), "model_accessor_invalid");
        assert_eq!(
            out_of_bounds("d".to_owned()).code(),
            "model_accessor_out_of_bounds"
        );
        assert_eq!(
            invalid("d".to_owned()),
            ModelReject::AccessorInvalid {
                detail: "d".to_owned()
            }
        );
        assert_eq!(
            out_of_bounds("d".to_owned()),
            ModelReject::AccessorOutOfBounds {
                detail: "d".to_owned()
            }
        );
    }
}
