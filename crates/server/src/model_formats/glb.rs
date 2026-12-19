//! The GLB gate: the typed header verdicts (truncation, bad magic, wrong
//! version, absurd length) plus the landed bounded container walk for chunk
//! layout, budgets, and the external-buffer rule.

use crate::container::{ContainerError, ContainerLimits, validate_glb};
use crate::formats::FormatInfo;

use super::common::ModelReject;

/// The GLB header gate: typed verdicts for the cases the ticket names
/// (truncation, bad magic, wrong version, absurd length), then the landed
/// bounded container walk for chunk layout, budgets, and the
/// external-buffer rule.
pub(super) fn validate_glb_artifact(
    bytes: &[u8],
    row: &'static FormatInfo,
) -> Result<(Option<u32>, Option<serde_json::Value>), ModelReject> {
    if bytes.len() < 12 {
        return Err(ModelReject::Truncated {
            detail: "the 12-byte glb header is truncated".to_owned(),
        });
    }
    if &bytes[0..4] != b"glTF" {
        return Err(ModelReject::HeaderInvalid {
            detail: "not a glb container (bad magic)".to_owned(),
        });
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 header bytes"));
    // The export gate validates glTF 2.0 — the exchange version the engine
    // bundles target; legacy glTF 1.0 GLBs name themselves in the reject.
    if version != 2 {
        return Err(ModelReject::HeaderInvalid {
            detail: format!(
                "unsupported glb version {version} (the export gate validates glTF 2.0)"
            ),
        });
    }
    let total = u32::from_le_bytes(bytes[8..12].try_into().expect("4 header bytes"));
    // A container with no room for even one chunk header (12-byte header +
    // 8-byte chunk header) cannot be walked.
    if total < 20 {
        return Err(ModelReject::HeaderInvalid {
            detail: format!(
                "the glb declares a {total}-byte container, too small for a chunk table"
            ),
        });
    }
    if usize::try_from(total).is_ok_and(|t| t > bytes.len()) {
        return Err(ModelReject::Truncated {
            detail: format!(
                "the glb declares {total} bytes but only {} are present",
                bytes.len()
            ),
        });
    }
    // Deep walk (chunk order, chunk types, size caps, external-buffer
    // rule) is the container reader's contract; a chunk whose OWN length
    // lies past the container end is an inconsistency, not a truncated
    // file — so `Malformed` maps to `model_header_invalid`, and the typed
    // truncation verdicts above carry `model_truncated`.
    let info = validate_glb(bytes, container_limits(row)).map_err(map_container_error)?;
    // The container walk passed: now parse the JSON document and its
    // buffer/bufferView/accessor/mesh tables, under the same budgets.
    super::glb_doc::validate_gltf_document(bytes, container_limits(row))?;
    // Decode hand-off: the bounded geometry decoder reads POSITION +
    // triangle indices out of the validated BIN chunk and screens them.
    // `None` = nothing decodable (an honest outcome, not a fake pass).
    let geometry = super::geometry::screen_glb(bytes, container_limits(row))?;
    Ok((Some(info.version), geometry))
}

/// Map the bounded reader's verdicts onto the gate's named codes. Size
/// caps are budgets; everything else (malformed structure, unsupported
/// feature, an external-buffer reference) is a container the gate will
/// not call valid.
fn map_container_error(err: ContainerError) -> ModelReject {
    match err {
        ContainerError::TooManyEntries { limit, found }
        | ContainerError::EntryTooLarge { limit, found, .. }
        | ContainerError::TotalTooLarge { limit, found } => ModelReject::TooLarge { limit, found },
        other => ModelReject::HeaderInvalid {
            detail: other.to_string(),
        },
    }
}

/// Container budgets derived from the registry row: the whole-container
/// byte budget caps the total AND each chunk (a GLB's chunks ARE the
/// container), and the entry budget is the glb row's scene-entry ceiling.
fn container_limits(row: &'static FormatInfo) -> ContainerLimits {
    ContainerLimits {
        max_entries: row.budget.entries.unwrap_or(u64::MAX),
        max_entry_bytes: row.budget.uncompressed_bytes.unwrap_or(u64::MAX),
        max_total_bytes: row.budget.uncompressed_bytes.unwrap_or(u64::MAX),
    }
}
