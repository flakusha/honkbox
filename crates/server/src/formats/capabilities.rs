//! Capability queries over the registry: which rows this build can write,
//! which rows the ingest validators accept, which rows `/v1/image-ops`
//! takes, and which 3D-model rows may be exported.

use super::kind::FormatInfo;
use super::registry::FORMATS;

/// Registry rows that this build can write (the `output` column), in table
/// order — the authoritative source for `formats.write` and the
/// `output_format` accepted-values list.
pub(crate) fn output_rows() -> impl Iterator<Item = &'static FormatInfo> {
    FORMATS.iter().filter(|row| row.output)
}

/// Registry rows the SD image ingest validators accept — exactly what
/// `Capabilities::formats.read` advertises.
pub(crate) fn sd_ingest_names() -> impl Iterator<Item = &'static str> {
    FORMATS
        .iter()
        .filter(|row| row.sd_image_ingest)
        .map(|row| row.name)
}

/// Registry rows accepted as `/v1/image-ops` inputs.
pub(crate) fn image_ops_inputs() -> impl Iterator<Item = &'static FormatInfo> {
    FORMATS.iter().filter(|row| row.image_ops_input)
}

/// The image-ops input row declaring `mime` (unique among the accepted
/// rows). `None` = the declaration is not an accepted container.
pub(crate) fn image_ops_by_mime(mime: &str) -> Option<&'static FormatInfo> {
    image_ops_inputs().find(|row| row.mime == mime)
}

/// Every file extension an image-ops input may use (bundle artifact
/// candidates), derived from the accepted rows' extension lists.
pub(crate) fn image_ops_extensions() -> impl Iterator<Item = &'static str> {
    image_ops_inputs().flat_map(|row| row.extensions.iter().copied())
}

/// The export allowlist for 3D-model artifacts: exactly the registry rows
/// with `model_export`, in table order, pinned as a constant so the
/// structural model gate ([`crate::model_formats`]) and the engine-bundle
/// validator (TASK-model-bundle-validation) share ONE list — no duplicate
/// rules. Locked to the rows by the `model_allowlist_matches_the_registry`
/// tests here and in the `model_formats` suite.
pub(crate) const MODEL_EXPORT_FORMATS: [&str; 4] = ["glb", "ply", "splat", "spz"];

/// Registry rows in the model export allowlist, in table order.
#[cfg(test)]
pub(crate) fn exportable_model_rows() -> impl Iterator<Item = &'static FormatInfo> {
    FORMATS.iter().filter(|row| row.model_export)
}

/// The allowlist names (see [`MODEL_EXPORT_FORMATS`]), derived from the
/// rows — never a second hand-maintained list.
#[cfg(test)]
pub(crate) fn exportable_model_names() -> impl Iterator<Item = &'static str> {
    exportable_model_rows().map(|row| row.name)
}

/// The model-family row claiming `extension` (exportable or
/// `external_only`). `None` = no model row claims the extension, which is
/// itself the admission answer for non-model containers.
pub(crate) fn model_row_for_extension(extension: &str) -> Option<&'static FormatInfo> {
    FORMATS
        .iter()
        .find(|row| (row.model_export || row.external_only) && row.extensions.contains(&extension))
}
