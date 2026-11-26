//! Magic-byte identification: match the registry's signatures against the
//! bytes, and turn a non-PNG container into a structured rejection verdict.

use super::kind::{FormatInfo, Signature};
use super::registry::FORMATS;

/// `true` when `sig` matches `bytes` at its recorded offsets.
fn matches_sig(sig: &Signature, bytes: &[u8]) -> bool {
    sig.iter().all(|(offset, part)| {
        bytes.len() >= offset + part.len() && &bytes[*offset..offset + part.len()] == *part
    })
}

/// Identify bytes by magic signature — first matching registry row, in
/// table order. Extensions and declared MIME types are never consulted:
/// two formats sharing an extension are distinguished by their bytes alone.
pub(crate) fn sniff(bytes: &[u8]) -> Option<&'static FormatInfo> {
    FORMATS
        .iter()
        .find(|row| row.magic.iter().any(|sig| matches_sig(sig, bytes)))
}

/// Structured ingest verdict for bytes that must be a specific container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum FormatReject {
    /// No registry signature matched — unrecognized container.
    Unknown,
    /// The bytes ARE identified, but as a different format than required.
    Mismatch {
        /// Canonical name of the sniffed format.
        actual: &'static str,
        /// Canonical name the caller required.
        required: &'static str,
    },
}

impl FormatReject {
    /// Parenthetical clause for rejection messages — names the sniffed
    /// format (or the lack of identification), never an extension.
    pub(crate) fn detail(&self) -> String {
        match self {
            FormatReject::Unknown => "unrecognized container".to_owned(),
            FormatReject::Mismatch { actual, .. } => format!("the bytes are {actual}"),
        }
    }
}

/// Identify bytes that must be PNG (the SD image ingest contract: edits
/// `image`/`mask`, `ControlNet` `control_image`). `Err` carries the
/// structured verdict for the named rejection.
pub(crate) fn identify_png(bytes: &[u8]) -> Result<&'static FormatInfo, FormatReject> {
    match sniff(bytes) {
        Some(row) if row.name == "png" => Ok(row),
        Some(row) => Err(FormatReject::Mismatch {
            actual: row.name,
            required: "png",
        }),
        None => Err(FormatReject::Unknown),
    }
}
