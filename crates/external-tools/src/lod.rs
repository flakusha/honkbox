//! Deterministic LOD level names + manifest metadata (TASK-lod-naming-contract).
//!
//! Decimation stays external: honkbox never decimates a mesh. What it owns is
//! the naming contract (`<base>_LOD0..n`) and the manifest metadata (triangle
//! counts, source hash, decimation settings, material slots) so an engine
//! importer can order LODs from the manifest alone, and renamed files fail
//! validation with a named [`LodError`] instead of loading silently.
//!
//! [`validate`] is pure: no filesystem, no network, no clock reads. The
//! returned [`ValidatedLodSet`] carries levels ordered `LOD0..n` with a digest
//! over the canonical manifest bytes, so the same set always yields the same
//! bytes no matter what order the caller declared the levels in.
//!
//! Embedding is additive: a [`LodSet`] is a versioned fragment beside existing
//! bundle manifests, never a rename or removal. Readers must ignore fields
//! they do not know; this fragment carries [`LOD_MANIFEST_VERSION`] so a
//! future ladder shape cannot be mistaken for this one.

#![allow(clippy::module_name_repetitions)] // Lod* names are the contract vocabulary, shared with engine importers

use std::collections::HashSet;
use std::fmt;

use sha2::{Digest, Sha256};

/// Manifest schema version carried by every [`LodSet`].
pub const LOD_MANIFEST_VERSION: u32 = 1;

/// Hard ceiling on levels per set: decimation ladders are short, and a longer
/// ladder is a new contract version, not a bigger array.
pub const MAX_LEVELS: usize = 32;

/// Separator between the base name and the level index.
const LEVEL_SEP: &str = "_LOD";

/// Canonical level file-stem for `base` at `level`: `<base>_LOD<level>`.
#[must_use]
pub fn level_name(base: &str, level: u32) -> String {
    format!("{base}{LEVEL_SEP}{level}")
}

/// Split a file stem into `(base, level)`; `None` when the stem is not
/// `<base>_LOD<n>` with a non-empty base and an all-digit index.
#[must_use]
pub fn split_level_name(stem: &str) -> Option<(&str, u32)> {
    let (base, index) = stem.rsplit_once(LEVEL_SEP)?;
    if base.is_empty() || index.is_empty() {
        return None;
    }
    // Canonical level indices have no leading zeros: `level_name` never emits
    // them, so a padded spelling is not a canonical LOD name.
    if index.len() > 1 && index.starts_with('0') {
        return None;
    }
    if !index.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    index.parse::<u32>().ok().map(|level| (base, level))
}

/// Split a file name into `(base, level, extension)`; `None` for a missing
/// extension or a non-LOD stem.
#[must_use]
pub fn split_file_name(file: &str) -> Option<(&str, u32, &str)> {
    let (stem, ext) = file.rsplit_once('.')?;
    if ext.is_empty() {
        return None;
    }
    split_level_name(stem).map(|(base, level)| (base, level, ext))
}

/// How an external decimation step turned the source mesh into this level.
/// Descriptive only: honkbox records what the external tool reported.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Decimation {
    /// The external method that produced this level (tool-defined label).
    pub method: String,
    /// Kept fraction of the source triangles; `0.0 < ratio <= 1.0`.
    pub ratio: f32,
}

/// One level of a decimated ladder, as recorded in the manifest.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LodLevel {
    /// File name with extension (`<base>_LOD<n>.<ext>`).
    pub name: String,
    /// Triangle count of this level's mesh.
    pub triangles: u64,
    /// Lowercase hex `SHA-256` of the source mesh every level derives from.
    pub source_hash: String,
    /// Material slot ids, in mesh order; identical on every level.
    pub material_slots: Vec<String>,
    /// How this level was decimated; `None` for `LOD0` (the source itself)
    /// and for artist-authored levels no tool decimated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decimation: Option<Decimation>,
}

/// The manifest fragment an engine importer reads: one base, levels `LOD0..n`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LodSet {
    /// Must equal [`LOD_MANIFEST_VERSION`].
    pub version: u32,
    /// Shared base of every level name.
    pub base: String,
    /// The levels, in any declaration order ([`validate`] orders them).
    pub levels: Vec<LodLevel>,
}

/// A named validation failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LodError {
    /// Stable machine-readable code, for example `triangle_growth`.
    pub code: &'static str,
    /// Level name, base or field that failed validation.
    pub field: String,
}

impl fmt::Display for LodError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.field)
    }
}

impl std::error::Error for LodError {}

/// A [`LodSet`] that passed every check: levels ordered `LOD0..n`.
#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedLodSet {
    /// The validated set, levels ordered ascending.
    pub set: LodSet,
    /// Lowercase hex `SHA-256` over the canonical manifest bytes.
    pub digest: String,
}

/// Canonical manifest bytes: compact JSON of the ordered set, in declaration
/// order. Pass the ordered [`ValidatedLodSet::set`], not raw caller input.
#[must_use]
pub fn canonical_json(set: &LodSet) -> String {
    serde_json::to_string(set).expect("lod manifest serialization is infallible")
}

/// `true` for a 64-character lowercase hex digest.
fn is_sha256_hex(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
}

/// Lowercase hex `SHA-256` of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        hex.push(char::from_digit(u32::from(byte >> 4), 16).unwrap_or('0'));
        hex.push(char::from_digit(u32::from(byte & 0x0f), 16).unwrap_or('0'));
    }
    hex
}

fn failure(code: &'static str, field: impl Into<String>) -> LodError {
    LodError {
        code,
        field: field.into(),
    }
}

/// Validate a caller-supplied set and order its levels `LOD0..n`.
///
/// Every rejection carries a stable [`LodError::code`]: `unknown_version`,
/// `empty_base`, `empty_set`, `too_many_levels`, `bad_name`, `mixed_base`,
/// `mixed_container`, `level_gap`, `bad_source_hash`, `source_mismatch`,
/// `slot_mismatch`, `triangle_growth`, `redundant_decimation`,
/// `bad_decimation`.
pub fn validate(set: &LodSet) -> Result<ValidatedLodSet, LodError> {
    if set.version != LOD_MANIFEST_VERSION {
        return Err(failure("unknown_version", set.base.clone()));
    }
    if set.base.trim().is_empty() {
        return Err(failure("empty_base", String::new()));
    }
    if set.levels.is_empty() {
        return Err(failure("empty_set", set.base.clone()));
    }
    if set.levels.len() > MAX_LEVELS {
        return Err(failure("too_many_levels", set.base.clone()));
    }
    let mut parsed: Vec<(&LodLevel, u32)> = Vec::with_capacity(set.levels.len());
    let mut extension: Option<&str> = None;
    for level in &set.levels {
        let Some((base, index, ext)) = split_file_name(&level.name) else {
            return Err(failure("bad_name", level.name.clone()));
        };
        if base != set.base {
            return Err(failure("mixed_base", level.name.clone()));
        }
        let expected = format!("{}.{ext}", level_name(&set.base, index));
        if level.name != expected {
            return Err(failure("bad_name", level.name.clone()));
        }
        if let Some(first) = extension {
            if ext != first {
                return Err(failure("mixed_container", level.name.clone()));
            }
        } else {
            extension = Some(ext);
        }
        parsed.push((level, index));
    }
    let count =
        u32::try_from(parsed.len()).map_err(|_| failure("too_many_levels", set.base.clone()))?;
    let mut seen: HashSet<u32> = HashSet::with_capacity(parsed.len());
    for (_, index) in &parsed {
        if !seen.insert(*index) {
            return Err(failure("level_gap", set.base.clone()));
        }
    }
    let mut have: Vec<u32> = seen.into_iter().collect();
    have.sort_unstable();
    if have != (0..count).collect::<Vec<_>>() {
        return Err(failure("level_gap", set.base.clone()));
    }
    parsed.sort_by_key(|(_, index)| *index);
    let first = parsed[0].0;
    for (level, index) in &parsed {
        if !is_sha256_hex(&level.source_hash) {
            return Err(failure("bad_source_hash", level.name.clone()));
        }
        if level.source_hash != first.source_hash {
            return Err(failure("source_mismatch", level.name.clone()));
        }
        if level.material_slots != first.material_slots {
            return Err(failure("slot_mismatch", level.name.clone()));
        }
        if *index == 0 {
            if level.decimation.is_some() {
                return Err(failure("redundant_decimation", level.name.clone()));
            }
        } else if let Some(decimation) = &level.decimation
            && (decimation.method.trim().is_empty()
                || !(decimation.ratio > 0.0 && decimation.ratio <= 1.0))
        {
            return Err(failure("bad_decimation", level.name.clone()));
        }
    }
    for pair in parsed.windows(2) {
        if pair[1].0.triangles > pair[0].0.triangles {
            return Err(failure("triangle_growth", pair[1].0.name.clone()));
        }
    }
    let ordered = LodSet {
        version: set.version,
        base: set.base.clone(),
        levels: parsed.into_iter().map(|(level, _)| level.clone()).collect(),
    };
    let canonical = canonical_json(&ordered);
    Ok(ValidatedLodSet {
        set: ordered,
        digest: sha256_hex(canonical.as_bytes()),
    })
}

#[cfg(test)]
#[path = "lod/tests.rs"]
mod tests;
