//! Bounded ZIP extraction for verified `ambientCG` downloads.
//!
//! Runs ONLY after the staged pipeline has verified the ZIP bytes
//! (caller `expected_sha256` when supplied) and the recorded listing
//! size. The central directory is the only directory consulted
//! (`ZipArchive`, never the local-header stream), every entry is
//! counted against declared caps BEFORE it is read, payload writes are
//! `create_new` under a canonicalized root, and archive unix modes are
//! never honored (regular files land `0o644`). The path/mode rules
//! mirror `crate::container` deliberately: `downloads/*` modules must
//! stay compilable inside the path-include test harnesses, which do
//! not include `container.rs`.
//!
//! `ponytail:` the whole ZIP is read into memory (bounded by
//! `MAX_ZIP_BYTES`); stream extraction if multi-GiB asset ZIPs appear.

use std::collections::HashSet;
use std::fmt;
use std::io::{Cursor, Read};
use std::path::Path;

/// Maximum entries in one asset ZIP.
pub(super) const MAX_ENTRIES: usize = 1024;
/// Maximum declared uncompressed size of one entry (1 GiB).
pub(super) const MAX_ENTRY_BYTES: u64 = 1 << 30;
/// Maximum declared uncompressed total across entries (4 GiB).
pub(super) const MAX_TOTAL_BYTES: u64 = 4 << 30;
/// Maximum declared compression ratio (uncompressed / compressed).
pub(super) const MAX_RATIO: u64 = 100;
/// Maximum ZIP archive bytes read into memory: the uncompressed cap
/// plus slack for headers/central directory.
const MAX_ZIP_BYTES: u64 = MAX_TOTAL_BYTES + (64 << 20);

/// Why extraction refused (named, operator-visible; no host paths).
#[derive(Debug)]
pub(super) enum ExtractError {
    /// One entry's declared size exceeds the per-entry cap.
    EntryTooLarge { name: String, limit: u64 },
    /// The declared total exceeds the archive cap.
    TotalTooLarge { limit: u64 },
    /// More entries than the entry cap allows.
    TooManyEntries { found: usize, limit: usize },
    /// Entry name or mode is unsafe to write (`reason` is a token).
    UnsafePath { name: String, reason: &'static str },
    /// The archive is structurally broken or fails CRC/size checks.
    Malformed(String),
    /// The archive needs a feature this reader does not offer.
    Unsupported(String),
    /// Host IO failure writing the extraction (details are local).
    Io(String),
}

impl fmt::Display for ExtractError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EntryTooLarge { name, limit } => {
                write!(f, "zip entry {name} exceeds the {limit}-byte limit")
            }
            Self::TotalTooLarge { limit } => {
                write!(f, "zip uncompressed total exceeds the {limit}-byte limit")
            }
            Self::TooManyEntries { found, limit } => {
                write!(f, "zip entry count {found} exceeds the limit of {limit}")
            }
            Self::UnsafePath { name, reason } => {
                write!(f, "unsafe zip entry {name} ({reason})")
            }
            Self::Malformed(detail) => write!(f, "malformed zip: {detail}"),
            Self::Unsupported(detail) => write!(f, "unsupported zip: {detail}"),
            Self::Io(detail) => write!(f, "zip extraction IO failed: {detail}"),
        }
    }
}

impl std::error::Error for ExtractError {}

fn map_zip_error(err: &zip::result::ZipError, context: &str) -> ExtractError {
    let detail = format!("{context}: {err}");
    match err {
        zip::result::ZipError::UnsupportedArchive(_) => ExtractError::Unsupported(detail),
        _ => ExtractError::Malformed(detail),
    }
}

/// The `crate::container` path rules, copied (see module docs):
/// `..`, absolute, Windows drive letter, backslash, NUL, empty.
fn path_reason(name: &str) -> Option<&'static str> {
    if name.is_empty() {
        return Some("empty");
    }
    if name.contains('\0') {
        return Some("nul_byte");
    }
    if name.contains('\\') {
        return Some("backslash");
    }
    if name.starts_with('/') {
        return Some("absolute");
    }
    let bytes = name.as_bytes();
    if matches!(bytes.get(0..2), Some([letter, b':']) if letter.is_ascii_alphabetic()) {
        return Some("drive_letter");
    }
    if name.split('/').any(|component| component == "..") {
        return Some("parent_traversal");
    }
    None
}

/// Whether the zip entry is a symbolic link (its unix mode says so),
/// and whether it is any non-regular, non-directory kind.
fn mode_reason<R: Read + std::io::Seek>(file: &zip::read::ZipFile<'_, R>) -> Option<&'static str> {
    let mode = file.unix_mode()?;
    match mode & 0o170_000 {
        0 | 0o100_000 | 0o040_000 => None,
        0o120_000 => Some("symlink"),
        _ => Some("non_regular"),
    }
}

/// Extract `zip_path` (already size/digest-verified by the caller)
/// into `dest_root` (must exist). `expected_size`, when the listing
/// published one, must equal the on-disk ZIP size exactly — checked
/// again here so extraction can never open mismatched bytes.
///
/// Returns the sorted destination-relative paths (`/`-separated) of
/// the extracted regular files, for the staged commit.
#[allow(clippy::too_many_lines)] // one linear bound-check -> extract pipeline
pub(super) fn extract_zip(
    zip_path: &Path,
    expected_size: Option<u64>,
    dest_root: &Path,
) -> Result<Vec<String>, ExtractError> {
    let zip_len = std::fs::metadata(zip_path)
        .map_err(|err| ExtractError::Io(err.to_string()))?
        .len();
    if let Some(expected) = expected_size
        && zip_len != expected
    {
        return Err(ExtractError::Malformed(format!(
            "zip size {zip_len} does not match listing size {expected}"
        )));
    }
    if zip_len > MAX_ZIP_BYTES {
        return Err(ExtractError::EntryTooLarge {
            name: "<archive>".to_owned(),
            limit: MAX_ZIP_BYTES,
        });
    }
    let capacity = usize::try_from(zip_len).map_err(|_| ExtractError::EntryTooLarge {
        name: "<archive>".to_owned(),
        limit: MAX_ZIP_BYTES,
    })?;
    let mut bytes = Vec::with_capacity(capacity);
    std::fs::File::open(zip_path)
        .map_err(|err| ExtractError::Io(err.to_string()))?
        .read_to_end(&mut bytes)
        .map_err(|err| ExtractError::Io(err.to_string()))?;
    let canonical_root = dest_root
        .canonicalize()
        .map_err(|err| ExtractError::Io(err.to_string()))?;
    let mut archive =
        zip::ZipArchive::new(Cursor::new(bytes)).map_err(|err| map_zip_error(&err, "open"))?;
    let found = archive.len();
    if found > MAX_ENTRIES {
        return Err(ExtractError::TooManyEntries {
            found,
            limit: MAX_ENTRIES,
        });
    }
    let mut declared_total: u64 = 0;
    let mut seen: HashSet<String> = HashSet::new();
    let mut extracted: Vec<String> = Vec::new();
    for index in 0..found {
        let mut entry = archive
            .by_index(index)
            .map_err(|err| map_zip_error(&err, "entry"))?;
        let name_raw = entry.name_raw().to_vec();
        let name = std::str::from_utf8(&name_raw)
            .map_err(|_| ExtractError::Malformed("entry name is not UTF-8".to_owned()))?
            .to_owned();
        if let Some(reason) = path_reason(&name).or_else(|| mode_reason(&entry)) {
            return Err(ExtractError::UnsafePath { name, reason });
        }
        let declared_size = entry.size();
        let declared_compressed = entry.compressed_size();
        if declared_size > MAX_ENTRY_BYTES {
            return Err(ExtractError::EntryTooLarge {
                name,
                limit: MAX_ENTRY_BYTES,
            });
        }
        if declared_compressed > 0 && declared_size / declared_compressed.max(1) > MAX_RATIO {
            return Err(ExtractError::Malformed(format!(
                "zip entry {name} compression ratio exceeds {MAX_RATIO}"
            )));
        }
        declared_total = declared_total.saturating_add(declared_size);
        if declared_total > MAX_TOTAL_BYTES {
            return Err(ExtractError::TotalTooLarge {
                limit: MAX_TOTAL_BYTES,
            });
        }
        let target = dest_root.join(&name);
        if let Some(parent) = target.parent() {
            std::fs::create_dir_all(parent).map_err(|err| ExtractError::Io(err.to_string()))?;
            let canonical_parent = parent
                .canonicalize()
                .map_err(|err| ExtractError::Io(err.to_string()))?;
            if !canonical_parent.starts_with(&canonical_root) {
                return Err(ExtractError::UnsafePath {
                    name,
                    reason: "escapes_root",
                });
            }
        }
        if entry.is_dir() {
            std::fs::create_dir_all(&target).map_err(|err| ExtractError::Io(err.to_string()))?;
            continue;
        }
        if !seen.insert(name.clone()) {
            return Err(ExtractError::Malformed(format!(
                "duplicate zip entry {name}"
            )));
        }
        let mut out = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
            .map_err(|err| ExtractError::Io(err.to_string()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = out.set_permissions(std::fs::Permissions::from_mode(0o644));
        }
        // `io::copy` reads to EOF, which is where the zip crate
        // validates the entry CRC; any mismatch/malformation lands
        // here as a read error and refuses the whole extraction.
        let written = std::io::copy(&mut entry, &mut out)
            .map_err(|err| ExtractError::Malformed(format!("entry {name}: {err}")))?;
        if written != declared_size {
            return Err(ExtractError::Malformed(format!(
                "entry {name} decoded {written} bytes, declared {declared_size}"
            )));
        }
        extracted.push(name);
    }
    extracted.sort();
    Ok(extracted)
}

#[cfg(test)]
#[path = "ambient_extract/tests.rs"]
mod tests;
