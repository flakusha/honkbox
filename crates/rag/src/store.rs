//! Where indexes live and how files land: `<data_dir>/rag/<id>/index.json`
//! written `.part` → fsync → rename (the repository's atomic pattern), plus
//! the eval evidence file `<data_dir>/rag/eval.json`.

use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use crate::error::RagError;
use crate::eval::EvalReport;
use crate::index::Index;

/// Sub-directory of the data directory holding one directory per index.
pub const RAG_DIR: &str = "rag";
/// Name of the index file inside an index directory.
pub const INDEX_FILE: &str = "index.json";
/// Stored eval evidence (`<data_dir>/rag/eval.json`).
pub const EVIDENCE_FILE: &str = "eval.json";
/// Longest index id. Ids become directory names.
pub const MAX_INDEX_ID_CHARS: usize = 64;

/// `io::Error` as the pipeline reports it.
pub(crate) fn io_error(error: &io::Error) -> RagError {
    RagError::Io(error.to_string())
}

/// Index ids become directory names: `a-z`, `0-9` and `-`, 1 to
/// [`MAX_INDEX_ID_CHARS`] characters. Anything else (path separators, dots,
/// uppercase, Unicode) is refused before a path is ever built.
pub fn validate_id(id: &str) -> Result<(), RagError> {
    let valid = !id.is_empty()
        && id.len() <= MAX_INDEX_ID_CHARS
        && id
            .chars()
            .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-');
    if valid {
        Ok(())
    } else {
        Err(RagError::InvalidIndexId(format!(
            "{id:?} must be 1..={MAX_INDEX_ID_CHARS} characters: lowercase ASCII letters, digits or `-`"
        )))
    }
}

/// Write `bytes` to `path` via `<path>.part` + best-effort fsync + rename,
/// so a crash never leaves a half-written file that looks complete.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), RagError> {
    let mut part = OsString::from(path.as_os_str());
    part.push(".part");
    let part = PathBuf::from(part);
    fs::write(&part, bytes).map_err(|error| io_error(&error))?;
    if let Ok(file) = fs::File::open(&part) {
        let _ = file.sync_all();
    }
    if let Err(source) = fs::rename(&part, path) {
        let _ = fs::remove_file(&part);
        return Err(io_error(&source));
    }
    Ok(())
}

/// The indexes under one data directory.
#[derive(Debug, Clone)]
pub struct IndexStore {
    root: PathBuf,
}

impl IndexStore {
    /// Store under `<data_dir>/rag`.
    #[must_use]
    pub fn new(data_dir: &Path) -> Self {
        Self {
            root: data_dir.join(RAG_DIR),
        }
    }

    /// Directory of index `id`. Validates the id first, so no id can name a
    /// path outside the store.
    pub fn index_dir(&self, id: &str) -> Result<PathBuf, RagError> {
        validate_id(id)?;
        Ok(self.root.join(id))
    }

    /// Persist `index` as `<data_dir>/rag/<id>/`. Without `replace` an
    /// existing index is refused; with it the file is swapped atomically.
    pub fn save(&self, index: &Index, replace: bool) -> Result<(), RagError> {
        let dir = self.index_dir(index.id())?;
        let file = dir.join(INDEX_FILE);
        if !replace && exists(&file)? {
            return Err(RagError::IndexExists(index.id().to_owned()));
        }
        fs::create_dir_all(&dir).map_err(|error| io_error(&error))?;
        index.write(&dir)
    }

    /// Load the index named `id`.
    pub fn load(&self, id: &str) -> Result<Index, RagError> {
        let file = self.index_dir(id)?.join(INDEX_FILE);
        if !exists(&file)? {
            return Err(RagError::IndexNotFound(id.to_owned()));
        }
        Index::from_file(&file, id)
    }

    /// Delete the index named `id` with its directory.
    pub fn delete(&self, id: &str) -> Result<(), RagError> {
        let dir = self.index_dir(id)?;
        if !exists(&dir)? {
            return Err(RagError::IndexNotFound(id.to_owned()));
        }
        fs::remove_dir_all(&dir).map_err(|error| io_error(&error))
    }

    /// Stored eval evidence, `None` until the first eval run.
    pub fn evidence(&self) -> Result<Option<EvalReport>, RagError> {
        let file = self.root.join(EVIDENCE_FILE);
        if !exists(&file)? {
            return Ok(None);
        }
        let bytes = fs::read(&file).map_err(|error| io_error(&error))?;
        let report = serde_json::from_slice(&bytes).map_err(|source| {
            RagError::CorruptIndex(format!(
                "{} is not an eval report: {source}",
                file.display()
            ))
        })?;
        Ok(Some(report))
    }

    /// Persist `report` as evidence (`.part` → fsync → rename).
    pub fn save_evidence(&self, report: &EvalReport) -> Result<(), RagError> {
        fs::create_dir_all(&self.root).map_err(|error| io_error(&error))?;
        let bytes =
            serde_json::to_vec(report).map_err(|source| RagError::Encode(source.to_string()))?;
        write_atomic(&self.root.join(EVIDENCE_FILE), &bytes)
    }
}

/// `Ok(false)` only for a genuinely missing path; any other failure is an
/// error rather than a silent "absent".
fn exists(path: &Path) -> Result<bool, RagError> {
    match fs::metadata(path) {
        Ok(_) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(io_error(&error)),
    }
}

#[cfg(test)]
mod tests;
