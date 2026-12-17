//! Stored index records: the versioned on-disk shape of `index.json`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::chunk::{self, Chunk};
use crate::error::RagError;
use crate::pipeline::PipelineVersions;
use crate::store::{INDEX_FILE, io_error, write_atomic};

/// Largest on-disk index file this build reads or writes.
pub const MAX_INDEX_BYTES: u64 = 256 << 20;
/// On-disk format version of `index.json`. A file with another version is
/// rejected as stale (`RagError::UnsupportedVersion`), never re-interpreted.
pub const INDEX_FORMAT_VERSION: u32 = 1;

/// One stored document: everything an index keeps but its text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoredDocument {
    /// Stable id, unique within the index; chunk ids are `<id>#<ordinal>`.
    pub id: String,
    /// Where the text came from, carried verbatim into every citation.
    pub source: String,
    /// Length of the document text in characters.
    pub chars: usize,
}

/// One stored chunk: the chunk plus its unit-length embedding vector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoredChunk {
    /// Identity, offsets and text of the chunk.
    pub chunk: Chunk,
    /// Unit-length embedding of the chunk text.
    pub vector: Vec<f32>,
}

/// A chunk returned by hybrid retrieval.
#[derive(Debug, Clone, PartialEq)]
pub struct Retrieved {
    /// Chunk id (`<document id>#<ordinal>`).
    pub chunk_id: String,
    /// Document the chunk belongs to.
    pub document_id: String,
    /// Position of the chunk in the index's chunk list.
    pub chunk: usize,
    /// Fused reciprocal-rank score, replaced by the reranker score once
    /// reranked (ties are broken by chunk id).
    pub score: f32,
}

/// The `index.json` document: everything an [`Index`](crate::index::Index)
/// holds, in one JSON object.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct IndexRecord {
    pub(crate) format_version: u32,
    pub(crate) id: String,
    pub(crate) pipeline: PipelineVersions,
    pub(crate) documents: Vec<StoredDocument>,
    pub(crate) chunks: Vec<StoredChunk>,
    /// Length every vector was divided by.
    pub(crate) norm: f32,
}

/// Borrowing mirror of [`IndexRecord`] for writing (no clone of the index).
#[derive(Serialize)]
struct IndexFile<'a> {
    format_version: u32,
    id: &'a str,
    pipeline: &'a PipelineVersions,
    documents: &'a [StoredDocument],
    chunks: &'a [StoredChunk],
    norm: f32,
}

/// Parse `file` as the index named `id`: bounded read, strict JSON (unknown
/// fields are corruption), then the version and consistency checks.
/// Nothing is migrated or re-interpreted.
pub(crate) fn read_index(file: &Path, id: &str) -> Result<IndexRecord, RagError> {
    let size = fs::metadata(file).map_err(|error| io_error(&error))?.len();
    if size > MAX_INDEX_BYTES {
        return Err(RagError::CorruptIndex(format!(
            "{} is {size} bytes; at most {MAX_INDEX_BYTES}",
            file.display()
        )));
    }
    let bytes = fs::read(file).map_err(|error| io_error(&error))?;
    let record: IndexRecord = serde_json::from_slice(&bytes).map_err(|source| {
        RagError::CorruptIndex(format!("{} is not a rag index: {source}", file.display()))
    })?;
    if record.format_version != INDEX_FORMAT_VERSION {
        return Err(RagError::UnsupportedVersion(format!(
            "{} reports format version {}; this build reads {INDEX_FORMAT_VERSION}",
            file.display(),
            record.format_version
        )));
    }
    if record.id != id {
        return Err(RagError::CorruptIndex(format!(
            "{} holds index {:?}, expected {id:?}",
            file.display(),
            record.id
        )));
    }
    record.pipeline.check()?;
    record
        .pipeline
        .matches(chunk::PARSER_VERSION, chunk::CHUNKER_VERSION)?;
    check_records(&record.documents, &record.chunks, record.norm)?;
    Ok(record)
}

/// Serialize the index as `dir/index.json` through `.part` → fsync → rename.
pub(crate) fn write_index(
    dir: &Path,
    id: &str,
    pipeline: &PipelineVersions,
    documents: &[StoredDocument],
    chunks: &[StoredChunk],
    norm: f32,
) -> Result<(), RagError> {
    let file = IndexFile {
        format_version: INDEX_FORMAT_VERSION,
        id,
        pipeline,
        documents,
        chunks,
        norm,
    };
    let bytes = serde_json::to_vec(&file).map_err(|source| RagError::Encode(source.to_string()))?;
    let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if size > MAX_INDEX_BYTES {
        return Err(RagError::IngestTooLarge(format!(
            "index serializes to {size} bytes; at most {MAX_INDEX_BYTES}"
        )));
    }
    write_atomic(&dir.join(INDEX_FILE), &bytes)
}

/// Record consistency: known and unique documents and chunks, one vector
/// dimension, finite vectors, offsets that address the documents.
pub(crate) fn check_records(
    documents: &[StoredDocument],
    chunks: &[StoredChunk],
    norm: f32,
) -> Result<(), RagError> {
    let corrupt = |detail: String| RagError::CorruptIndex(detail);
    if documents.is_empty() || chunks.is_empty() {
        return Err(corrupt(
            "an index holds at least one document and one chunk".to_owned(),
        ));
    }
    if !norm.is_finite() || norm <= 0.0 {
        return Err(corrupt(
            "vector norm must be a positive finite number".to_owned(),
        ));
    }
    let mut lengths = HashMap::new();
    for document in documents {
        if lengths
            .insert(document.id.as_str(), document.chars)
            .is_some()
        {
            return Err(corrupt(format!("duplicate document {:?}", document.id)));
        }
    }
    let dimension = chunks[0].vector.len();
    if dimension == 0 {
        return Err(corrupt("embedding vectors are empty".to_owned()));
    }
    let mut ids = HashSet::new();
    for stored in chunks {
        let chunk = &stored.chunk;
        let length = chunk.text.chars().count();
        if stored.vector.len() != dimension {
            return Err(corrupt(format!(
                "chunk {} has another vector dimension",
                chunk.id
            )));
        }
        if stored.vector.iter().any(|value| !value.is_finite()) {
            return Err(corrupt(format!(
                "chunk {} has a non-finite vector entry",
                chunk.id
            )));
        }
        let inside = lengths
            .get(chunk.document_id.as_str())
            .is_some_and(|chars| chunk.char_end <= *chars);
        if !inside {
            return Err(corrupt(format!(
                "chunk {} points outside its document",
                chunk.id
            )));
        }
        if chunk.char_start >= chunk.char_end || length != chunk.char_end - chunk.char_start {
            return Err(corrupt(format!(
                "chunk {} offsets disagree with its text",
                chunk.id
            )));
        }
        if !ids.insert(chunk.id.as_str()) {
            return Err(corrupt(format!("duplicate chunk {:?}", chunk.id)));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
