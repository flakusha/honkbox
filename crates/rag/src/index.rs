//! The in-memory index: chunks, vectors, BM25 postings and the pipeline
//! identity. Retrieval lives in [`crate::search`].

use std::path::Path;

use crate::bm25::Bm25;
use crate::chunk::{Chunk, Document};
use crate::error::RagError;
use crate::pipeline::PipelineVersions;
use crate::records::{
    IndexRecord, StoredChunk, StoredDocument, check_records, read_index, write_index,
};
use crate::store::validate_id;

/// An index built by [`IndexBuilder`](crate::build::IndexBuilder) or read
/// from disk. Retrieval is BM25 postings plus exact cosine over every
/// stored vector, so a query touches no model but the query embedder.
#[derive(Debug)]
pub struct Index {
    id: String,
    pipeline: PipelineVersions,
    documents: Vec<StoredDocument>,
    chunks: Vec<StoredChunk>,
    lexical: Bm25,
    norm: f32,
}

impl Index {
    pub(crate) fn assemble(
        id: String,
        pipeline: PipelineVersions,
        documents: Vec<Document>,
        chunks: Vec<Chunk>,
        vectors: Vec<Vec<f32>>,
        norm: f32,
    ) -> Result<Self, RagError> {
        debug_assert_eq!(chunks.len(), vectors.len());
        let texts: Vec<String> = chunks.iter().map(|chunk| chunk.text.clone()).collect();
        let stored_chunks: Vec<StoredChunk> = chunks
            .into_iter()
            .zip(vectors)
            .map(|(chunk, vector)| StoredChunk { chunk, vector })
            .collect();
        let stored_documents: Vec<StoredDocument> = documents
            .into_iter()
            .map(|document| StoredDocument {
                chars: document.text.chars().count(),
                id: document.id,
                source: document.source,
            })
            .collect();
        check_records(&stored_documents, &stored_chunks, norm)?;
        let lexical = Bm25::build(&texts);
        Ok(Self {
            id,
            pipeline,
            documents: stored_documents,
            lexical,
            chunks: stored_chunks,
            norm,
        })
    }

    /// Read the index named `id` from `file`. Nothing is re-interpreted: a
    /// foreign format, parser or chunker version is `UnsupportedVersion`,
    /// and a broken or inconsistent file is `CorruptIndex`.
    pub fn from_file(file: &Path, id: &str) -> Result<Self, RagError> {
        validate_id(id)?;
        let record = read_index(file, id)?;
        let lexical = Bm25::build(
            &record
                .chunks
                .iter()
                .map(|stored| stored.chunk.text.clone())
                .collect::<Vec<_>>(),
        );
        let IndexRecord {
            format_version: _,
            id,
            pipeline,
            documents,
            chunks,
            norm,
        } = record;
        Ok(Self {
            id,
            pipeline,
            documents,
            chunks,
            lexical,
            norm,
        })
    }

    /// Write the index into `dir` as `index.json`, `.part` → fsync → rename.
    pub(crate) fn write(&self, dir: &Path) -> Result<(), RagError> {
        write_index(
            dir,
            &self.id,
            &self.pipeline,
            &self.documents,
            &self.chunks,
            self.norm,
        )
    }

    /// Index id.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Pipeline identity recorded at build time.
    #[must_use]
    pub fn pipeline(&self) -> &PipelineVersions {
        &self.pipeline
    }

    /// Dimension of every stored vector.
    #[must_use]
    pub fn embedding_dim(&self) -> usize {
        self.chunks[0].vector.len()
    }

    /// Length every stored vector was divided by.
    #[must_use]
    pub fn norm(&self) -> f32 {
        self.norm
    }

    /// Stored documents, in ingest order.
    #[must_use]
    pub fn documents(&self) -> &[StoredDocument] {
        &self.documents
    }

    /// Stored chunks, in chunk order.
    #[must_use]
    pub fn chunks(&self) -> &[StoredChunk] {
        &self.chunks
    }

    /// Number of stored chunks.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// The chunk at `position` in the chunk list.
    #[must_use]
    pub fn chunk(&self, position: usize) -> Option<&StoredChunk> {
        self.chunks.get(position)
    }

    /// BM25 postings, for [`search`](crate::search).
    pub(crate) fn lexical(&self) -> &Bm25 {
        &self.lexical
    }
}
