//! Step-wise index construction: the server acquires its embedding lease
//! around each batch this builder hands out.

use std::collections::HashSet;

use crate::chunk::{self, Chunk, Document, MAX_CHUNKS, MAX_DOCUMENTS, MAX_INGEST_CHARS};
use crate::error::RagError;
use crate::index::Index;
use crate::pipeline::PipelineVersions;
use crate::records::MAX_INDEX_BYTES;
use crate::seams;
use crate::store::validate_id;

/// Documents embedded per batch.
pub const EMBED_BATCH: usize = 16;

/// Conservative serialized size of one vector component.
const BYTES_PER_COMPONENT: usize = 24;

/// Build in progress: create with [`IndexBuilder::new`], then alternate
/// [`next_batch`](Self::next_batch) and [`push`](Self::push) until the batch
/// runs out, and finish with [`finish`](Self::finish).
#[derive(Debug)]
pub struct IndexBuilder {
    id: String,
    pipeline: PipelineVersions,
    documents: Vec<Document>,
    chunks: Vec<Chunk>,
    handed_out: usize,
    vectors: Vec<Vec<f32>>,
    dimension: usize,
    norm: f32,
}

impl IndexBuilder {
    /// Validate the id and `documents` and chunk them. Embeds nothing.
    pub fn new(
        id: &str,
        pipeline: PipelineVersions,
        documents: Vec<Document>,
    ) -> Result<Self, RagError> {
        validate_id(id)?;
        pipeline.matches(chunk::PARSER_VERSION, chunk::CHUNKER_VERSION)?;
        validate_documents(&documents)?;
        let mut chunks = Vec::new();
        for document in &documents {
            chunks.extend(chunk::chunk_document(document));
        }
        if chunks.len() > MAX_CHUNKS {
            return Err(RagError::IngestTooLarge(format!(
                "documents produce {} chunks; at most {MAX_CHUNKS}",
                chunks.len()
            )));
        }
        Ok(Self {
            id: id.to_owned(),
            pipeline,
            documents,
            chunks,
            handed_out: 0,
            vectors: Vec::new(),
            dimension: 0,
            norm: 0.0,
        })
    }

    /// Index id.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Pipeline identity the finished index records.
    #[must_use]
    pub fn pipeline(&self) -> &PipelineVersions {
        &self.pipeline
    }

    /// Number of chunks the documents produced.
    #[must_use]
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    /// Next batch of chunk texts in chunk order, or `None` once every chunk
    /// was handed out.
    pub fn next_batch(&mut self) -> Option<Vec<String>> {
        let start = self.handed_out;
        let end = start.saturating_add(EMBED_BATCH).min(self.chunks.len());
        if start >= end {
            return None;
        }
        let batch: Vec<String> = self.chunks[start..end]
            .iter()
            .map(|chunk| chunk.text.clone())
            .collect();
        self.handed_out = end;
        Some(batch)
    }

    /// Take the vectors for the most recent batch (one per text, in order).
    pub fn push(&mut self, vectors: Vec<Vec<f32>>) -> Result<(), RagError> {
        let expected = self.handed_out - self.vectors.len();
        let (vectors, dimension, norm) =
            seams::normalize_batch(vectors, expected, self.dimension, self.norm)?;
        if self.vectors.is_empty() {
            // The dimension is known: fail before the rest is embedded.
            self.check_size(dimension)?;
        }
        self.dimension = dimension;
        self.norm = norm;
        self.vectors.extend(vectors);
        Ok(())
    }

    /// Assemble the index; fails unless every chunk was embedded.
    pub fn finish(self) -> Result<Index, RagError> {
        if self.vectors.len() != self.chunks.len() {
            return Err(RagError::InvalidState(format!(
                "index {}: embedded {} of {} chunks",
                self.id,
                self.vectors.len(),
                self.chunks.len()
            )));
        }
        Index::assemble(
            self.id,
            self.pipeline,
            self.documents,
            self.chunks,
            self.vectors,
            self.norm,
        )
    }

    /// Upper bound of the serialized index, so an oversized embedder is
    /// rejected after one batch instead of after embedding everything.
    fn check_size(&self, dimension: usize) -> Result<(), RagError> {
        let text: usize = self.chunks.iter().map(|chunk| chunk.text.len() * 2).sum();
        let vectors = self
            .chunks
            .len()
            .saturating_mul(dimension.saturating_mul(BYTES_PER_COMPONENT));
        let estimated = text.saturating_add(vectors);
        let limit = usize::try_from(MAX_INDEX_BYTES).unwrap_or(usize::MAX);
        if estimated > limit {
            return Err(RagError::IngestTooLarge(format!(
                "{} chunks of {} dimensions serialize to about {estimated} bytes; at most {MAX_INDEX_BYTES}",
                self.chunks.len(),
                dimension
            )));
        }
        Ok(())
    }
}

fn validate_documents(documents: &[Document]) -> Result<(), RagError> {
    if documents.is_empty() {
        return Err(RagError::InvalidDocument(
            "at least one document is required".to_owned(),
        ));
    }
    if documents.len() > MAX_DOCUMENTS {
        return Err(RagError::IngestTooLarge(format!(
            "{} documents; at most {MAX_DOCUMENTS}",
            documents.len()
        )));
    }
    let mut seen = HashSet::new();
    let mut total = 0usize;
    for document in documents {
        chunk::validate_document(document)?;
        if !seen.insert(document.id.as_str()) {
            return Err(RagError::DuplicateDocument(document.id.clone()));
        }
        total += document.text.chars().count();
        if total > MAX_INGEST_CHARS {
            return Err(RagError::IngestTooLarge(format!(
                "document text is over {MAX_INGEST_CHARS} characters in total"
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
