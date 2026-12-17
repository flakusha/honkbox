//! The pipeline identity an index records: parser, chunker, embedding
//! model and (once evaluated) reranker. An index built by another pipeline
//! is rejected by name, never silently reused ("re-embed on any change").

use serde::{Deserialize, Serialize};

use crate::chunk;
use crate::error::RagError;
use crate::seams::EmbedderIdentity;

/// Everything an index records about how it was built.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PipelineVersions {
    /// Parser version (`chunk::PARSER_VERSION`).
    pub parser: String,
    /// Chunker version (`chunk::CHUNKER_VERSION`).
    pub chunker: String,
    /// Model and backend that produced the stored vectors.
    pub embedding: EmbedderIdentity,
    /// Identity of the reranker this pipeline was evaluated with, if any.
    pub reranker: Option<String>,
}

impl PipelineVersions {
    /// Pipeline for the current parser and chunker, no reranker recorded.
    #[must_use]
    pub fn new(embedding: EmbedderIdentity) -> Self {
        Self {
            parser: chunk::PARSER_VERSION.to_owned(),
            chunker: chunk::CHUNKER_VERSION.to_owned(),
            embedding,
            reranker: None,
        }
    }

    /// The same pipeline, recording `reranker` (when there is one) as the
    /// evaluated reranker.
    #[must_use]
    pub fn with_reranker(mut self, reranker: Option<String>) -> Self {
        self.reranker = reranker;
        self
    }

    /// Reject identity strings that could never have been written (a file
    /// edited by hand, or not an index at all).
    pub(crate) fn check(&self) -> Result<(), RagError> {
        let parts = [
            ("parser", self.parser.as_str()),
            ("chunker", self.chunker.as_str()),
            ("embedding model", self.embedding.model.as_str()),
            ("embedding backend", self.embedding.backend.as_str()),
        ];
        for (field, value) in parts {
            if value.trim().is_empty() || value.chars().any(char::is_control) {
                return Err(RagError::CorruptIndex(format!(
                    "{field} identity must be non-empty and free of control characters"
                )));
            }
        }
        if let Some(reranker) = &self.reranker
            && (reranker.trim().is_empty() || reranker.chars().any(char::is_control))
        {
            return Err(RagError::CorruptIndex(
                "reranker identity must be non-empty and free of control characters".to_owned(),
            ));
        }
        Ok(())
    }

    /// Reject an index built by another parser or chunker.
    pub(crate) fn matches(&self, parser: &str, chunker: &str) -> Result<(), RagError> {
        if self.parser == parser && self.chunker == chunker {
            Ok(())
        } else {
            Err(RagError::UnsupportedVersion(format!(
                "index was chunked by {} / {}; this build is {} / {}",
                self.parser, self.chunker, parser, chunker
            )))
        }
    }

    /// Reject a request whose embedder is not the one the index was built
    /// with: vectors from two models must never be compared.
    pub fn matches_embedding(&self, embedding: &EmbedderIdentity) -> Result<(), RagError> {
        if &self.embedding == embedding {
            Ok(())
        } else {
            Err(RagError::EmbeddingMismatch(format!(
                "index was embedded by {}/{}; this server embeds with {}/{}",
                self.embedding.model, self.embedding.backend, embedding.model, embedding.backend
            )))
        }
    }
}

#[cfg(test)]
mod tests;
