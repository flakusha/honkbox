//! Hand-rolled error enum: every variant carries a stable machine code
//! (what the HTTP error envelope names) and a human detail.

use std::fmt;

/// Every failure of the pipeline. [`Display`](fmt::Display) prints
/// `<machine code>: <detail>`; the machine code is what the HTTP error
/// envelope surfaces, so tests pin it instead of prose.
#[derive(Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RagError {
    /// An index id is not 1..=64 characters of `a-z`, `0-9` or `-`.
    InvalidIndexId(String),
    /// A document id, source or text breaks the ingest bounds.
    InvalidDocument(String),
    /// Two documents in one ingest share an id.
    DuplicateDocument(String),
    /// The ingest exceeds the document, character, chunk or byte budget.
    IngestTooLarge(String),
    /// A query is blank or longer than the query bound.
    InvalidQuery(String),
    /// A request parameter is outside its allowed range.
    InvalidParameter(String),
    /// An embedder returned another number of vectors than texts.
    EmbeddingCountMismatch {
        /// Number of texts handed to the embedder.
        expected: usize,
        /// Number of vectors that came back.
        got: usize,
    },
    /// A vector has another dimension than the index records.
    EmbeddingDimensionMismatch {
        /// Dimension the index or batch records.
        expected: usize,
        /// Dimension of the offending vector.
        got: usize,
    },
    /// A vector holds a value that is not a finite number.
    EmbeddingInvalid {
        /// Position of the offending vector in its batch.
        position: usize,
    },
    /// The stored index was produced by another format, parser, chunker or
    /// embedding model.
    UnsupportedVersion(String),
    /// The request's embedder is not the one the index was built with.
    EmbeddingMismatch(String),
    /// A file that should be an index cannot be parsed or is inconsistent.
    CorruptIndex(String),
    /// No index exists under the requested id.
    IndexNotFound(String),
    /// An index already exists under the requested id.
    IndexExists(String),
    /// A step ran out of order (for example a builder finished early).
    InvalidState(String),
    /// Reranking was requested but no reranker is configured.
    RerankUnavailable(String),
    /// The job was cancelled between two batches.
    Cancelled,
    /// The embedding backend failed.
    Embed(String),
    /// The reranker failed.
    Rerank(String),
    /// The answer backend failed.
    Answer(String),
    /// A filesystem operation failed.
    Io(String),
    /// Serializing an index failed.
    Encode(String),
}

impl RagError {
    /// Stable machine code: what the HTTP error envelope's `code` field
    /// carries for this failure.
    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidIndexId(_) => "rag_invalid_index_id",
            Self::InvalidDocument(_) => "rag_invalid_document",
            Self::DuplicateDocument(_) => "rag_duplicate_document",
            Self::IngestTooLarge(_) => "rag_ingest_too_large",
            Self::InvalidQuery(_) => "rag_invalid_query",
            Self::InvalidParameter(_) => "rag_invalid_parameter",
            Self::EmbeddingCountMismatch { .. } => "rag_embedding_count_mismatch",
            Self::EmbeddingDimensionMismatch { .. } => "rag_embedding_dimension_mismatch",
            Self::EmbeddingInvalid { .. } => "rag_embedding_invalid",
            Self::UnsupportedVersion(_) => "rag_unsupported_version",
            Self::EmbeddingMismatch(_) => "rag_embedding_mismatch",
            Self::CorruptIndex(_) => "rag_corrupt_index",
            Self::IndexNotFound(_) => "rag_index_not_found",
            Self::IndexExists(_) => "rag_index_exists",
            Self::InvalidState(_) => "rag_invalid_state",
            Self::RerankUnavailable(_) => "rag_rerank_unavailable",
            Self::Cancelled => "rag_cancelled",
            Self::Embed(_) => "rag_embed_failed",
            Self::Rerank(_) => "rag_rerank_failed",
            Self::Answer(_) => "rag_answer_failed",
            Self::Io(_) => "rag_io_error",
            Self::Encode(_) => "rag_encode_error",
        }
    }

    /// Detail without the machine code.
    #[must_use]
    pub fn detail(&self) -> String {
        match self {
            Self::InvalidIndexId(detail)
            | Self::InvalidDocument(detail)
            | Self::DuplicateDocument(detail)
            | Self::IngestTooLarge(detail)
            | Self::InvalidQuery(detail)
            | Self::InvalidParameter(detail)
            | Self::UnsupportedVersion(detail)
            | Self::EmbeddingMismatch(detail)
            | Self::CorruptIndex(detail)
            | Self::IndexNotFound(detail)
            | Self::IndexExists(detail)
            | Self::InvalidState(detail)
            | Self::RerankUnavailable(detail)
            | Self::Embed(detail)
            | Self::Rerank(detail)
            | Self::Answer(detail)
            | Self::Io(detail)
            | Self::Encode(detail) => detail.clone(),
            Self::EmbeddingCountMismatch { expected, got } => {
                format!("expected {expected} vectors, got {got}")
            }
            Self::EmbeddingDimensionMismatch { expected, got } => {
                format!("expected vectors of {expected} dimensions, got {got}")
            }
            Self::EmbeddingInvalid { position } => {
                format!("embedding at position {position} holds a non-finite value")
            }
            Self::Cancelled => "the job was cancelled".to_owned(),
        }
    }
}

impl fmt::Display for RagError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code(), self.detail())
    }
}

impl std::error::Error for RagError {}

#[cfg(test)]
mod tests;
