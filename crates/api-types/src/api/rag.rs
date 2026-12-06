//! Additive DTOs for `/v1/rag`: ingest, hybrid query, eval evidence and the
//! versioned index readout. No route or model logic lives here.

use super::{Deserialize, Serialize, TS, ToSchema};

/// Model/backend pair that produced an index's vectors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct RagEmbeddingIdentity {
    /// Registry slug or model name.
    pub model: String,
    /// Backend that ran the model (`stub-embed` on the local stub seam).
    pub backend: String,
}

/// One source document handed to `POST /v1/rag/ingest`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct RagDocument {
    /// Stable id, unique inside the index; chunk ids are `<id>#<ordinal>`.
    pub id: String,
    /// Citation source (URI, path or title), carried verbatim.
    pub source: String,
    /// Plain text to chunk and embed.
    pub text: String,
}

/// Build a versioned index under `<data_dir>/rag/<index>/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct RagIngestRequest {
    /// Lowercase index id (`a-z`, `0-9`, `-`, at most 64 characters).
    pub index: String,
    /// One or more source documents.
    pub documents: Vec<RagDocument>,
}

/// What was stored after ingest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct RagIngestResponse {
    /// Index id from the request.
    pub index: String,
    /// Number of accepted documents.
    pub documents: usize,
    /// Number of embedded chunks.
    pub chunks: usize,
    /// Identity of the embedder the index records.
    pub embedding: RagEmbeddingIdentity,
}

/// Ask one question against a stored index.
#[derive(Debug, Clone, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct RagQueryRequest {
    /// Index to search.
    pub index: String,
    /// Question; retrieved text never becomes a system instruction.
    pub query: String,
    /// Citation count, `1..=20`; five when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
    /// Explicit rerank choice; eval evidence decides when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rerank: Option<bool>,
    /// Answer token budget, `1..=2048`; 512 when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
}

/// One cited chunk: enough to open the exact source span.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct RagCitation {
    /// Rank for this question, starting at 1 (its `[n]`).
    pub rank: usize,
    /// Chunk id (`<document id>#<ordinal>`).
    pub chunk_id: String,
    /// Document the chunk came from.
    pub document_id: String,
    /// Source reference as ingested.
    pub source: String,
    /// Chunk position within its document.
    pub ordinal: u32,
    /// Character start of the exact span.
    pub char_start: usize,
    /// Character end (exclusive) of the exact span.
    pub char_end: usize,
    /// Fused or reranked score.
    pub score: f32,
    /// Whether the chunk text entered the prompt.
    pub in_context: bool,
    /// Why it was left out (`null` when it entered).
    pub excluded_reason: Option<String>,
}

/// Generated answer and the backend that produced it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct RagAnswer {
    /// Answer text, with `[n]` citations where the model used them.
    pub text: String,
    /// Backend identity; a `stub-` prefix means placeholder output.
    pub backend: String,
    /// Tokens generated.
    pub tokens: u32,
}

/// One query result with citations and its honesty label.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct RagQueryResponse {
    /// Index that was searched.
    pub index: String,
    /// Question exactly as received.
    pub query: String,
    /// Top chunks in final rank order.
    pub citations: Vec<RagCitation>,
    /// Generated answer, when a backend answered.
    pub answer: Option<RagAnswer>,
    /// Citation numbers the answer text actually uses.
    pub cited: Vec<u32>,
    /// `stub`, `unevaluated`, `evaluated:passed` or `evaluated:failed`.
    pub label: String,
    /// Whether a reranker reordered the candidates.
    pub reranked: bool,
    /// Embedder identity the index and query used.
    pub embedding: RagEmbeddingIdentity,
}

/// Run the builtin 30-query labelled eval gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct RagEvalRequest {
    /// Whether to measure the stub reranker too.
    pub rerank: bool,
}

/// Mean metrics of one retrieval stage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, TS, ToSchema)]
pub struct RagEvalStage {
    /// Share of graded documents found in the top 10.
    pub recall_at_10: f64,
    /// Normalized discounted cumulative gain at 10.
    pub ndcg_at_10: f64,
    /// Mean wall-clock milliseconds per question.
    pub mean_latency_ms: f64,
}

/// Verdict of the labelled local eval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum RagEvalGate {
    /// No reranker ran.
    NotEvaluated,
    /// The reranker lost a metric or exceeded the latency budget.
    Failed,
    /// The reranker kept both metrics, improved one and stayed in budget.
    Passed,
}

/// Evidence stored at `<data_dir>/rag/eval.json`.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct RagEvalReport {
    /// Suite name.
    pub suite: String,
    /// Number of labelled questions.
    pub queries: usize,
    /// Embedder the suite ran with.
    pub embedding: RagEmbeddingIdentity,
    /// Plain hybrid retrieval.
    pub hybrid: RagEvalStage,
    /// Hybrid plus reranker, when one ran.
    pub rerank: Option<RagEvalStage>,
    /// Reranker identity, when one ran.
    pub reranker: Option<String>,
    /// Verdict.
    pub gate: RagEvalGate,
}

/// Versioned index readout from `GET /v1/rag/indexes/{id}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct RagIndexStatus {
    /// Index id.
    pub index: String,
    /// On-disk format version; another version is rejected, never migrated.
    pub format_version: u32,
    /// Parser version recorded at build time.
    pub parser: String,
    /// Chunker version recorded at build time.
    pub chunker: String,
    /// Embedder identity recorded at build time.
    pub embedding: RagEmbeddingIdentity,
    /// Evaluated reranker identity, when one was recorded.
    pub reranker: Option<String>,
    /// Number of documents.
    pub documents: usize,
    /// Number of chunks.
    pub chunks: usize,
}
