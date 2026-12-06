//! Local retrieval-augmented generation (`FEAT-rag-pipeline`): the
//! deterministic, CPU-only building blocks of
//! ingest → chunk → embed → hybrid retrieve → rerank → cited answer.
//!
//! The crate owns no runtime, no GPU and no model. Embedding, reranking and
//! answer generation sit behind three small synchronous seams
//! ([`Embedder`](seams::Embedder), [`Reranker`](seams::Reranker),
//! [`Answerer`](seams::Answerer)): the server acquires the residency lease
//! around each seam call and drives the steps, while every function here is
//! a reproducible function of its inputs.
//!
//! - [`chunk`]: bounded sentence packing; the parser and chunker versions
//!   are part of the pipeline identity an index records ([`pipeline`]).
//! - [`bm25`] and [`search`]: BM25 lexical ranking, exact cosine ranking and
//!   reciprocal-rank fusion, ties broken by chunk id.
//! - [`build`]: the step-wise builder that hands out embedding batches.
//! - [`index`] and [`records`]: the in-memory index and its versioned
//!   on-disk shape under `<data_dir>/rag/<id>/`.
//! - [`store`]: paths plus the `.part` → fsync → rename writer.
//! - [`prompts`] and [`engine`]: a bounded prompt in which retrieved text is
//!   data in the user turn, never a system instruction, plus citation
//!   assembly.
//! - [`eval`] and [`label`]: the labelled local eval gate (recall at 10,
//!   `nDCG@10`, latency) that must pass before reranking is enabled by
//!   default, and the evidence label every answer carries.

pub mod bm25;
pub mod build;
pub mod chunk;
pub mod engine;
pub mod error;
pub mod eval;
pub mod index;
pub mod label;
pub mod pipeline;
pub mod prompts;
pub mod records;
pub mod seams;
pub mod search;
pub mod store;

pub use error::RagError;
pub use pipeline::PipelineVersions;
pub use records::{Retrieved, StoredChunk, StoredDocument};
