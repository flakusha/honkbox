//! The three model seams (embedding, reranking, answer generation) and
//! their deterministic test stubs. Production adapters live in the server,
//! where the residency lease and the model pipelines are; everything here
//! is a pure function of its inputs.

use crate::bm25::{as_f32, tokenize};
use crate::error::RagError;
use crate::prompts::{Answer, Prompt};

/// Backend name every stub embedder reports (the server's stub convention).
pub const STUB_EMBED_BACKEND: &str = "stub-embed";
/// Model name of [`HashEmbedder`].
pub const STUB_EMBED_MODEL: &str = "stub-hash";
/// Identity of [`StubReranker`].
pub const STUB_RERANK_IDENTITY: &str = "stub-rerank";
/// Identity of [`StubAnswerer`].
pub const STUB_ANSWER_IDENTITY: &str = "stub-answer";
/// Dimension of [`HashEmbedder`]'s default vectors.
pub const STUB_EMBED_DIM: usize = 64;

/// Which model and backend produced a set of vectors. An index records it
/// and refuses vectors from any other pair.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EmbedderIdentity {
    /// Model name (for example a registry slug).
    pub model: String,
    /// Backend name (for example `stub-embed` or a runtime name).
    pub backend: String,
}

/// Turns texts into fixed-dimension vectors, one per text.
pub trait Embedder: Send + Sync {
    /// Model and backend this embedder represents.
    fn identity(&self) -> EmbedderIdentity;
    /// Embed `texts` in order: exactly one finite vector per text.
    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, RagError>;
}

/// Scores candidates for a query; higher is more relevant.
pub trait Reranker: Send + Sync {
    /// Identity recorded by an eval report.
    fn identity(&self) -> String;
    /// One finite score per candidate, in candidate order.
    fn score(&self, query: &str, candidates: &[String]) -> Result<Vec<f32>, RagError>;
}

/// Answers an assembled prompt.
pub trait Answerer: Send + Sync {
    /// Identity reported next to the answer.
    fn identity(&self) -> String;
    /// Generate the answer for `prompt`.
    fn answer(&self, prompt: &Prompt) -> Result<Answer, RagError>;
}

/// Validate and scale an embedder's reply for `expected` texts.
///
/// Every vector must be finite and share one dimension. With `dimension` 0
/// (first batch of an index) the dimension and the norm are taken from the
/// reply: the first vector's exact length is the norm every vector of this
/// and every later batch is divided by, so one index scales by one value.
/// Otherwise the reply must match what was recorded earlier. Returns the
/// scaled vectors with `(dimension, norm)`.
pub(crate) fn normalize_batch(
    mut vectors: Vec<Vec<f32>>,
    expected: usize,
    dimension: usize,
    norm: f32,
) -> Result<(Vec<Vec<f32>>, usize, f32), RagError> {
    if vectors.len() != expected {
        return Err(RagError::EmbeddingCountMismatch {
            expected,
            got: vectors.len(),
        });
    }
    let mut dimension = dimension;
    let mut norm = norm;
    if dimension == 0
        && let Some(first) = vectors.first()
    {
        dimension = first.len();
        norm = norm_of(first);
    }
    for (position, vector) in vectors.iter_mut().enumerate() {
        if vector.len() != dimension {
            return Err(RagError::EmbeddingDimensionMismatch {
                expected: dimension,
                got: vector.len(),
            });
        }
        if vector.iter().any(|value| !value.is_finite()) {
            return Err(RagError::EmbeddingInvalid { position });
        }
        for value in vector.iter_mut() {
            *value /= norm;
        }
    }
    Ok((vectors, dimension, norm))
}

/// Exact f32 length of `vector`; a zero or non-finite length reads as 1.0.
fn norm_of(vector: &[f32]) -> f32 {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        norm
    } else {
        1.0
    }
}

/// Deterministic embedder test double: a normalized hashed bag of tokens.
/// Texts sharing tokens land near each other, unrelated texts do not.
#[derive(Debug, Clone)]
pub struct HashEmbedder {
    dim: usize,
}

impl Default for HashEmbedder {
    fn default() -> Self {
        Self {
            dim: STUB_EMBED_DIM,
        }
    }
}

impl HashEmbedder {
    /// Hashed vectors of `dim` dimensions (at least 1).
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self { dim: dim.max(1) }
    }
}

impl Embedder for HashEmbedder {
    fn identity(&self) -> EmbedderIdentity {
        EmbedderIdentity {
            model: STUB_EMBED_MODEL.to_owned(),
            backend: STUB_EMBED_BACKEND.to_owned(),
        }
    }

    fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, RagError> {
        Ok(texts.iter().map(|text| self.vector(text)).collect())
    }
}

impl HashEmbedder {
    fn vector(&self, text: &str) -> Vec<f32> {
        let mut vector = vec![0.0f32; self.dim];
        let modulus = u64::try_from(self.dim).unwrap_or(u64::MAX);
        for token in tokenize(text) {
            let index = usize::try_from(fnv1a(&token) % modulus).unwrap_or(usize::MAX);
            vector[index] += 1.0;
        }
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        if norm == 0.0 {
            vector[0] = 1.0;
        } else {
            for value in &mut vector {
                *value /= norm;
            }
        }
        vector
    }
}

fn fnv1a(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Deterministic reranker test double: query-term coverage plus the share
/// of the query's adjacent token pairs found adjacent in the candidate.
#[derive(Debug, Clone, Default)]
pub struct StubReranker;

impl Reranker for StubReranker {
    fn identity(&self) -> String {
        STUB_RERANK_IDENTITY.to_owned()
    }

    fn score(&self, query: &str, candidates: &[String]) -> Result<Vec<f32>, RagError> {
        let query_tokens = tokenize(query);
        let unique = dedup(query_tokens.iter().map(String::as_str));
        let pairs = dedup(query_tokens.windows(2).map(|window| {
            let left = window[0].as_str();
            (left, window[1].as_str())
        }));
        Ok(candidates
            .iter()
            .map(|candidate| {
                let tokens = tokenize(candidate);
                let covered = unique
                    .iter()
                    .filter(|token| tokens.iter().any(|other| other.as_str() == **token))
                    .count();
                let coverage = as_f32(covered) / as_f32(unique.len().max(1));
                let adjacent = pairs
                    .iter()
                    .filter(|(left, right)| {
                        tokens
                            .windows(2)
                            .any(|window| window[0] == *left && window[1] == *right)
                    })
                    .count();
                let adjacency = as_f32(adjacent) / as_f32(pairs.len().max(1));
                if pairs.is_empty() {
                    coverage
                } else {
                    0.5 * coverage + 0.5 * adjacency
                }
            })
            .collect())
    }
}

fn dedup<T: Copy + PartialEq>(items: impl IntoIterator<Item = T>) -> Vec<T> {
    let mut unique: Vec<T> = Vec::new();
    for item in items {
        if !unique.contains(&item) {
            unique.push(item);
        }
    }
    unique
}

/// Deterministic answerer test double: cites the first passage (and the
/// second when there is one), so citation parsing is exercised end to end.
#[derive(Debug, Clone, Default)]
pub struct StubAnswerer;

impl Answerer for StubAnswerer {
    fn identity(&self) -> String {
        STUB_ANSWER_IDENTITY.to_owned()
    }

    fn answer(&self, prompt: &Prompt) -> Result<Answer, RagError> {
        let citations: Vec<String> = (1..=prompt.passages.min(2))
            .map(|number| format!("[{number}]"))
            .collect();
        Ok(Answer {
            text: format!(
                "stub answer from {} passages: {}",
                prompt.passages,
                citations.join(" ")
            ),
            backend: STUB_ANSWER_IDENTITY.to_owned(),
            tokens: u32::try_from(prompt.user.len() / 4).unwrap_or(u32::MAX),
        })
    }
}

#[cfg(test)]
mod tests;
