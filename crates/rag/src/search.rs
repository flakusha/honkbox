//! Hybrid retrieval over an [`Index`]: a BM25 list and an exact cosine list
//! fused by reciprocal rank fusion, ties broken by chunk id; plus applying
//! reranker scores.

use std::collections::HashMap;

use crate::bm25::{Hit, as_f32};
use crate::error::RagError;
use crate::index::Index;
use crate::records::Retrieved;

/// Most candidates hybrid retrieval feeds the reranker.
pub const CANDIDATE_POOL: usize = 24;
/// Reciprocal-rank fusion constant (the classic `k = 60`).
pub const RRF_K: f32 = 60.0;

/// Fused score of a chunk that ranked `lexical`-th in the BM25 list and
/// `vector`-th in the cosine list (`None` when absent from that list).
#[must_use]
pub fn evaluate_fused(lexical: Option<usize>, vector: Option<usize>) -> f32 {
    let contribution = |rank: Option<usize>| rank.map_or(0.0, |rank| 1.0 / (RRF_K + as_f32(rank)));
    contribution(lexical) + contribution(vector)
}

impl Index {
    /// Scale a query vector by the index norm, checking its shape.
    pub fn normalize_query(&self, vector: &mut [f32]) -> Result<(), RagError> {
        self.check_query_vector(vector)?;
        for value in vector.iter_mut() {
            *value /= self.norm();
        }
        Ok(())
    }

    fn check_query_vector(&self, vector: &[f32]) -> Result<(), RagError> {
        if vector.len() != self.embedding_dim() {
            return Err(RagError::EmbeddingDimensionMismatch {
                expected: self.embedding_dim(),
                got: vector.len(),
            });
        }
        if vector.iter().any(|value| !value.is_finite()) {
            return Err(RagError::EmbeddingInvalid { position: 0 });
        }
        Ok(())
    }

    /// Hybrid retrieval for `query` and its normalized vector: BM25 and
    /// cosine lists of at most `pool` entries each, fused by reciprocal rank
    /// fusion, best first, ties by chunk id.
    pub fn search(
        &self,
        query: &str,
        query_vector: &[f32],
        pool: usize,
    ) -> Result<Vec<Retrieved>, RagError> {
        self.check_query_vector(query_vector)?;
        let mut fused: HashMap<usize, f32> = HashMap::new();
        if pool == 0 {
            return Ok(Vec::new());
        }
        fuse(&self.lexical().rank(query, pool), true, &mut fused);
        fuse(&self.cosine_rank(query_vector, pool), false, &mut fused);
        let mut hits: Vec<Hit> = fused
            .into_iter()
            .map(|(chunk, score)| Hit { chunk, score })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.chunk.cmp(&b.chunk)));
        hits.truncate(pool);
        Ok(hits.into_iter().map(|hit| self.retrieved(hit)).collect())
    }

    /// Cosine similarity of a unit query vector against every unit chunk
    /// vector, best first, keeping positive matches only.
    fn cosine_rank(&self, query: &[f32], limit: usize) -> Vec<Hit> {
        let mut hits: Vec<Hit> = self
            .chunks()
            .iter()
            .enumerate()
            .map(|(chunk, stored)| Hit {
                chunk,
                score: query
                    .iter()
                    .zip(&stored.vector)
                    .map(|(left, right)| left * right)
                    .sum(),
            })
            .filter(|hit| hit.score > 0.0)
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.chunk.cmp(&b.chunk)));
        hits.truncate(limit);
        hits
    }

    fn retrieved(&self, hit: Hit) -> Retrieved {
        let chunk = &self.chunks()[hit.chunk].chunk;
        Retrieved {
            chunk_id: chunk.id.clone(),
            document_id: chunk.document_id.clone(),
            chunk: hit.chunk,
            score: hit.score,
        }
    }

    /// Texts of `candidates`, in their order (the reranker's input).
    #[must_use]
    pub fn candidate_texts(&self, candidates: &[Retrieved]) -> Vec<String> {
        candidates
            .iter()
            .filter_map(|candidate| self.chunk(candidate.chunk))
            .map(|stored| stored.chunk.text.clone())
            .collect()
    }

    /// Reorder `candidates` by reranker `score` (higher first, ties by chunk
    /// id), checking the reranker answered once per known candidate.
    pub fn rerank(&self, candidates: &mut [Retrieved], scores: &[f32]) -> Result<(), RagError> {
        if scores.len() != candidates.len() {
            return Err(RagError::InvalidParameter(format!(
                "reranker returned {} scores for {} candidates",
                scores.len(),
                candidates.len()
            )));
        }
        if scores.iter().any(|score| !score.is_finite()) {
            return Err(RagError::InvalidParameter(
                "reranker returned a non-finite score".to_owned(),
            ));
        }
        for candidate in candidates.iter() {
            let known = self
                .chunk(candidate.chunk)
                .is_some_and(|stored| stored.chunk.id == candidate.chunk_id);
            if !known {
                return Err(RagError::CorruptIndex(format!(
                    "candidate {} is not a chunk of index {}",
                    candidate.chunk_id,
                    self.id()
                )));
            }
        }
        let mut ranked: Vec<(f32, Retrieved)> = scores
            .iter()
            .copied()
            .zip(candidates.iter().cloned())
            .collect();
        ranked.sort_by(|(left, first), (right, second)| {
            right
                .total_cmp(left)
                .then_with(|| first.chunk_id.cmp(&second.chunk_id))
        });
        for (slot, (score, mut candidate)) in candidates.iter_mut().zip(ranked) {
            candidate.score = score;
            *slot = candidate;
        }
        Ok(())
    }
}

fn fuse(hits: &[Hit], lexical: bool, fused: &mut HashMap<usize, f32>) {
    for (index, hit) in hits.iter().enumerate() {
        let rank = index + 1;
        let contribution = evaluate_fused(lexical.then_some(rank), (!lexical).then_some(rank));
        *fused.entry(hit.chunk).or_insert(0.0) += contribution;
    }
}

#[cfg(test)]
mod tests;
