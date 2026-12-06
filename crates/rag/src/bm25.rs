//! Lexical half of hybrid retrieval: a deterministic tokenizer and BM25.

#![allow(clippy::cast_precision_loss)] // BM25 counts are bounded by the index budget.

use std::collections::HashMap;

/// BM25 term-frequency saturation (`k1`).
const K1: f32 = 1.2;
/// BM25 length-normalization strength (`b`).
const B: f32 = 0.75;

/// Longest token kept, in characters. Longer alphanumeric runs (embedded
/// base64, URLs) are cut to this length, which bounds posting-key size.
pub const MAX_TOKEN_CHARS: usize = 64;

/// One entry of a ranked list: a chunk position and its score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Position of the chunk in the index's chunk list.
    pub chunk: usize,
    /// List score (BM25 points, cosine similarity or fused RRF).
    pub score: f32,
}

/// A count or length as the float arithmetic computes with (saturating).
pub(crate) fn as_f32(value: usize) -> f32 {
    u32::try_from(value).unwrap_or(u32::MAX) as f32
}

/// Lowercased alphanumeric runs. Unicode-aware (`char::is_alphanumeric`),
/// so CJK text, accented words and digits tokenize without a model or a
/// regex crate. Deterministic: identical text always yields identical tokens.
#[must_use]
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut chars = 0usize;
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            if chars < MAX_TOKEN_CHARS {
                current.push(ch);
                chars += 1;
            }
        } else if !current.is_empty() {
            tokens.push(current.to_lowercase());
            current = String::new();
            chars = 0;
        }
    }
    if !current.is_empty() {
        tokens.push(current.to_lowercase());
    }
    tokens
}

/// One chunk's occurrences of one term.
#[derive(Debug, Clone, Copy)]
struct Posting {
    chunk: usize,
    term_frequency: u32,
}

/// Inverted index and chunk lengths for BM25 scoring over one index.
#[derive(Debug, Default)]
pub struct Bm25 {
    postings: HashMap<String, Vec<Posting>>,
    lengths: Vec<u32>,
    average_length: f32,
}

impl Bm25 {
    /// Index `texts`, one entry per chunk in chunk order.
    #[must_use]
    pub fn build(texts: &[String]) -> Self {
        let mut postings: HashMap<String, Vec<Posting>> = HashMap::new();
        let mut lengths = Vec::with_capacity(texts.len());
        let mut total = 0u64;
        for (chunk, text) in texts.iter().enumerate() {
            let tokens = tokenize(text);
            let count = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
            lengths.push(count);
            total = total.saturating_add(u64::from(count));
            let mut frequency: HashMap<&str, u32> = HashMap::new();
            for token in &tokens {
                *frequency.entry(token.as_str()).or_insert(0) += 1;
            }
            for (term, term_frequency) in frequency {
                postings.entry(term.to_owned()).or_default().push(Posting {
                    chunk,
                    term_frequency,
                });
            }
        }
        let average_length = if texts.is_empty() {
            0.0
        } else {
            let chunks = u32::try_from(texts.len()).unwrap_or(u32::MAX);
            let total = u32::try_from(total).unwrap_or(u32::MAX);
            total as f32 / chunks as f32
        };
        Self {
            postings,
            lengths,
            average_length,
        }
    }

    /// Number of indexed chunks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    /// Whether no chunk is indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }

    /// Score every chunk sharing a term with `query`, best first (ties by
    /// chunk position), keeping at most `limit` entries. An empty query or
    /// an empty index yields no hits.
    #[must_use]
    pub fn rank(&self, query: &str, limit: usize) -> Vec<Hit> {
        let tokens = tokenize(query);
        if tokens.is_empty() || self.lengths.is_empty() {
            return Vec::new();
        }
        let chunks = as_f32(self.lengths.len());
        let mut scores: HashMap<usize, f32> = HashMap::new();
        for token in &tokens {
            let Some(postings) = self.postings.get(token.as_str()) else {
                continue;
            };
            let containing = as_f32(postings.len());
            let idf = (1.0 + (chunks - containing + 0.5) / (containing + 0.5)).ln();
            for posting in postings {
                let term_frequency = posting.term_frequency as f32;
                let ratio = if self.average_length > 0.0 {
                    self.lengths[posting.chunk] as f32 / self.average_length
                } else {
                    1.0
                };
                let saturation =
                    term_frequency * (K1 + 1.0) / (term_frequency + K1 * (1.0 - B + B * ratio));
                *scores.entry(posting.chunk).or_insert(0.0) += idf * saturation;
            }
        }
        let mut hits: Vec<Hit> = scores
            .into_iter()
            .map(|(chunk, score)| Hit { chunk, score })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.chunk.cmp(&b.chunk)));
        hits.truncate(limit);
        hits
    }
}

#[cfg(test)]
mod tests;
