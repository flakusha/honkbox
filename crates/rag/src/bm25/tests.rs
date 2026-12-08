//! Tokenizer determinism and BM25 ranking, against a reference formula.

use super::{Bm25, MAX_TOKEN_CHARS, tokenize};

fn texts() -> Vec<String> {
    vec![
        "The quick brown fox jumps over the lazy dog".to_owned(),
        "The quick brown cat sleeps".to_owned(),
        "A slow brown tortoise crawls".to_owned(),
        "Completely unrelated words here".to_owned(),
    ]
}

#[test]
fn tokenize_yields_lowercase_alphanumeric_runs() {
    assert_eq!(tokenize("Hello, World!"), ["hello", "world"]);
    assert_eq!(tokenize("... !!! ---").len(), 0);
    assert_eq!(tokenize("state-of-the-art"), ["state", "of", "the", "art"]);
}

#[test]
fn tokenize_is_deterministic_and_unicode_aware() {
    let text = "Grüße aus München: 你好世界 42";
    assert_eq!(tokenize(text), tokenize(text));
    assert_eq!(
        tokenize(text),
        ["grüße", "aus", "münchen", "你好世界", "42"]
    );
}

#[test]
fn tokenize_bounds_token_length() {
    let long = "x".repeat(200);
    assert_eq!(tokenize(&long)[0].chars().count(), MAX_TOKEN_CHARS);
    assert_eq!(tokenize(&long).len(), 1);
}

#[test]
fn rank_matches_reference_bm25() {
    let index = Bm25::build(&texts());
    let hits = index.rank("quick brown", 10);
    // Reference: k1 = 1.2, b = 0.75, average length (9 + 5 + 5 + 4) / 4 = 5.75.
    let idf_quick = (1.0f32 + (4.0 - 2.0 + 0.5) / (2.0 + 0.5)).ln();
    let idf_brown = (1.0f32 + (4.0 - 3.0 + 0.5) / (3.0 + 0.5)).ln();
    let term = |tf: f32, len: f32| tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len / 5.75));
    let score = |tf_quick: f32, tf_brown: f32, len: f32| {
        idf_quick * term(tf_quick, len) + idf_brown * term(tf_brown, len)
    };
    let expected = [
        score(1.0, 1.0, 5.0),
        score(1.0, 1.0, 9.0),
        score(0.0, 1.0, 5.0),
    ];
    let positions: Vec<usize> = hits.iter().map(|hit| hit.chunk).collect();
    assert_eq!(positions, [1, 0, 2]);
    for (hit, expected) in hits.iter().zip(expected) {
        assert!(
            (hit.score - expected).abs() < 1e-5,
            "{} vs {expected}",
            hit.score
        );
    }
}

#[test]
fn equal_scores_break_ties_by_chunk_position() {
    let index = Bm25::build(&texts());
    let positions: Vec<usize> = index
        .rank("brown", 10)
        .iter()
        .map(|hit| hit.chunk)
        .collect();
    // Chunks 1 and 2 hold `brown` once in five tokens: a tie, smaller position first.
    assert_eq!(positions, [1, 2, 0]);
}

#[test]
fn rank_without_shared_terms_or_on_an_empty_index_yields_nothing() {
    let index = Bm25::build(&texts());
    assert_eq!(index.rank("zebra", 5).len(), 0);
    assert_eq!(index.rank("   ... ", 5).len(), 0);
    let empty = Bm25::default();
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.rank("quick", 5).len(), 0);
    assert_eq!(index.len(), 4);
}

#[test]
fn rank_honours_the_limit() {
    let index = Bm25::build(&texts());
    assert_eq!(index.rank("brown", 1).len(), 1);
    assert_eq!(index.rank("brown", 0).len(), 0);
}

#[test]
fn build_is_deterministic() {
    let left = Bm25::build(&texts());
    let right = Bm25::build(&texts());
    assert_eq!(left.rank("the quick", 4), right.rank("the quick", 4));
}
