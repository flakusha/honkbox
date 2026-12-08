//! Stub seams are deterministic, well-formed and ranked sensibly.

use super::{
    Answerer, Embedder, HashEmbedder, Reranker, STUB_EMBED_DIM, STUB_RERANK_IDENTITY, StubAnswerer,
    StubReranker,
};
use crate::prompts::Prompt;

#[test]
fn hash_embedder_is_deterministic_normalized_and_shaped() {
    let embedder = HashEmbedder::default();
    let texts = vec!["alpha beta".to_owned(), "gamma delta".to_owned()];
    let first = embedder.embed(&texts).unwrap();
    assert_eq!(first, embedder.embed(&texts).unwrap());
    assert_eq!(first.len(), 2);
    assert!(first.iter().all(|vector| vector.len() == STUB_EMBED_DIM));
    for vector in &first {
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6, "{norm}");
    }
    assert_eq!(embedder.embed(&[]).unwrap().len(), 0);
    assert_eq!(embedder.identity().backend, "stub-embed");
    assert_eq!(embedder.identity().model, "stub-hash");
    assert_eq!(HashEmbedder::new(0).embed(&texts).unwrap()[0].len(), 1);
}

#[test]
fn hash_embedder_groups_shared_tokens() {
    let embedder = HashEmbedder::default();
    let vectors = embedder
        .embed(&[
            "the quick brown fox".to_owned(),
            "the quick brown cat".to_owned(),
            "completely different words".to_owned(),
        ])
        .unwrap();
    let cosine = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    assert!(cosine(&vectors[0], &vectors[1]) > cosine(&vectors[0], &vectors[2]));
}

#[test]
fn stub_reranker_prefers_more_query_terms_and_adjacency() {
    let reranker = StubReranker;
    let scores = reranker
        .score(
            "quick brown fox jumps",
            &[
                "quick brown fox jumps over the dog".to_owned(),
                "the quick brown cat".to_owned(),
                "a fox and a jump".to_owned(),
                "unrelated text".to_owned(),
            ],
        )
        .unwrap();
    assert_eq!(scores.len(), 4);
    assert!(scores[0] > scores[1] && scores[1] > scores[2] && scores[2] > scores[3]);
    assert!((scores[3] - 0.0).abs() < 1e-9);
    assert_eq!(reranker.identity(), STUB_RERANK_IDENTITY);
    assert!(
        reranker
            .score("nothing matches", &["x".to_owned()])
            .unwrap()[0]
            .abs()
            < 1e-9
    );
}

#[test]
fn stub_answerer_cites_the_first_passages() {
    let answerer = StubAnswerer;
    let prompt = |passages: u32| Prompt {
        system: String::new(),
        user: "x".repeat(12),
        max_tokens: 8,
        passages,
    };
    let answer = answerer.answer(&prompt(3)).unwrap();
    assert_eq!(answer.text, "stub answer from 3 passages: [1] [2]");
    assert_eq!(answer.backend, "stub-answer");
    assert_eq!(answer.tokens, 3);
    let one = answerer.answer(&prompt(1)).unwrap();
    assert_eq!(one.text, "stub answer from 1 passages: [1]");
    let none = answerer.answer(&prompt(0)).unwrap();
    assert_eq!(none.text, "stub answer from 0 passages: ");
    assert_eq!(answerer.identity(), "stub-answer");
}
