//! Hybrid ranking, ties, rerank application and query normalization over a
//! hand-built toy index with known vectors.

use super::{CANDIDATE_POOL, RRF_K, evaluate_fused};
use crate::build::IndexBuilder;
use crate::chunk::Document;
use crate::error::RagError;
use crate::index::Index;
use crate::pipeline::PipelineVersions;
use crate::records::Retrieved;
use crate::seams::EmbedderIdentity;

const TEXTS: [&str; 4] = ["alpha beta", "gamma delta", "alpha gamma", "epsilon zeta"];
const VECTORS: [[f32; 3]; 4] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.6, 0.8],
    [0.0, 0.0, 1.0],
];

fn toy() -> Index {
    let documents = TEXTS
        .iter()
        .enumerate()
        .map(|(position, text)| Document {
            id: format!("d{position}"),
            source: format!("mem://d{position}"),
            text: (*text).to_owned(),
        })
        .collect();
    let identity = EmbedderIdentity {
        model: "toy".to_owned(),
        backend: "toy".to_owned(),
    };
    let mut builder = IndexBuilder::new("toy", PipelineVersions::new(identity), documents).unwrap();
    let batch = builder.next_batch().unwrap();
    assert_eq!(batch.len(), TEXTS.len());
    builder
        .push(VECTORS.iter().map(|vector| vector.to_vec()).collect())
        .unwrap();
    builder.finish().unwrap()
}

fn ids(hits: &[Retrieved]) -> Vec<&str> {
    hits.iter().map(|hit| hit.chunk_id.as_str()).collect()
}

#[test]
fn lexical_and_vector_lists_are_fused_by_reciprocal_rank() {
    let index = toy();
    // `alpha beta` hits d0 (two terms) and d2 (one term); the query vector
    // [0, 0.8, 0.6] is closest to d2, then d1, then d3.
    let hits = index
        .search("alpha beta", &[0.0, 0.8, 0.6], CANDIDATE_POOL)
        .unwrap();
    assert_eq!(ids(&hits), ["d2#0", "d0#0", "d1#0", "d3#0"]);
    let expected = [
        evaluate_fused(Some(2), Some(1)),
        evaluate_fused(Some(1), None),
        evaluate_fused(None, Some(2)),
        evaluate_fused(None, Some(3)),
    ];
    assert!((expected[1] - 1.0 / (RRF_K + 1.0)).abs() < 1e-9);
    for (hit, expected) in hits.iter().zip(expected) {
        assert!(
            (hit.score - expected).abs() < 1e-6,
            "{} vs {expected}",
            hit.score
        );
    }
    // The lexical list alone lifts d0 over the vector-only d1.
    assert!(hits[1].score > hits[2].score);
}

#[test]
fn equal_scores_break_ties_by_chunk_id() {
    let identity = EmbedderIdentity {
        model: "toy".to_owned(),
        backend: "toy".to_owned(),
    };
    let documents = ["zeta", "alpha"]
        .iter()
        .enumerate()
        .map(|(position, text)| Document {
            id: format!("d{position}"),
            source: format!("mem://d{position}"),
            text: (*text).to_owned(),
        })
        .collect();
    let mut builder = IndexBuilder::new("toy", PipelineVersions::new(identity), documents).unwrap();
    let batch = builder.next_batch().unwrap();
    builder.push(vec![vec![1.0, 0.0]; batch.len()]).unwrap();
    let index = builder.finish().unwrap();
    // No lexical hit for the query, identical vectors: position decides.
    let hits = index.search("???", &[0.5, 0.0], 2).unwrap();
    assert_eq!(ids(&hits), ["d0#0", "d1#0"]);
    assert!((hits[0].score - evaluate_fused(None, Some(1))).abs() < 1e-9);
    assert!((hits[1].score - evaluate_fused(None, Some(2))).abs() < 1e-9);
}

#[test]
fn the_pool_bounds_each_list_and_zero_means_nothing() {
    let index = toy();
    assert!(
        index
            .search("alpha", &[1.0, 0.0, 0.0], 0)
            .unwrap()
            .is_empty()
    );
    assert_eq!(index.search("alpha", &[1.0, 0.0, 0.0], 1).unwrap().len(), 1);
    assert_eq!(index.search("alpha", &[1.0, 0.0, 0.0], 2).unwrap().len(), 2);
    // A query with no lexical hit and an orthogonal vector still ranks by cosine.
    let hits = index
        .search("...", &[0.0, 1.0, 0.0], CANDIDATE_POOL)
        .unwrap();
    assert_eq!(ids(&hits), ["d1#0", "d2#0"]);
}

#[test]
fn reranker_scores_reorder_candidates_and_replace_their_scores() {
    let index = toy();
    let mut hits = index
        .search("alpha beta", &[0.0, 0.8, 0.6], CANDIDATE_POOL)
        .unwrap();
    let fused: Vec<f32> = hits.iter().map(|hit| hit.score).collect();
    assert!(fused.windows(2).all(|pair| pair[0] >= pair[1]));
    index.rerank(&mut hits, &[0.1, 0.9, 0.5, 0.9]).unwrap();
    assert_eq!(ids(&hits), ["d0#0", "d3#0", "d1#0", "d2#0"]);
    assert!((hits[0].score - 0.9).abs() < 1e-9);
    assert!((hits[1].score - 0.9).abs() < 1e-9);
}

#[test]
fn rerank_rejects_malformed_scores_and_foreign_candidates() {
    let index = toy();
    let mut hits = index
        .search("alpha", &[1.0, 0.0, 0.0], CANDIDATE_POOL)
        .unwrap();
    let code = |result: Result<(), RagError>| result.unwrap_err().code();
    assert_eq!(
        code(index.rerank(&mut hits, &[1.0])),
        "rag_invalid_parameter"
    );
    let nan = vec![f32::NAN; hits.len()];
    assert_eq!(code(index.rerank(&mut hits, &nan)), "rag_invalid_parameter");
    let mut foreign = hits.clone();
    foreign[0].chunk_id = "nope#9".to_owned();
    let scores = vec![1.0; foreign.len()];
    assert_eq!(
        code(index.rerank(&mut foreign, &scores)),
        "rag_corrupt_index"
    );
}

#[test]
fn candidate_texts_follow_candidate_order() {
    let index = toy();
    let hits = index
        .search("alpha beta", &[0.0, 0.8, 0.6], CANDIDATE_POOL)
        .unwrap();
    let texts = index.candidate_texts(&hits);
    assert_eq!(texts.len(), hits.len());
    assert_eq!(texts[0], "alpha gamma");
    assert_eq!(texts[1], "alpha beta");
    assert!(index.candidate_texts(&[]).is_empty());
}

#[test]
fn query_vectors_are_scaled_by_the_index_norm_after_shape_checks() {
    let index = toy();
    let mut vector = [3.0, 0.0, 0.0];
    index.normalize_query(&mut vector).unwrap();
    assert!(
        (vector[0] - 3.0).abs() < 1e-9 && vector[1].abs() < 1e-9 && vector[2].abs() < 1e-9,
        "the toy norm is exactly 1"
    );
    let code = |vector: &mut [f32]| index.normalize_query(vector).unwrap_err().code();
    assert_eq!(code(&mut [1.0, 0.0]), "rag_embedding_dimension_mismatch");
    assert_eq!(code(&mut [f32::NAN, 0.0, 0.0]), "rag_embedding_invalid");
    let mut query = vec![2.0, 0.0, 0.0];
    index.normalize_query(&mut query).unwrap();
    let hits = index.search("beta", &query, CANDIDATE_POOL).unwrap();
    assert_eq!(ids(&hits)[0], "d0#0");
}
