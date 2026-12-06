//! Every variant carries a unique, stable machine code, and `Display` is
//! `<code>: <detail>`.

use std::collections::HashSet;

use super::RagError;

fn all() -> Vec<RagError> {
    vec![
        RagError::InvalidIndexId("bad id".to_owned()),
        RagError::InvalidDocument("doc: text is required".to_owned()),
        RagError::DuplicateDocument("doc".to_owned()),
        RagError::IngestTooLarge("300 documents".to_owned()),
        RagError::InvalidQuery("query is required".to_owned()),
        RagError::InvalidParameter("top_k".to_owned()),
        RagError::EmbeddingCountMismatch {
            expected: 2,
            got: 1,
        },
        RagError::EmbeddingDimensionMismatch {
            expected: 64,
            got: 32,
        },
        RagError::EmbeddingInvalid { position: 3 },
        RagError::UnsupportedVersion("format 0".to_owned()),
        RagError::EmbeddingMismatch("stub-hash".to_owned()),
        RagError::CorruptIndex("truncated".to_owned()),
        RagError::IndexNotFound("notes".to_owned()),
        RagError::IndexExists("notes".to_owned()),
        RagError::InvalidState("finished early".to_owned()),
        RagError::RerankUnavailable("no reranker".to_owned()),
        RagError::Cancelled,
        RagError::Embed("engine down".to_owned()),
        RagError::Rerank("engine down".to_owned()),
        RagError::Answer("engine down".to_owned()),
        RagError::Io("permission denied".to_owned()),
        RagError::Encode("nan".to_owned()),
    ]
}

const CODES: &[&str] = &[
    "rag_invalid_index_id",
    "rag_invalid_document",
    "rag_duplicate_document",
    "rag_ingest_too_large",
    "rag_invalid_query",
    "rag_invalid_parameter",
    "rag_embedding_count_mismatch",
    "rag_embedding_dimension_mismatch",
    "rag_embedding_invalid",
    "rag_unsupported_version",
    "rag_embedding_mismatch",
    "rag_corrupt_index",
    "rag_index_not_found",
    "rag_index_exists",
    "rag_invalid_state",
    "rag_rerank_unavailable",
    "rag_cancelled",
    "rag_embed_failed",
    "rag_rerank_failed",
    "rag_answer_failed",
    "rag_io_error",
    "rag_encode_error",
];

#[test]
fn every_variant_has_its_stable_code() {
    let all = all();
    assert_eq!(all.len(), CODES.len());
    for (error, code) in all.iter().zip(CODES) {
        assert_eq!(error.code(), *code);
        assert_eq!(error.to_string(), format!("{code}: {}", error.detail()));
    }
}

#[test]
fn codes_are_unique() {
    let all = all();
    let codes: HashSet<&str> = all.iter().map(super::RagError::code).collect();
    assert_eq!(codes.len(), all.len());
}

#[test]
fn structured_variants_describe_their_fields() {
    let count = RagError::EmbeddingCountMismatch {
        expected: 2,
        got: 1,
    };
    assert_eq!(
        count.to_string(),
        "rag_embedding_count_mismatch: expected 2 vectors, got 1"
    );
    let dimension = RagError::EmbeddingDimensionMismatch {
        expected: 64,
        got: 32,
    };
    assert_eq!(
        dimension.detail(),
        "expected vectors of 64 dimensions, got 32"
    );
    let invalid = RagError::EmbeddingInvalid { position: 3 };
    assert_eq!(
        invalid.detail(),
        "embedding at position 3 holds a non-finite value"
    );
    assert_eq!(
        RagError::Cancelled.to_string(),
        "rag_cancelled: the job was cancelled"
    );
}

#[test]
fn boxed_error_is_displayed_through_the_trait_object() {
    let error: Box<dyn std::error::Error> = Box::new(RagError::IndexNotFound("notes".to_owned()));
    assert_eq!(error.to_string(), "rag_index_not_found: notes");
}
