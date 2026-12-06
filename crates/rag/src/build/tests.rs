//! Batch hand-off, early rejection and the finish precondition.

use super::{EMBED_BATCH, IndexBuilder};
use crate::chunk::Document;
use crate::error::RagError;
use crate::pipeline::PipelineVersions;
use crate::seams::{Embedder, HashEmbedder, STUB_EMBED_DIM, STUB_EMBED_MODEL};

fn pipeline() -> PipelineVersions {
    PipelineVersions::new(HashEmbedder::default().identity())
}

fn documents(count: usize) -> Vec<Document> {
    (0..count)
        .map(|position| Document {
            id: format!("doc{position}"),
            source: format!("mem://doc{position}"),
            text: format!("Document number {position} about topic{position}."),
        })
        .collect()
}

#[test]
fn batches_cover_every_chunk_exactly_once_in_order() {
    let mut builder = IndexBuilder::new("idx", pipeline(), documents(EMBED_BATCH + 3)).unwrap();
    assert_eq!(builder.chunk_count(), EMBED_BATCH + 3);
    let first = builder.next_batch().unwrap();
    assert_eq!(first.len(), EMBED_BATCH);
    assert_eq!(first[0], "Document number 0 about topic0.");
    assert_eq!(builder.next_batch().unwrap().len(), 3);
    assert!(builder.next_batch().is_none());
    assert!(builder.next_batch().is_none());
}

#[test]
fn push_without_a_pending_batch_is_a_count_mismatch() {
    let mut builder = IndexBuilder::new("idx", pipeline(), documents(1)).unwrap();
    let error = builder.push(vec![vec![1.0]]).unwrap_err();
    assert_eq!(error.code(), "rag_embedding_count_mismatch");
    assert!(builder.push(Vec::new()).is_ok());
}

#[test]
fn finishing_before_every_chunk_is_embedded_is_rejected() {
    let mut builder = IndexBuilder::new("idx", pipeline(), documents(EMBED_BATCH + 1)).unwrap();
    let batch = builder.next_batch().unwrap();
    builder.push(vec![vec![1.0, 0.0]; batch.len()]).unwrap();
    let error = builder.finish().unwrap_err();
    assert_eq!(error.code(), "rag_invalid_state");
    assert!(error.detail().contains("embedded 16 of 17"), "{error}");
}

#[test]
fn bad_input_is_rejected_before_anything_is_embedded() {
    let code = |result: Result<IndexBuilder, RagError>| result.unwrap_err().code();
    assert_eq!(
        code(IndexBuilder::new("Bad Id", pipeline(), documents(1))),
        "rag_invalid_index_id"
    );
    assert_eq!(
        code(IndexBuilder::new("idx", pipeline(), Vec::new())),
        "rag_invalid_document"
    );
    let twice = vec![documents(1)[0].clone(), documents(1)[0].clone()];
    assert_eq!(
        code(IndexBuilder::new("idx", pipeline(), twice)),
        "rag_duplicate_document"
    );
    let foreign = PipelineVersions {
        chunker: "sentence-v0".to_owned(),
        ..pipeline()
    };
    assert_eq!(
        code(IndexBuilder::new("idx", foreign, documents(1))),
        "rag_unsupported_version"
    );
}

#[test]
fn oversized_ingests_are_named_too_large() {
    let code = |result: Result<IndexBuilder, RagError>| result.unwrap_err().code();
    assert_eq!(
        code(IndexBuilder::new("idx", pipeline(), documents(257))),
        "rag_ingest_too_large"
    );
    let huge = vec![Document {
        id: "big".to_owned(),
        source: "mem://big".to_owned(),
        text: "x".repeat((1 << 20) + 1),
    }];
    assert_eq!(
        code(IndexBuilder::new("idx", pipeline(), huge)),
        "rag_ingest_too_large"
    );
}

#[test]
fn a_wide_embedder_is_rejected_after_the_first_batch() {
    let mut builder = IndexBuilder::new("idx", pipeline(), documents(4)).unwrap();
    let batch = builder.next_batch().unwrap();
    // 4 chunks of 3 million dimensions: past the index byte budget.
    let wide = vec![vec![0.0; 3_000_000]; batch.len()];
    let error = builder.push(wide).unwrap_err();
    assert_eq!(error.code(), "rag_ingest_too_large");
}

#[test]
fn build_through_every_batch_produces_a_complete_index() {
    let embedder = HashEmbedder::default();
    let mut builder = IndexBuilder::new("idx", pipeline(), documents(20)).unwrap();
    while let Some(batch) = builder.next_batch() {
        builder.push(embedder.embed(&batch).unwrap()).unwrap();
    }
    let index = builder.finish().unwrap();
    assert_eq!(index.chunk_count(), 20);
    assert_eq!(index.id(), "idx");
    assert_eq!(index.embedding_dim(), STUB_EMBED_DIM);
    assert_eq!(index.pipeline().embedding.model, STUB_EMBED_MODEL);
    assert_eq!(index.documents().len(), 20);
    assert!((index.norm() - 1.0).abs() < f32::EPSILON);
}
