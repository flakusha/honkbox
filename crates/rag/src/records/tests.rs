//! Record consistency: every corruption `read_index` must catch before
//! retrieval surfaces as `RagError::CorruptIndex`; unknown fields are denied
//! on the stored shapes themselves.

use super::{StoredChunk, StoredDocument, check_records};
use crate::chunk::Chunk;
use crate::error::RagError;

fn document() -> StoredDocument {
    StoredDocument {
        id: "doc".to_owned(),
        source: "notes.md".to_owned(),
        chars: 5,
    }
}

fn chunk() -> StoredChunk {
    StoredChunk {
        chunk: Chunk {
            id: "doc#0".to_owned(),
            document_id: "doc".to_owned(),
            source: "notes.md".to_owned(),
            ordinal: 0,
            char_start: 0,
            char_end: 5,
            text: "hello".to_owned(),
        },
        vector: vec![1.0, 0.0],
    }
}

#[test]
fn consistent_records_pass() {
    assert_eq!(check_records(&[document()], &[chunk()], 1.0), Ok(()));
}

#[test]
fn duplicate_document_id_is_corrupt_index() {
    let err = check_records(&[document(), document()], &[chunk()], 1.0).unwrap_err();
    assert_eq!(
        err,
        RagError::CorruptIndex("duplicate document \"doc\"".to_owned())
    );
}

#[test]
fn chunk_offset_outside_its_document_is_corrupt_index() {
    let mut stored = chunk();
    stored.chunk.char_end = 6;
    let err = check_records(&[document()], &[stored], 1.0).unwrap_err();
    assert_eq!(
        err,
        RagError::CorruptIndex("chunk doc#0 points outside its document".to_owned())
    );
}

#[test]
fn mixed_embedding_dimensions_are_corrupt_index() {
    let mut other = chunk();
    other.chunk.id = "doc#1".to_owned();
    other.vector = vec![0.5];
    let err = check_records(&[document()], &[chunk(), other], 1.0).unwrap_err();
    assert_eq!(
        err,
        RagError::CorruptIndex("chunk doc#1 has another vector dimension".to_owned())
    );
}

#[test]
fn non_finite_vector_value_is_corrupt_index() {
    let mut stored = chunk();
    stored.vector[0] = f32::NAN;
    let err = check_records(&[document()], &[stored], 1.0).unwrap_err();
    assert_eq!(
        err,
        RagError::CorruptIndex("chunk doc#0 has a non-finite vector entry".to_owned())
    );
}

#[test]
fn stored_document_denies_unknown_fields() {
    let err =
        serde_json::from_str::<StoredDocument>(r#"{"id":"doc","source":"s","chars":1,"typo":0}"#)
            .unwrap_err();
    assert!(err.to_string().contains("unknown field `typo`"));
}

#[test]
fn stored_chunk_denies_unknown_fields() {
    let err = serde_json::from_str::<StoredChunk>(
        r#"{"chunk":{"id":"d#0","document_id":"d","source":"s","ordinal":0,"char_start":0,"char_end":1,"text":"a"},"vector":[1.0],"extra":true}"#,
    )
    .unwrap_err();
    assert!(err.to_string().contains("unknown field `extra`"));
}
