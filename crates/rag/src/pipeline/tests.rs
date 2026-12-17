//! Pipeline identity gates: hand-edited identities, stale versions and
//! mismatched embedders are all rejected with the named error variant.

use super::PipelineVersions;
use crate::chunk;
use crate::error::RagError;
use crate::seams::EmbedderIdentity;

fn versions() -> PipelineVersions {
    PipelineVersions::new(EmbedderIdentity {
        model: "llm:some-embedder".to_owned(),
        backend: "stub-embed".to_owned(),
    })
}

#[test]
fn empty_or_whitespace_identity_is_corrupt_index() {
    let mut v = versions();
    v.parser = String::new();
    assert_eq!(
        v.check(),
        Err(RagError::CorruptIndex(
            "parser identity must be non-empty and free of control characters".to_owned()
        ))
    );

    let mut v = versions();
    v.embedding.model = "   ".to_owned();
    assert_eq!(
        v.check(),
        Err(RagError::CorruptIndex(
            "embedding model identity must be non-empty and free of control characters".to_owned()
        ))
    );

    let mut v = versions();
    v.reranker = Some(" \t ".to_owned());
    assert_eq!(
        v.check(),
        Err(RagError::CorruptIndex(
            "reranker identity must be non-empty and free of control characters".to_owned()
        ))
    );
}

#[test]
fn control_character_in_identity_is_corrupt_index() {
    let mut v = versions();
    v.chunker = "chunker\n1".to_owned();
    assert_eq!(
        v.check(),
        Err(RagError::CorruptIndex(
            "chunker identity must be non-empty and free of control characters".to_owned()
        ))
    );

    let mut v = versions();
    v.embedding.backend = "backend\u{7}".to_owned();
    assert_eq!(
        v.check(),
        Err(RagError::CorruptIndex(
            "embedding backend identity must be non-empty and free of control characters"
                .to_owned()
        ))
    );
}

#[test]
fn current_pipeline_passes_check() {
    assert_eq!(versions().check(), Ok(()));
}

#[test]
fn stale_parser_or_chunker_is_unsupported_version() {
    let v = versions();
    let stale = PipelineVersions {
        parser: "0".to_owned(),
        ..v.clone()
    };
    assert_eq!(
        stale.matches(chunk::PARSER_VERSION, chunk::CHUNKER_VERSION),
        Err(RagError::UnsupportedVersion(format!(
            "index was chunked by {} / {}; this build is {} / {}",
            "0",
            stale.chunker,
            chunk::PARSER_VERSION,
            chunk::CHUNKER_VERSION
        )))
    );

    let stale = PipelineVersions {
        chunker: "old".to_owned(),
        ..v.clone()
    };
    assert_eq!(
        stale.matches(chunk::PARSER_VERSION, chunk::CHUNKER_VERSION),
        Err(RagError::UnsupportedVersion(format!(
            "index was chunked by {} / {}; this build is {} / {}",
            stale.parser,
            "old",
            chunk::PARSER_VERSION,
            chunk::CHUNKER_VERSION
        )))
    );
}

#[test]
fn current_parser_and_chunker_match() {
    let v = versions();
    assert_eq!(
        v.matches(chunk::PARSER_VERSION, chunk::CHUNKER_VERSION),
        Ok(())
    );
}

#[test]
fn different_embedder_is_embedding_mismatch() {
    let v = versions();
    let other = EmbedderIdentity {
        model: "llm:another-embedder".to_owned(),
        backend: "stub-embed".to_owned(),
    };
    assert_eq!(
        v.matches_embedding(&other),
        Err(RagError::EmbeddingMismatch(format!(
            "index was embedded by {}/{}; this server embeds with {}/{}",
            "llm:some-embedder", "stub-embed", other.model, other.backend
        )))
    );
}

#[test]
fn same_embedder_matches() {
    let v = versions();
    let same = EmbedderIdentity {
        model: "llm:some-embedder".to_owned(),
        backend: "stub-embed".to_owned(),
    };
    assert_eq!(v.matches_embedding(&same), Ok(()));
}
