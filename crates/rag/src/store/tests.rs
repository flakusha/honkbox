//! Round trip, replacement, version rejection, path safety and evidence of
//! the store.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::{EVIDENCE_FILE, INDEX_FILE, IndexStore, MAX_INDEX_ID_CHARS, validate_id};
use crate::build::{EMBED_BATCH, IndexBuilder};
use crate::chunk::Document;
use crate::error::RagError;
use crate::eval::{self, suite::BUILTIN};
use crate::index::Index;
use crate::pipeline::PipelineVersions;
use crate::seams::{Embedder, HashEmbedder, Reranker, StubReranker};

/// Per-test directory under the system temp dir; removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let path = honkbox_residency::bucket_dir("rag-tests")
            .expect("tmp bucket")
            .join(format!("honkbox-rag-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir(&path).expect("fresh temp dir");
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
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

fn build(id: &str, count: usize) -> Index {
    let embedder = HashEmbedder::default();
    let pipeline = PipelineVersions::new(embedder.identity());
    let mut builder = IndexBuilder::new(id, pipeline, documents(count)).unwrap();
    while let Some(batch) = builder.next_batch() {
        builder.push(embedder.embed(&batch).unwrap()).unwrap();
    }
    builder.finish().unwrap()
}

fn rewrite(file: &Path, from: &str, to: &str) {
    let text = fs::read_to_string(file).unwrap();
    assert!(text.contains(from), "{from} not in {}", file.display());
    fs::write(file, text.replacen(from, to, 1)).unwrap();
}

#[test]
fn save_load_round_trip_preserves_everything() {
    let dir = TempDir::new("roundtrip");
    let store = IndexStore::new(&dir.0);
    let index = build("notes", EMBED_BATCH + 2);
    store.save(&index, false).unwrap();
    let file = dir.0.join("rag").join("notes").join(INDEX_FILE);
    assert!(file.is_file());
    assert!(!file.with_file_name("index.json.part").exists());
    let loaded = store.load("notes").unwrap();
    assert_eq!(loaded.id(), "notes");
    assert_eq!(loaded.pipeline(), index.pipeline());
    assert_eq!(loaded.documents(), index.documents());
    assert_eq!(loaded.chunks(), index.chunks());
    assert_eq!(loaded.norm().to_bits(), index.norm().to_bits());
    let query = vec![1.0; loaded.embedding_dim()];
    assert_eq!(
        loaded.search("document number 5", &query, 4).unwrap(),
        index.search("document number 5", &query, 4).unwrap()
    );
}

#[test]
fn save_refuses_to_replace_unless_asked() {
    let dir = TempDir::new("replace");
    let store = IndexStore::new(&dir.0);
    store.save(&build("notes", 1), false).unwrap();
    let error = store.save(&build("notes", 2), false).unwrap_err();
    assert_eq!(error, RagError::IndexExists("notes".to_owned()));
    assert_eq!(store.load("notes").unwrap().chunk_count(), 1);
    store.save(&build("notes", 3), true).unwrap();
    assert_eq!(store.load("notes").unwrap().chunk_count(), 3);
}

#[test]
fn unknown_indexes_are_not_found_and_bad_ids_never_reach_the_disk() {
    let dir = TempDir::new("missing");
    let store = IndexStore::new(&dir.0);
    assert_eq!(
        store.load("absent").unwrap_err(),
        RagError::IndexNotFound("absent".to_owned())
    );
    assert_eq!(
        store.delete("absent").unwrap_err(),
        RagError::IndexNotFound("absent".to_owned())
    );
    assert_eq!(
        store.load("../escape").unwrap_err().code(),
        "rag_invalid_index_id"
    );
    assert!(!dir.0.join("escape").exists());
}

#[test]
fn delete_removes_the_index_directory() {
    let dir = TempDir::new("delete");
    let store = IndexStore::new(&dir.0);
    store.save(&build("notes", 1), false).unwrap();
    store.save(&build("other", 1), false).unwrap();
    store.delete("notes").unwrap();
    assert!(!dir.0.join("rag").join("notes").exists());
    assert!(store.load("other").is_ok());
}

#[test]
fn foreign_format_parser_and_chunker_versions_are_rejected() {
    let dir = TempDir::new("versions");
    let store = IndexStore::new(&dir.0);
    store.save(&build("notes", 1), false).unwrap();
    let file = dir.0.join("rag").join("notes").join(INDEX_FILE);
    let reload = || store.load("notes").unwrap_err().code();
    rewrite(&file, "\"format_version\":1", "\"format_version\":2");
    assert_eq!(reload(), "rag_unsupported_version");
    rewrite(&file, "\"format_version\":2", "\"format_version\":1");
    rewrite(&file, "sentence-v1", "sentence-v0");
    assert_eq!(reload(), "rag_unsupported_version");
    rewrite(&file, "sentence-v0", "sentence-v1");
    rewrite(&file, "text-v1", "text-v2");
    assert_eq!(reload(), "rag_unsupported_version");
    rewrite(&file, "text-v2", "text-v1");
    assert!(store.load("notes").is_ok());
}

#[test]
fn another_embedding_model_is_refused_by_name() {
    let dir = TempDir::new("embedding");
    let store = IndexStore::new(&dir.0);
    store.save(&build("notes", 1), false).unwrap();
    let index = store.load("notes").unwrap();
    let other = crate::seams::EmbedderIdentity {
        model: "another-embedder".to_owned(),
        backend: "stub-embed".to_owned(),
    };
    assert_eq!(
        index
            .pipeline()
            .matches_embedding(&other)
            .unwrap_err()
            .code(),
        "rag_embedding_mismatch"
    );
    assert_eq!(
        index
            .pipeline()
            .matches_embedding(&index.pipeline().embedding)
            .unwrap(),
        ()
    );
}

#[test]
fn broken_files_are_corrupt_never_partially_loaded() {
    let dir = TempDir::new("corrupt");
    let store = IndexStore::new(&dir.0);
    store.save(&build("notes", 1), false).unwrap();
    let file = dir.0.join("rag").join("notes").join(INDEX_FILE);
    let reload = || store.load("notes").unwrap_err().code();
    fs::write(&file, "{\"format_version\":1,").unwrap();
    assert_eq!(reload(), "rag_corrupt_index");
    store.save(&build("notes", 1), true).unwrap();
    rewrite(
        &file,
        "\"format_version\":1",
        "\"surprise\":1,\"format_version\":1",
    );
    assert_eq!(reload(), "rag_corrupt_index");
    store.save(&build("notes", 1), true).unwrap();
    fs::write(&file, b"\xff\xfe not json").unwrap();
    assert_eq!(reload(), "rag_corrupt_index");
    store.save(&build("notes", 1), true).unwrap();
    rewrite(&file, "\"chars\":", "\"chars\":0,\"ignored\":");
    assert_eq!(reload(), "rag_corrupt_index");
}

#[test]
fn index_ids_cannot_name_paths() {
    for bad in ["", "Notes", "a b", "a/b", "../x", "a.b", "a\\b", "nôtés"] {
        assert_eq!(
            validate_id(bad).unwrap_err().code(),
            "rag_invalid_index_id",
            "{bad:?}"
        );
    }
    assert_eq!(validate_id("a-b-9").unwrap(), ());
    let long = "a".repeat(MAX_INDEX_ID_CHARS + 1);
    assert!(validate_id(&long).is_err());
    assert!(validate_id(&long[..MAX_INDEX_ID_CHARS]).is_ok());
}

#[test]
fn evidence_round_trips_and_applies_only_to_its_configuration() {
    let dir = TempDir::new("evidence");
    let store = IndexStore::new(&dir.0);
    assert!(store.evidence().unwrap().is_none());
    let embedder = HashEmbedder::default();
    let report = eval::evaluate(
        &BUILTIN,
        |texts| embedder.embed(texts),
        Some(&StubReranker),
        embedder.identity(),
    )
    .unwrap();
    store.save_evidence(&report).unwrap();
    let loaded = store.evidence().unwrap().expect("stored evidence");
    assert_eq!(loaded.suite, report.suite);
    assert_eq!(loaded.queries, report.queries);
    assert_eq!(loaded.embedding, report.embedding);
    assert_eq!(loaded.reranker, report.reranker);
    assert_eq!(loaded.gate, report.gate);
    let stages = [
        (loaded.hybrid, report.hybrid),
        (
            loaded.rerank.expect("stored rerank stage"),
            report.rerank.expect("report rerank stage"),
        ),
    ];
    for (stored, original) in stages {
        let values = [
            (stored.recall_at_10, original.recall_at_10),
            (stored.ndcg_at_10, original.ndcg_at_10),
            (stored.mean_latency_ms, original.mean_latency_ms),
        ];
        for (stored, original) in values {
            assert!((stored - original).abs() < 1e-12, "{stored} vs {original}");
        }
    }
    let evidence = dir.0.join("rag").join(EVIDENCE_FILE);
    assert!(!evidence.with_file_name("eval.json.part").exists());
    let identity = embedder.identity();
    let reranker = StubReranker.identity();
    assert_eq!(
        report.applies(Some(&reranker), &identity),
        Some(report.gate)
    );
    assert_eq!(report.applies(None, &identity), Some(report.gate));
    assert_eq!(report.applies(Some("another-reranker"), &identity), None);
    fs::write(evidence, "{not json").unwrap();
    assert_eq!(store.evidence().unwrap_err().code(), "rag_corrupt_index");
}
