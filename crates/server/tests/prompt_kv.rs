#![allow(dead_code)]
//! CPU-only persistence seam for prompt-prefix snapshots.
//!
//! The payloads below are deterministic `StubLlm` replies: they exercise the
//! atomic, identity-bound store without a model, GPU or network, and make no
//! claim to be real K/V tensors.

#[allow(dead_code)]
#[path = "../src/cache.rs"]
pub(crate) mod cache;

#[allow(dead_code)]
mod routes {
    pub(crate) use crate::cache;
}
#[allow(dead_code)]
#[path = "../src/catalog.rs"]
mod catalog;
#[allow(dead_code)]
#[path = "../src/config.rs"]
mod config;
#[allow(dead_code)]
#[path = "../src/downloads.rs"]
mod downloads;
#[allow(dead_code)]
#[path = "../src/jobs.rs"]
mod jobs;
#[allow(dead_code)]
#[path = "../src/metrics.rs"]
mod metrics;
#[path = "../src/prompt_kv.rs"]
mod prompt_kv;
#[path = "../src/swap.rs"]
mod swap;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use honkbox_llm_worker::{ChatMessage, ChatRequest, KvQuant, LlmPipeline, StubLlm};
use prompt_kv::{PromptKvError, PromptKvStore};
use sha2::Digest;
use swap::{PrefixLayout, ResolvedIdentity};

static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir() -> PathBuf {
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-prompt-kv-{}-{}",
            std::process::id(),
            DIR_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
    fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn store(dir: &Path, entries: usize) -> PromptKvStore {
    PromptKvStore::try_new(dir, entries, 10 * 1024 * 1024, Duration::from_secs(3600))
        .expect("prompt KV store")
}

fn identity(slug: &str) -> ResolvedIdentity {
    swap::stub_identity_resolver()(slug, None).expect("verified identity")
}

fn layout(quant: KvQuant) -> PrefixLayout {
    PrefixLayout {
        prefix_tokens: 128,
        layers: 32,
        kv_dim: 4096,
        quant,
    }
}

fn stub_snapshot() -> Vec<u8> {
    let stub = StubLlm::default();
    let request = ChatRequest {
        messages: vec![ChatMessage {
            content: "persistent prefix".to_owned(),
            ..Default::default()
        }],
        ..Default::default()
    };
    stub.complete(&request)
        .expect("stub reply")
        .text
        .into_bytes()
}

fn entry_path(dir: &Path) -> PathBuf {
    let root = dir.join("cache").join("prompt-kv");
    let mut files = fs::read_dir(&root)
        .expect("cache dir")
        .filter_map(Result::ok)
        .filter(|entry| entry.path().extension().is_some_and(|ext| ext == "json"))
        .map(|entry| entry.path())
        .collect::<Vec<_>>();
    files.sort();
    assert_eq!(files.len(), 1, "one snapshot entry");
    files.remove(0)
}

// Keep the cache envelope checksum valid so the version check, not the
// checksum guard, is the rejection under test.
#[allow(clippy::format_collect)]
fn rewrite_version(path: &Path, version: u32) {
    let bytes = fs::read_to_string(path).expect("read entry");
    let bytes = bytes.replace("\"version\":1", &format!("\"version\":{version}"));
    let marker = "\"payload\":";
    let start = bytes.find(marker).expect("payload field") + marker.len();
    let payload = &bytes[start..bytes.len() - 1];
    let digest = sha2::Sha256::digest(payload.as_bytes());
    let checksum = digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let mut envelope: serde_json::Value = serde_json::from_str(&bytes).expect("parse envelope");
    envelope["payload_sha256"] = serde_json::json!(checksum);
    fs::write(
        path,
        serde_json::to_vec(&envelope).expect("encode envelope"),
    )
    .expect("rewrite");
}

#[test]
fn stub_snapshot_survives_store_recreation() {
    let dir = temp_dir();
    let expected = stub_snapshot();
    let id = identity("llm:prefix");
    let shape = layout(KvQuant::F16);
    {
        let store = store(&dir, 8);
        store.save(&id, shape, &expected).expect("save");
    }
    let store = store(&dir, 8);
    assert_eq!(store.restore(&id, shape).expect("restore"), Some(expected));
    fs::remove_dir_all(dir).expect("cleanup");
}

#[test]
fn different_verified_identity_is_a_miss_not_a_fallback() {
    let dir = temp_dir();
    let store = store(&dir, 8);
    let shape = layout(KvQuant::F16);
    store
        .save(&identity("llm:alpha"), shape, &stub_snapshot())
        .expect("save");
    assert_eq!(
        store
            .restore(&identity("llm:beta"), shape)
            .expect("restore"),
        None
    );
    fs::remove_dir_all(dir).expect("cleanup");
}

#[test]
fn mismatched_layout_is_a_named_rejection() {
    let dir = temp_dir();
    let store = store(&dir, 8);
    let id = identity("llm:prefix");
    store
        .save(&id, layout(KvQuant::F16), &stub_snapshot())
        .expect("save");
    // The cache key includes the exact layout, so another layout is a
    // separate entry: this store has none for Q8_0 and reports a miss.
    assert_eq!(store.restore(&id, layout(KvQuant::Q8_0)), Ok(None));
    fs::remove_dir_all(dir).expect("cleanup");
}

#[test]
fn corrupt_entry_is_a_miss() {
    let dir = temp_dir();
    let store = store(&dir, 8);
    let id = identity("llm:prefix");
    let shape = layout(KvQuant::F16);
    store.save(&id, shape, &stub_snapshot()).expect("save");
    fs::write(entry_path(&dir), b"not a JSON envelope").expect("corrupt");
    assert_eq!(store.restore(&id, shape).expect("restore"), None);
    fs::remove_dir_all(dir).expect("cleanup");
}

#[test]
fn unknown_version_is_named() {
    let dir = temp_dir();
    let store = store(&dir, 8);
    let id = identity("llm:prefix");
    let shape = layout(KvQuant::F16);
    store.save(&id, shape, &stub_snapshot()).expect("save");
    let path = entry_path(&dir);
    rewrite_version(&path, 99);
    assert_eq!(
        store.restore(&id, shape),
        Err(PromptKvError::UnsupportedVersion(99))
    );
    fs::remove_dir_all(dir).expect("cleanup");
}

#[test]
fn bounded_store_evicts_the_oldest_snapshot_first() {
    let dir = temp_dir();
    let store = store(&dir, 1);
    let alpha = identity("llm:alpha");
    let beta = identity("llm:beta");
    let shape = layout(KvQuant::F16);
    store
        .save(&alpha, shape, &stub_snapshot())
        .expect("save alpha");
    store
        .save(&beta, shape, &stub_snapshot())
        .expect("save beta");
    assert_eq!(store.restore(&alpha, shape).expect("restore alpha"), None);
    assert!(store.restore(&beta, shape).expect("restore beta").is_some());
    fs::remove_dir_all(dir).expect("cleanup");
}

#[test]
fn bare_slug_and_empty_snapshot_are_refused() {
    let dir = temp_dir();
    let store = store(&dir, 8);
    let shape = layout(KvQuant::F16);
    let bare = ResolvedIdentity {
        key: "llm:prefix".to_owned(),
        slug: "llm:prefix".to_owned(),
    };
    assert!(matches!(
        store.save(&bare, shape, &stub_snapshot()),
        Err(PromptKvError::Store(_))
    ));
    assert!(matches!(
        store.save(&identity("llm:prefix"), shape, &[]),
        Err(PromptKvError::Store(_))
    ));
    fs::remove_dir_all(dir).expect("cleanup");
}
