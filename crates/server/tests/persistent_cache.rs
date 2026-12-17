//! Persistent cache atomicity, corruption, quota, and restart contracts.

#[path = "../src/cache.rs"]
mod cache;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use cache::PersistentCache;

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
    let dir = honkbox_residency::bucket_dir("server-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-persistent-cache-{tag}-{}-{id}",
            std::process::id()
        ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

fn store(dir: &Path, entries: usize, bytes: u64, ttl: Duration) -> PersistentCache {
    PersistentCache::try_new(dir, "test", entries, bytes, ttl).expect("store")
}

fn json_files(dir: &Path) -> Vec<PathBuf> {
    let root = dir.join("cache/test");
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("json"))
        .collect()
}

#[test]
fn round_trip_survives_new_store_and_namespaces_are_isolated() {
    let dir = temp_dir("round-trip");
    let first = store(&dir, 8, 64 * 1024, Duration::from_secs(60));
    first.put("key-a", &"value-a").expect("put");
    let restarted = store(&dir, 8, 64 * 1024, Duration::from_secs(60));
    assert_eq!(
        restarted.get::<String>("key-a").expect("get").as_deref(),
        Some("value-a")
    );
    assert!(restarted.get::<String>("key-b").expect("get").is_none());

    let other = PersistentCache::try_new(&dir, "other", 8, 64 * 1024, Duration::from_secs(60))
        .expect("other store");
    assert!(other.get::<String>("key-a").expect("get").is_none());
}

#[test]
fn corrupt_truncated_and_tampered_entries_are_misses() {
    let dir = temp_dir("corrupt");
    let cache = store(&dir, 8, 64 * 1024, Duration::from_secs(60));
    cache.put("key", &"value").expect("put");
    let path = json_files(&dir).pop().expect("entry");

    std::fs::write(&path, b"not-json").expect("corrupt");
    assert!(cache.get::<String>("key").is_err());
    assert!(!path.exists());

    cache.put("key", &"value").expect("reput");
    let mut value: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    value["payload"] = serde_json::json!("tampered");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).expect("tamper");
    assert!(cache.get::<String>("key").is_err());
    assert!(!path.exists());
}

#[test]
fn expired_entries_are_removed() {
    let dir = temp_dir("ttl");
    let cache = store(&dir, 8, 64 * 1024, Duration::from_millis(5));
    cache.put("key", &"value").expect("put");
    std::thread::sleep(Duration::from_millis(20));
    assert!(cache.get::<String>("key").expect("get").is_none());
    assert_eq!(json_files(&dir).len(), 0);
}

#[test]
fn entry_quota_evicts_oldest_and_keeps_current() {
    let dir = temp_dir("entries");
    let cache = store(&dir, 2, 64 * 1024, Duration::from_secs(60));
    cache.put("a", &1).expect("put a");
    cache.put("b", &2).expect("put b");
    cache.put("c", &3).expect("put c");
    assert_eq!(json_files(&dir).len(), 2);
    assert_eq!(cache.get::<i32>("c").expect("get"), Some(3));
    assert!(cache.get::<i32>("a").expect("get").is_none());
}

#[test]
fn byte_quota_rejects_oversized_entry_without_writing() {
    let dir = temp_dir("bytes");
    let cache = store(&dir, 8, 128, Duration::from_secs(60));
    assert!(cache.put("large", &vec![7_u8; 256]).is_err());
    assert_eq!(json_files(&dir).len(), 0);
}

#[test]
fn concurrent_same_key_writers_leave_one_valid_entry() {
    let dir = temp_dir("concurrent");
    let cache = store(&dir, 8, 64 * 1024, Duration::from_secs(60));
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| cache.put("same", &"value").expect("put"));
        }
    });
    assert_eq!(json_files(&dir).len(), 1);
    assert_eq!(
        cache.get::<String>("same").expect("get").as_deref(),
        Some("value")
    );
}

#[test]
fn orphan_parts_are_ignored_and_unsafe_limits_are_rejected() {
    let dir = temp_dir("parts");
    let cache = store(&dir, 8, 64 * 1024, Duration::from_secs(60));
    cache.put("key", &"value").expect("put");
    std::fs::write(dir.join("cache/test/orphan.part"), b"partial").expect("part");
    assert_eq!(
        cache.get::<String>("key").expect("get").as_deref(),
        Some("value")
    );
    assert!(cache.get::<String>("missing").expect("get").is_none());

    assert!(PersistentCache::try_new(&dir, "../escape", 1, 1, Duration::from_secs(1)).is_err());
    assert!(PersistentCache::try_new(&dir, "test", 0, 1, Duration::from_secs(1)).is_err());
    assert!(PersistentCache::try_new(&dir, "test", 1, 0, Duration::from_secs(1)).is_err());
    assert!(PersistentCache::try_new(&dir, "test", 1, 1, Duration::ZERO).is_err());
}
