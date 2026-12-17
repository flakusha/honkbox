//! Persistent prompt-prefix snapshot records.
//!
//! This stores *opaque bytes supplied by a backend* — it never synthesizes
//! K/V tensors. A real K/V snapshot needs llama.cpp slot save/load hooks;
//! until then this module is only the identity-bound, atomic, bounded
//! persistence layer those hooks will feed.
//!
//! Every record is keyed by the verified inference identity and the exact
//! declared [`PrefixLayout`]. There is no bare-slug fallback and no layout
//! coercion: a restore under a different identity is a miss, a restore with
//! a different layout is a named rejection.

use std::fmt;
use std::path::Path;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::routes::cache::PersistentCache;
use crate::swap::{PrefixLayout, ResolvedIdentity};

/// Bumped whenever the on-disk record shape changes. Unknown versions are
/// refused by name rather than decoded optimistically.
pub const SNAPSHOT_VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredLayout {
    prefix_tokens: u32,
    layers: u32,
    kv_dim: u32,
    quant: String,
}

impl StoredLayout {
    fn from_layout(layout: PrefixLayout) -> Self {
        Self {
            prefix_tokens: layout.prefix_tokens,
            layers: layout.layers,
            kv_dim: layout.kv_dim,
            quant: layout.quant.label().to_owned(),
        }
    }

    fn matches(&self, layout: PrefixLayout) -> bool {
        self == &Self::from_layout(layout)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct SnapshotRecord {
    version: u32,
    identity_key: String,
    layout: StoredLayout,
    bytes: Vec<u8>,
}

/// Named failures of the persistence layer. Corrupt or expired entries are
/// misses, not errors; a mismatch between a verified identity/layout and a
/// stored record is always named.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PromptKvError {
    /// Store construction or I/O failed.
    Store(String),
    /// The entry was written by an unsupported snapshot schema version.
    UnsupportedVersion(u32),
    /// The record's verified identity key is not the caller's.
    IdentityMismatch,
    /// The record holds a different exact K/V layout.
    LayoutMismatch,
}

impl fmt::Display for PromptKvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Store(msg) => write!(f, "prompt KV store error: {msg}"),
            Self::UnsupportedVersion(version) => {
                write!(f, "unsupported prompt KV snapshot version {version}")
            }
            Self::IdentityMismatch => write!(f, "prompt KV identity mismatch"),
            Self::LayoutMismatch => write!(f, "prompt KV layout mismatch"),
        }
    }
}

impl std::error::Error for PromptKvError {}

/// Bounded, content-keyed store for backend-provided prefix snapshot bytes.
pub struct PromptKvStore {
    cache: PersistentCache,
}

impl PromptKvStore {
    pub fn try_new(
        data_dir: &Path,
        max_entries: usize,
        max_bytes: u64,
        ttl: Duration,
    ) -> Result<Self, String> {
        Ok(Self {
            cache: PersistentCache::try_new(data_dir, "prompt-kv", max_entries, max_bytes, ttl)?,
        })
    }

    /// Atomically commit `snapshot` for `identity` + `layout`. An empty
    /// snapshot is rejected: there is nothing to restore and writing one
    /// would look like a hit for a backend that produced no state.
    pub fn save(
        &self,
        identity: &ResolvedIdentity,
        layout: PrefixLayout,
        snapshot: &[u8],
    ) -> Result<(), PromptKvError> {
        if snapshot.is_empty() {
            return Err(PromptKvError::Store("empty snapshot".to_owned()));
        }
        self.cache
            .put(
                &Self::cache_key(identity, layout)?,
                &SnapshotRecord {
                    version: SNAPSHOT_VERSION,
                    identity_key: identity.key.clone(),
                    layout: StoredLayout::from_layout(layout),
                    bytes: snapshot.to_vec(),
                },
            )
            .map_err(PromptKvError::Store)
    }

    /// Restore the exact bytes previously committed for `identity` +
    /// `layout`. `Ok(None)` is a miss (absent, expired or corrupt); a
    /// differing verified identity or exact layout is refused by name.
    pub fn restore(
        &self,
        identity: &ResolvedIdentity,
        layout: PrefixLayout,
    ) -> Result<Option<Vec<u8>>, PromptKvError> {
        let key = Self::cache_key(identity, layout)?;
        let Some(record) = self.cache.get::<SnapshotRecord>(&key).unwrap_or(None) else {
            return Ok(None);
        };
        if record.version != SNAPSHOT_VERSION {
            return Err(PromptKvError::UnsupportedVersion(record.version));
        }
        if record.identity_key != identity.key {
            return Err(PromptKvError::IdentityMismatch);
        }
        if !record.layout.matches(layout) {
            return Err(PromptKvError::LayoutMismatch);
        }
        Ok(Some(record.bytes))
    }

    /// The cache key carries only the verified identity key and the exact
    /// layout — never the request's bare slug or alias. The key must be
    /// the 64 lowercase hex every resolver's `InferenceIdentity::key`
    /// emits; another case is refused by name, never normalized, so one
    /// identity never owns two entries.
    fn cache_key(
        identity: &ResolvedIdentity,
        layout: PrefixLayout,
    ) -> Result<String, PromptKvError> {
        if identity.key.len() != 64
            || !identity
                .key
                .bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        {
            return Err(PromptKvError::Store(
                "prefix identity key must be 64 lowercase hex digits".to_owned(),
            ));
        }
        let stored = StoredLayout::from_layout(layout);
        Ok(format!(
            "v{SNAPSHOT_VERSION}|{}|{}|{}|{}|{}",
            identity.key, stored.prefix_tokens, stored.layers, stored.kv_dim, stored.quant
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs;
    use std::path::PathBuf;
    use std::thread::sleep;

    use honkbox_llm_worker::KvQuant;
    use serde_json::json;

    /// A well-formed verified identity key (64 lowercase hex digits).
    const KEY: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    /// Per-test scratch directory under the system temp dir, removed on drop.
    struct Scratch(PathBuf);

    impl Scratch {
        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn scratch(tag: &str) -> Scratch {
        let pid = std::process::id();
        let dir = honkbox_residency::bucket_dir("server-tests")
            .expect("tmp bucket")
            .join(format!("honkbox-prompt-kv-{tag}-{pid}"));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("scratch dir created");
        Scratch(dir)
    }

    fn identity(key: &str, slug: &str) -> ResolvedIdentity {
        ResolvedIdentity {
            key: key.to_owned(),
            slug: slug.to_owned(),
        }
    }

    fn layout(quant: KvQuant) -> PrefixLayout {
        PrefixLayout {
            prefix_tokens: 128,
            layers: 32,
            kv_dim: 4096,
            quant,
        }
    }

    fn open(dir: &Path, max_entries: usize, max_bytes: u64, ttl: Duration) -> PromptKvStore {
        PromptKvStore::try_new(dir, max_entries, max_bytes, ttl).expect("prompt KV store")
    }

    fn an_hour() -> Duration {
        Duration::from_secs(3_600)
    }

    fn bad_key_error() -> PromptKvError {
        PromptKvError::Store("prefix identity key must be 64 lowercase hex digits".to_owned())
    }

    /// A record planted under a caller's key, written as if by another
    /// identity, layout or schema version.
    fn foreign_record(version: u32, identity_key: &str, quant: KvQuant) -> SnapshotRecord {
        SnapshotRecord {
            version,
            identity_key: identity_key.to_owned(),
            layout: StoredLayout::from_layout(layout(quant)),
            bytes: vec![7; 4],
        }
    }

    /// Exact opaque bytes come back for the same identity + layout — also
    /// after the store is rebuilt — and a later save for the same key
    /// replaces the earlier snapshot.
    #[test]
    fn save_then_restore_round_trips_the_exact_bytes() {
        let dir = scratch("round-trip");
        let id = identity(KEY, "llm:alpha");
        let shape = layout(KvQuant::F16);
        let first = open(dir.path(), 8, 64 * 1024, an_hour());
        first.save(&id, shape, b"\x00kv-bytes\xff").expect("save");
        let reopened = open(dir.path(), 8, 64 * 1024, an_hour());
        assert_eq!(
            reopened.restore(&id, shape),
            Ok(Some(b"\x00kv-bytes\xff".to_vec()))
        );
        reopened
            .save(&id, shape, b"replacement")
            .expect("second save");
        assert_eq!(
            reopened.restore(&id, shape),
            Ok(Some(b"replacement".to_vec()))
        );
    }

    /// Nothing is stored for a refused call: an empty snapshot is an error
    /// by name, and an identity key that is not 64 hex digits is refused
    /// before the store is touched — on restore as on save.
    #[test]
    fn empty_snapshots_and_short_identity_keys_are_refused_before_writing() {
        let dir = scratch("refusals");
        let store = open(dir.path(), 8, 64 * 1024, an_hour());
        let shape = layout(KvQuant::F16);
        assert_eq!(
            store.save(&identity(KEY, "llm:alpha"), shape, &[]),
            Err(PromptKvError::Store("empty snapshot".to_owned()))
        );
        let bare = identity("llm:alpha", "llm:alpha");
        assert_eq!(store.save(&bare, shape, b"bytes"), Err(bad_key_error()));
        assert_eq!(store.restore(&bare, shape), Err(bad_key_error()));
        assert_eq!(
            fs::read_dir(dir.path()).expect("data dir").count(),
            0,
            "a refused call writes nothing"
        );
    }

    /// An uppercase key is refused by name, never normalized: every
    /// resolver's key is the lowercase hex `InferenceIdentity::key` emits,
    /// so another case is not a verified identity — and nothing is written.
    #[test]
    fn uppercase_identity_key_is_refused_by_name_and_writes_nothing() {
        let dir = scratch("uppercase-key");
        let store = open(dir.path(), 8, 64 * 1024, an_hour());
        let shape = layout(KvQuant::F16);
        let upper = identity(&KEY.to_ascii_uppercase(), "llm:alpha");
        assert_eq!(store.save(&upper, shape, b"bytes"), Err(bad_key_error()));
        assert_eq!(store.restore(&upper, shape), Err(bad_key_error()));
        assert_eq!(
            fs::read_dir(dir.path()).expect("data dir").count(),
            0,
            "a refused call writes nothing"
        );
    }

    /// The cache key is `v<version>|<identity key>|<tokens>|<layers>|<kv dim>|<quant>`:
    /// the verified identity key and the exact layout and nothing else — a
    /// slug or alias never takes part, and no layout field can be shared.
    #[test]
    fn cache_key_binds_the_identity_key_and_every_layout_field_but_no_slug() {
        let base = layout(KvQuant::F16);
        let expected = format!("v{SNAPSHOT_VERSION}|{KEY}|128|32|4096|f16");
        assert_eq!(
            PromptKvStore::cache_key(&identity(KEY, "llm:alpha"), base),
            Ok(expected.clone())
        );
        // The alias is bookkeeping only: the same verified key is one entry.
        assert_eq!(
            PromptKvStore::cache_key(&identity(KEY, "llm:alias-of-alpha"), base),
            Ok(expected)
        );
        let key_of = |candidate: &ResolvedIdentity, shape: PrefixLayout| {
            PromptKvStore::cache_key(candidate, shape).expect("valid key")
        };
        let base_key = key_of(&identity(KEY, "llm:alpha"), base);
        for other in [
            layout(KvQuant::Q8_0),
            PrefixLayout {
                prefix_tokens: 64,
                ..base
            },
            PrefixLayout { layers: 16, ..base },
            PrefixLayout {
                kv_dim: 1024,
                ..base
            },
        ] {
            assert_ne!(key_of(&identity(KEY, "llm:alpha"), other), base_key);
        }
        assert_ne!(
            key_of(&identity(&"f".repeat(64), "llm:alpha"), base),
            base_key
        );
    }

    /// The stored record is a versioned shape of the identity key, the
    /// nested exact layout and the opaque bytes — the names
    /// `SNAPSHOT_VERSION` guards — and a layout matches only exactly.
    #[test]
    fn stored_record_keeps_its_versioned_shape_and_layout_match_is_exact() {
        let record = SnapshotRecord {
            version: SNAPSHOT_VERSION,
            identity_key: KEY.to_owned(),
            layout: StoredLayout::from_layout(layout(KvQuant::F16)),
            bytes: vec![1, 2, 3],
        };
        assert_eq!(
            serde_json::to_value(&record).expect("serializes"),
            json!({
                "version": 1,
                "identity_key": KEY,
                "bytes": [1, 2, 3],
                "layout": { "prefix_tokens": 128, "layers": 32, "kv_dim": 4096, "quant": "f16" },
            })
        );
        assert_eq!(SNAPSHOT_VERSION, 1);
        let stored = StoredLayout::from_layout(layout(KvQuant::F16));
        assert!(stored.matches(layout(KvQuant::F16)));
        assert!(!stored.matches(layout(KvQuant::Bf16)));
        assert!(!stored.matches(PrefixLayout {
            layers: 31,
            ..layout(KvQuant::F16)
        }));
    }

    /// A record found under the caller's own key that was not written for
    /// it is refused by name, never restored: an unsupported schema
    /// version, another identity, or another layout.
    #[test]
    fn a_record_that_disagrees_with_its_caller_is_refused_by_name() {
        let dir = scratch("named-refusals");
        let store = open(dir.path(), 8, 64 * 1024, an_hour());
        let id = identity(KEY, "llm:alpha");
        let shape = layout(KvQuant::F16);
        let key = PromptKvStore::cache_key(&id, shape).expect("cache key");
        let cases = [
            (
                foreign_record(7, KEY, KvQuant::F16),
                Err(PromptKvError::UnsupportedVersion(7)),
            ),
            (
                foreign_record(SNAPSHOT_VERSION, &"f".repeat(64), KvQuant::F16),
                Err(PromptKvError::IdentityMismatch),
            ),
            (
                foreign_record(SNAPSHOT_VERSION, KEY, KvQuant::Q8_0),
                Err(PromptKvError::LayoutMismatch),
            ),
        ];
        for (seeded, expected) in cases {
            store.cache.put(&key, &seeded).expect("seeded record");
            assert_eq!(store.restore(&id, shape), expected);
        }
    }

    /// An expired entry is a miss, not an error.
    #[test]
    fn an_expired_entry_is_a_miss() {
        let dir = scratch("expired");
        let id = identity(KEY, "llm:alpha");
        let shape = layout(KvQuant::F16);
        let store = open(dir.path(), 8, 64 * 1024, Duration::from_millis(40));
        store.save(&id, shape, b"state").expect("save");
        // The outcome only becomes more expired the longer the sleep takes.
        sleep(Duration::from_millis(250));
        assert_eq!(store.restore(&id, shape), Ok(None));
    }

    /// The store is bounded by construction: a zero entry count, byte
    /// budget or TTL is refused instead of opening an unbounded store, and
    /// nothing is created on disk.
    #[test]
    fn zero_limits_are_refused_at_construction() {
        let dir = scratch("zero-limits");
        for (entries, max_bytes, ttl) in [
            (0, 1024, an_hour()),
            (4, 0, an_hour()),
            (4, 1024, Duration::ZERO),
        ] {
            let Err(err) = PromptKvStore::try_new(dir.path(), entries, max_bytes, ttl) else {
                panic!("a zero limit must be refused");
            };
            assert!(err.contains("nonzero"), "{err}");
        }
        assert_eq!(fs::read_dir(dir.path()).expect("data dir").count(), 0);
    }

    /// A snapshot whose envelope exceeds the byte budget is refused with
    /// the budget named, and leaves nothing to restore.
    #[test]
    fn a_snapshot_over_the_byte_budget_is_refused() {
        let dir = scratch("byte-budget");
        let id = identity(KEY, "llm:alpha");
        let shape = layout(KvQuant::F16);
        let store = open(dir.path(), 4, 256, an_hour());
        let big = vec![0u8; 512];
        assert!(matches!(
            store.save(&id, shape, &big),
            Err(PromptKvError::Store(ref msg)) if msg.contains("byte budget")
        ));
        assert_eq!(store.restore(&id, shape), Ok(None));
    }

    /// Error text is part of the operator surface.
    #[test]
    fn prompt_kv_errors_display_their_documented_text() {
        assert_eq!(
            PromptKvError::Store("disk".to_owned()).to_string(),
            "prompt KV store error: disk"
        );
        assert_eq!(
            PromptKvError::UnsupportedVersion(9).to_string(),
            "unsupported prompt KV snapshot version 9"
        );
        assert_eq!(
            PromptKvError::IdentityMismatch.to_string(),
            "prompt KV identity mismatch"
        );
        assert_eq!(
            PromptKvError::LayoutMismatch.to_string(),
            "prompt KV layout mismatch"
        );
    }
}
