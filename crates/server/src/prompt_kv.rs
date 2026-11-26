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
    /// layout — never the request's bare slug or alias.
    fn cache_key(
        identity: &ResolvedIdentity,
        layout: PrefixLayout,
    ) -> Result<String, PromptKvError> {
        if identity.key.len() != 64 || !identity.key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(PromptKvError::Store(
                "prefix identity key must be 64 hex digits".to_owned(),
            ));
        }
        let stored = StoredLayout::from_layout(layout);
        Ok(format!(
            "v{SNAPSHOT_VERSION}|{}|{}|{}|{}|{}",
            identity.key, stored.prefix_tokens, stored.layers, stored.kv_dim, stored.quant
        ))
    }
}
