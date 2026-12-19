//! Opt-in prefix/KV reuse store (TASK-llm-prefix-kv-reuse).
//!
//! Snapshots the target context's sequence state after a prompt prefill
//! (`state_seq_get_data_ext`) and restores it on a later request whose
//! verified identity key AND hashed token prefix match
//! (`state_seq_set_data_ext`), skipping the prefill of the cached prefix.
//! The store is bounded LRU inside the operator's VRAM budget; entries age
//! out by LRU (`forget_identity` has no production caller yet), and every lookup reports
//! hit/miss + prefill-latency delta on the response path the way
//! `spec_decode` stats do. Default OFF: absent configuration means
//! per-request fresh contexts; it also stays off for speculative runs
//! (draft state and a restored target snapshot are not proven compatible).
//!
//! Keying: (identity key from the server's verified swap identity, hash of
//! the exact prompt token slice). A same-path model replacement produces a
//! new identity key, so stale entries become unreachable and age out via
//! LRU - no cross-slug or cross-identity reuse. The `identity_options`
//! six-key contract is untouched: this store keys on the RESOLVED identity
//! key string, it adds no field to the identity record.

use std::collections::HashMap;
use std::collections::VecDeque;
use std::hash::{DefaultHasher, Hash, Hasher};

/// Configuration (`[llm] prefix_kv_reuse` + the `[models] vram_budget_bytes`
/// ceiling). `enabled = false` (the default) keeps the store completely out
/// of the request path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PrefixKvConfig {
    /// Operator opt-in. Default off.
    pub enabled: bool,
    /// The store's byte ceiling (the operator's `[models]
    /// vram_budget_bytes` ceiling bounds it; `0` = the feature stays off
    /// even when enabled - no budget, no reuse).
    pub budget_bytes: u64,
}

/// One store entry: the captured sequence state for one (identity, prefix)
/// pair plus its token count (a hit requires the same token count; a
/// different-length prompt that collided on the hash is a miss).
#[derive(Debug)]
struct Entry {
    bytes: Vec<u8>,
    token_count: u32,
    size: u64,
}

/// A lookup/store key: the server-verified identity key and the hashed
/// prompt token slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Key {
    identity: u64,
    prefix: u64,
}

/// Hash one identity string (the server's verified `ResolvedIdentity::key`).
#[must_use]
pub fn hash_identity(identity: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    identity.hash(&mut hasher);
    hasher.finish()
}

/// Hash a prompt token slice (token ids, in order; any hashable id type).
#[must_use]
pub fn hash_tokens<T: Hash>(tokens: &[T]) -> u64 {
    let mut hasher = DefaultHasher::new();
    for token in tokens {
        token.hash(&mut hasher);
    }
    hasher.finish()
}

/// Bounded LRU store of captured prefix KV states.
#[derive(Debug)]
pub struct PrefixKvStore {
    config: PrefixKvConfig,
    entries: HashMap<Key, Entry>,
    order: VecDeque<Key>,
    used: u64,
    hits: u64,
    misses: u64,
}

impl Default for PrefixKvStore {
    fn default() -> Self {
        Self::new(PrefixKvConfig::default())
    }
}

impl PrefixKvStore {
    /// A store with the given (default-off) configuration.
    #[must_use]
    pub fn new(config: PrefixKvConfig) -> Self {
        Self {
            config,
            entries: HashMap::new(),
            order: VecDeque::new(),
            used: 0,
            hits: 0,
            misses: 0,
        }
    }

    /// True when a lookup/store may proceed (enabled AND a byte budget).
    #[must_use]
    pub fn active(&self) -> bool {
        self.config.enabled && self.config.budget_bytes > 0
    }

    /// Look up the snapshot for a verified identity + prompt tokens. A hit
    /// refreshes recency and counts; a miss counts. Both are reported by
    /// the run path.
    #[must_use]
    pub fn get(&mut self, identity: &str, prefix_hash: u64, token_count: u32) -> Option<&[u8]> {
        if !self.active() {
            return None;
        }
        let key = Key {
            identity: hash_identity(identity),
            prefix: prefix_hash,
        };
        let found = self
            .entries
            .get(&key)
            .is_some_and(|entry| entry.token_count == token_count);
        if found {
            self.hits += 1;
            self.touch(&key);
            self.entries.get(&key).map(|entry| entry.bytes.as_slice())
        } else {
            self.misses += 1;
            None
        }
    }

    /// Store one snapshot, evicting least-recently-used entries until it
    /// fits the budget. A snapshot larger than the whole budget is dropped
    /// (never stored, never evicts everything).
    pub fn put(&mut self, identity: &str, prefix_hash: u64, token_count: u32, bytes: Vec<u8>) {
        if !self.active() {
            return;
        }
        let size = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if size > self.config.budget_bytes {
            return;
        }
        let key = Key {
            identity: hash_identity(identity),
            prefix: prefix_hash,
        };
        // Replace-in-place accounting.
        if let Some(old) = self.entries.remove(&key) {
            self.used = self.used.saturating_sub(old.size);
            self.order.retain(|k| *k != key);
        }
        while self.used + size > self.config.budget_bytes
            && let Some(evicted) = self.order.pop_front()
        {
            if let Some(old) = self.entries.remove(&evicted) {
                self.used = self.used.saturating_sub(old.size);
            }
        }
        self.used += size;
        self.entries.insert(
            key,
            Entry {
                bytes,
                token_count,
                size,
            },
        );
        self.order.push_back(key);
    }

    /// Drop every entry of one identity (no production caller yet: the
    /// store evicts by LRU; this is the explicit identity-reset hook).
    pub fn forget_identity(&mut self, identity: &str) {
        let id = hash_identity(identity);
        let mut removed = 0u64;
        self.entries.retain(|key, entry| {
            if key.identity == id {
                removed += entry.size;
                false
            } else {
                true
            }
        });
        self.used = self.used.saturating_sub(removed);
        self.order.retain(|key| key.identity != id);
    }

    /// Drop everything (used when the pipeline's weights are replaced).
    pub fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.used = 0;
    }

    fn touch(&mut self, key: &Key) {
        self.order.retain(|k| k != key);
        self.order.push_back(*key);
    }

    /// A matched entry failed to restore: retract the optimistic hit and
    /// count it as a miss so stats never report a hit for a failed restore.
    pub fn retract_hit_as_miss(&mut self) {
        self.hits = self.hits.saturating_sub(1);
        self.misses += 1;
    }

    /// Cumulative hits (diagnostics on the response path).
    #[must_use]
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Cumulative misses (diagnostics on the response path).
    #[must_use]
    pub fn misses(&self) -> u64 {
        self.misses
    }

    /// Entry count (diagnostics).
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when the store holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(budget: u64) -> PrefixKvStore {
        PrefixKvStore::new(PrefixKvConfig {
            enabled: true,
            budget_bytes: budget,
        })
    }

    #[test]
    fn disabled_store_is_inert() {
        let mut s = PrefixKvStore::default();
        assert!(!s.active());
        s.put("id", 1, 5, vec![1, 2, 3]);
        assert!(s.get("id", 1, 5).is_none(), "no lookups when off");
        assert_eq!(s.len(), 0);
    }

    #[test]
    fn zero_budget_is_inert_even_when_enabled() {
        let mut s = store(0);
        s.put("id", 1, 5, vec![1, 2, 3]);
        assert!(s.get("id", 1, 5).is_none());
    }

    #[test]
    fn hit_requires_identity_prefix_and_token_count() {
        let mut s = store(1024);
        s.put("id-a", 42, 7, vec![1, 2, 3]);
        assert!(s.get("id-a", 42, 7).is_some());
        assert!(s.get("id-b", 42, 7).is_none(), "cross-identity is a miss");
        assert!(s.get("id-a", 43, 7).is_none(), "cross-prefix is a miss");
        assert!(s.get("id-a", 42, 8).is_none(), "cross-count is a miss");
    }

    #[test]
    fn oversized_snapshot_is_never_stored() {
        let mut s = store(4);
        s.put("id", 1, 5, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(s.is_empty(), "over-budget entry dropped, not kept");
    }

    #[test]
    fn lru_eviction_stays_inside_the_budget() {
        let mut s = store(250);
        s.put("id", 1, 5, vec![0; 100]);
        s.put("id", 2, 5, vec![0; 100]);
        assert_eq!(s.len(), 2);
        s.put("id", 3, 5, vec![0; 100]);
        assert!(s.get("id", 1, 5).is_none(), "oldest entry evicted");
        assert!(s.get("id", 2, 5).is_some());
        assert!(s.get("id", 3, 5).is_some());
        assert!(s.used <= 250, "never above the budget");
    }

    #[test]
    fn get_refreshes_recency() {
        let mut s = store(250);
        s.put("id", 1, 5, vec![0; 100]);
        s.put("id", 2, 5, vec![0; 100]);
        let _ = s.get("id", 1, 5); // refresh the first entry
        s.put("id", 3, 5, vec![0; 100]);
        assert!(s.get("id", 1, 5).is_some(), "refreshed entry survives");
        assert!(s.get("id", 2, 5).is_none(), "true LRU victim evicted");
    }

    #[test]
    fn replace_in_place_never_double_counts() {
        let mut s = store(300);
        s.put("id", 1, 5, vec![0; 100]);
        s.put("id", 1, 5, vec![0; 200]);
        assert_eq!(s.len(), 1);
        assert!(s.used <= 300);
        s.put("id", 1, 5, vec![0; 100]);
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn forget_identity_drops_only_that_identity() {
        let mut s = store(4096);
        s.put("id-a", 1, 5, vec![0; 10]);
        s.put("id-b", 1, 5, vec![0; 10]);
        s.forget_identity("id-a");
        assert!(s.get("id-a", 1, 5).is_none());
        assert!(s.get("id-b", 1, 5).is_some(), "other identity kept");
        s.forget_identity("id-b");
        assert_eq!(s.len(), 0);
        assert_eq!(s.used, 0);
    }

    #[test]
    fn counters_track_hits_and_misses() {
        let mut s = store(1024);
        s.put("id", 1, 5, vec![0; 10]);
        let _ = s.get("id", 1, 5);
        let _ = s.get("id", 1, 5);
        let _ = s.get("id", 2, 5);
        assert_eq!(s.hits(), 2);
        assert_eq!(s.misses(), 1);
    }

    #[test]
    fn failed_restore_retracts_hit_into_miss() {
        let mut s = store(1024);
        s.put("id", 1, 5, vec![0; 10]);
        let _ = s.get("id", 1, 5); // optimistic hit
        assert_eq!(s.hits(), 1);
        assert_eq!(s.misses(), 0);
        s.retract_hit_as_miss();
        assert_eq!(s.hits(), 0);
        assert_eq!(s.misses(), 1);
    }
}
