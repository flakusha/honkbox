//! Per-entry byte awareness (TASK-swap-byte-awareness): the
//! [`ResidentBytes`] estimate recorded at load, the recent-eviction ring,
//! and the opt-in `[swap] max_resident_bytes` trim
//! (expired -> LRU -> KV-before-weights).
//!
//! Estimates only: the estimator reads the registry scan's on-disk sizes
//! (and a sibling mmproj where one sits next to the weights). Nothing here
//! measures a live process; `measured` stays `false` until a real harness
//! lands. Scratch/headroom NEVER becomes a per-entry field - it gates
//! admission in the load plan, it is not a resident property.
//!
//! Eviction reasons ([`honkbox_api_types::EvictionReason`]) are threaded
//! through every removal path in `super` and recorded twice: as a bounded
//! `honkbox_swap_evictions_total{kind,reason}` metric observation and in a
//! bounded recent-eviction ring ([`SwapManager::recent_evictions`], cap
//! [`RECENT_EVICTIONS_CAP`]). In-flight `Arc` drain semantics are
//! untouched: eviction still only drops the cache's own handle.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, RwLock};

use honkbox_api_types::{EvictionReason, ModelCatalog};

use super::{Entry, PrefixLayout, SWAP_KIND, SwapManager, epoch_secs};
use crate::metrics::note_swap_eviction;
use crate::swap::ResidentBytes;

/// Recent-eviction ring capacity: bounded readout, whatever the churn.
pub const RECENT_EVICTIONS_CAP: usize = 16;

/// One recorded eviction transition (bounded ring entry). The slug is the
/// canonical registry slug; no prompt text or cache key ever lands here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvictionEvent {
    /// Canonical registry slug the evicted entry was booked under.
    pub slug: String,
    /// Why the entry transitioned.
    pub reason: EvictionReason,
    /// Transition time in Unix seconds.
    pub at_epoch: u64,
}

/// Per-slug byte estimator seam: called at load/seed to record the entry's
/// [`ResidentBytes`]. Production: [`catalog_byte_estimator`]; `None`
/// settings record [`ResidentBytes::unknown`].
pub type ByteEstimator = Arc<dyn Fn(&str) -> ResidentBytes + Send + Sync>;

/// Production estimator: the registry snapshot's on-disk weight size for
/// the slug (weights), plus a sibling mmproj's file size where one sits
/// next to the weights (projector). Estimates only; never measured.
#[allow(dead_code)] // production estimator wired by the server bin
#[must_use]
pub fn catalog_byte_estimator(catalog: &Arc<RwLock<Arc<ModelCatalog>>>) -> ByteEstimator {
    let catalog = Arc::clone(catalog);
    Arc::new(move |slug: &str| {
        let snapshot = catalog
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let Some(entry) = snapshot.data.iter().find(|entry| entry.matches_name(slug)) else {
            return ResidentBytes::unknown();
        };
        let projector_bytes = std::path::Path::new(&entry.path)
            .parent()
            .and_then(honkbox_registry::sibling_mmproj)
            .and_then(|mmproj| std::fs::metadata(&mmproj).ok())
            .map(|meta| meta.len());
        ResidentBytes {
            weights_bytes: entry.bytes,
            projector_bytes,
            kv_bytes: None,
            measured: false,
        }
    })
}

/// Resident total of one entry (weights + projector + recorded K/V).
fn resident_total(entry: &Entry) -> u64 {
    entry.bytes.total_bytes()
}

/// Enforce the opt-in byte cap against the entry map (TASK-swap-byte-awareness):
/// evict in the fixed order (1) idle-expired unpinned entries
/// (`Expired`), (2) LRU unpinned entries (`BytesPressure`), (3) drop the
/// recorded K/V of the LRU entry holding one (`KvOnly`) before evicting
/// further weights. Pinned entries are never auto-evicted (pin outranks
/// the cap: pinning past the cap accepts the co-residency, exactly like
/// `llm_max_loaded`). Stops when the cap is met, only pinned entries
/// remain, or nothing more can be freed. Every eviction/drop is reported
/// through `on_evict` (slug, reason).
pub(super) fn enforce_cap(
    entries: &mut HashMap<String, Entry>,
    cap: u64,
    pinned: &HashSet<String>,
    mut on_evict: impl FnMut(&str, EvictionReason),
) {
    let total = |entries: &HashMap<String, Entry>| {
        entries
            .values()
            .map(resident_total)
            .fold(0u64, u64::saturating_add)
    };
    while total(entries) > cap {
        let now = std::time::Instant::now();
        // (1) Idle-expired entries go first: they are already scheduled to
        // free at the next sweep, the cap only moves them up.
        let expired = entries
            .iter()
            .filter(|(_, entry)| {
                !pinned.contains(&entry.slug)
                    && !entry.request_pin
                    && now.duration_since(entry.last_use) > entry.ttl
            })
            .map(|(key, entry)| (key.clone(), entry.last_use))
            .min_by_key(|(_, last_use)| *last_use);
        if let Some((key, _)) = expired {
            let slug = entries
                .get(&key)
                .map_or(String::new(), |entry| entry.slug.clone());
            entries.remove(&key);
            on_evict(&slug, EvictionReason::Expired);
            continue;
        }
        // (2) LRU unpinned weights next.
        let lru = entries
            .iter()
            .filter(|(_, entry)| !pinned.contains(&entry.slug) && !entry.request_pin)
            .map(|(key, entry)| (key.clone(), entry.last_use))
            .min_by_key(|(_, last_use)| *last_use);
        if let Some((key, _)) = lru {
            let slug = entries
                .get(&key)
                .map_or(String::new(), |entry| entry.slug.clone());
            entries.remove(&key);
            on_evict(&slug, EvictionReason::BytesPressure);
            continue;
        }
        // (3) KV-before-weights: drop the largest recorded K/V reservation
        // (LRU first on ties) while keeping the weights hot.
        let kv = entries
            .iter()
            .filter(|(_, entry)| entry.bytes.kv_bytes.is_some())
            .map(|(key, entry)| {
                (
                    key.clone(),
                    entry.bytes.kv_bytes.unwrap_or(0),
                    entry.last_use,
                )
            })
            .min_by_key(|(_, bytes, last_use)| (std::cmp::Reverse(*bytes), *last_use));
        if let Some((key, _, _)) = kv {
            if let Some(entry) = entries.get_mut(&key) {
                let slug = entry.slug.clone();
                entry.bytes.drop_kv();
                entry.prefix = None;
                entry.last_eviction = Some(EvictionReason::KvOnly);
                on_evict(&slug, EvictionReason::KvOnly);
            }
            continue;
        }
        // Only pinned entries remain: the cap yields, exactly like the
        // count cap does.
        break;
    }
}

impl SwapManager {
    /// Record the per-entry byte estimate at load/seed: the estimator's
    /// weights/projector read plus the seeded prefix layout's implied K/V
    /// footprint. A `None` estimator records [`ResidentBytes::unknown`].
    pub(crate) fn bytes_for(&self, slug: &str, prefix: Option<PrefixLayout>) -> ResidentBytes {
        let mut bytes = self
            .settings
            .estimator
            .as_ref()
            .map_or_else(ResidentBytes::unknown, |estimate| estimate(slug));
        if let Some(layout) = prefix {
            bytes.kv_bytes = Some(
                layout
                    .bytes_per_token()
                    .saturating_mul(u64::from(layout.prefix_tokens)),
            );
        }
        bytes
    }

    /// Record one eviction transition: the bounded metric observation plus
    /// the bounded recent-eviction ring. Callers already removed/adjusted
    /// the entry under the entries lock; this only takes the short ring
    /// lock (never both in the other order).
    pub(crate) fn note_eviction(&self, slug: &str, reason: EvictionReason) {
        note_swap_eviction(SWAP_KIND, reason);
        let mut recent = self
            .recent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if recent.len() >= RECENT_EVICTIONS_CAP {
            recent.pop_front();
        }
        recent.push_back(EvictionEvent {
            slug: slug.to_owned(),
            reason,
            at_epoch: epoch_secs(),
        });
    }

    /// Enforce the configured byte cap against the current residents.
    /// Called on the same paths as the count trim (before loads, idle
    /// sweeps, after insertions). No-op without a configured cap.
    pub(super) fn enforce_byte_cap(&self, entries: &mut HashMap<String, Entry>) {
        let Some(cap) = self.settings.max_resident_bytes else {
            return;
        };
        let mut reports: Vec<(String, EvictionReason)> = Vec::new();
        enforce_cap(entries, cap, &self.settings.pinned, |slug, reason| {
            reports.push((slug.to_owned(), reason));
        });
        for (slug, reason) in reports {
            self.note_eviction(&slug, reason);
        }
    }

    /// Bounded recent-eviction ring (`GET /v1/memory` diagnostics and
    /// tests): the last [`RECENT_EVICTIONS_CAP`] transitions, oldest first.
    #[must_use]
    #[allow(dead_code)] // readout/test seam; the plain bin never reads it
    pub fn recent_evictions(&self) -> Vec<EvictionEvent> {
        self.recent
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .cloned()
            .collect()
    }

    /// Whether the opt-in rendered-prefix diagnostics are enabled
    /// (`[swap] prefix_layout_diagnostics`).
    #[must_use]
    #[allow(dead_code)] // route/test seam; the plain bin never calls it
    pub fn prefix_layout_diagnostics_enabled(&self) -> bool {
        self.settings.prefix_layout_diagnostics
    }
}
