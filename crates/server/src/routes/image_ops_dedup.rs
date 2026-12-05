//! Image-op idempotency ledger (`TASK-image-ops-idempotency-isolation`):
//! `(consumer, grant, attempt)` → settled outcome, bounded on entries AND
//! retained bytes AND idle age (least-recently-used + TTL), so retries
//! replay byte-identically while memory stays capped. The caller supplies
//! the consumer and the grant from the shared scope layer (a registry env
//! NAME, or a credential digest for legacy and anonymous callers); raw
//! credentials never enter the ledger.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Instant;

use honkbox_api_types::{ImageOpCommand, ImageOpResponse};
use salvo::http::StatusCode;
use sha2::{Digest as _, Sha256};
use tokio::sync::OnceCell;

use super::image_ops_limits::{
    IMAGE_OP_DEDUP_MAX_BYTES, IMAGE_OP_DEDUP_MAX_ENTRIES, IMAGE_OP_DEDUP_TTL,
};

/// One idempotency key: the registry-checked consumer, the grant that
/// authorized the call and the client attempt (`request_id`). Every
/// component is part of the key: another consumer, another grant or another
/// attempt is another key and can never replay or conflict with this one.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct ImageOpKey {
    pub(super) consumer: String,
    pub(super) grant: String,
    pub(super) attempt: String,
}

/// A settled image-op attempt, replayable byte-identical: the completed
/// response, or the exact error the first attempt answered (status +
/// message + named code). Errors carry the registry job id the execute
/// path registered, so the replay still stamps `X-Job-Id`.
#[derive(Debug, Clone)]
pub(super) struct ImageOpSettled {
    pub(super) response: Result<ImageOpResponse, (StatusCode, String, Option<String>)>,
    pub(super) job_id: Option<String>,
}

/// One remembered image-op submission: the canonical command hash it
/// answered and the replayable outcome. Same-hash losers of a same-key
/// race await the cell (single execution, identical replay); a different
/// command hash under the same key is a conflict, never silent execution.
pub(super) struct ImageOpDedupEntry {
    command_sha256: [u8; 32],
    /// Approximate retained size of the settled response (set only for
    /// successes; failures are forgotten and their size never counts).
    retained_bytes: std::sync::atomic::AtomicUsize,
    /// The single-flight cell: concurrent same-key retries all await the
    /// one execution (tokio `get_or_init` guarantees exactly one closure
    /// runs even under concurrency).
    pub(super) outcome: OnceCell<ImageOpSettled>,
}

/// The image-op idempotency ledger: key → entry, bounded on entries,
/// retained bytes and idle age.
#[derive(Default)]
pub(super) struct ImageOpDedup {
    map: HashMap<ImageOpKey, Arc<ImageOpDedupEntry>>,
    /// Use order, least recent first: every reserve, replay and settlement
    /// moves its key to the back.
    order: VecDeque<(ImageOpKey, Instant)>,
}

/// Outcome of [`ImageOpDedup::reserve`].
pub(super) enum ImageOpReservation {
    /// Fresh key: this caller participates in the single-flight cell.
    Execute(Arc<ImageOpDedupEntry>),
    /// Same key + same canonical command: replay the first outcome.
    Replay(Arc<ImageOpDedupEntry>),
    /// Same key with a DIFFERENT command: the named 409, never execution.
    Conflict {
        /// Digest of the canonical command the key already answered.
        expected: [u8; 32],
        /// Digest of the canonical command this request carried.
        got: [u8; 32],
    },
}

impl ImageOpDedup {
    /// Reserve `key` for `command_sha256`: a fresh key executes, the same
    /// key with the same command replays, the same key with a different
    /// command conflicts.
    pub(super) fn reserve(
        &mut self,
        key: ImageOpKey,
        command_sha256: [u8; 32],
    ) -> ImageOpReservation {
        self.reserve_at(key, command_sha256, Instant::now())
    }

    /// [`Self::reserve`] at an explicit clock position (the eviction tests
    /// drive the TTL through it).
    pub(super) fn reserve_at(
        &mut self,
        key: ImageOpKey,
        command_sha256: [u8; 32],
        now: Instant,
    ) -> ImageOpReservation {
        self.trim(now);
        if let Some(entry) = self.map.get(&key) {
            let remembered = Arc::clone(entry);
            let answered = entry.command_sha256;
            self.touch(&key, now);
            if answered == command_sha256 {
                return ImageOpReservation::Replay(remembered);
            }
            return ImageOpReservation::Conflict {
                expected: answered,
                got: command_sha256,
            };
        }
        let entry = Arc::new(ImageOpDedupEntry {
            command_sha256,
            retained_bytes: const { std::sync::atomic::AtomicUsize::new(0) },
            outcome: OnceCell::new(),
        });
        self.touch(&key, now);
        self.map.insert(key, Arc::clone(&entry));
        self.trim(now);
        ImageOpReservation::Execute(entry)
    }

    /// Record the retained size of a settled SUCCESS (bounded cache). The
    /// entry's idle age restarts at the settlement.
    pub(super) fn remember(&mut self, key: &ImageOpKey, retained_bytes: usize) {
        self.remember_at(key, retained_bytes, Instant::now());
    }

    /// [`Self::remember`] at an explicit clock position.
    pub(super) fn remember_at(&mut self, key: &ImageOpKey, retained_bytes: usize, now: Instant) {
        if let Some(entry) = self.map.get(key) {
            entry
                .retained_bytes
                .store(retained_bytes, Ordering::Relaxed);
            self.touch(key, now);
        }
        self.trim(now);
    }

    /// Forget an entry (a FAILED attempt): a genuine retry re-executes.
    pub(super) fn forget(&mut self, key: &ImageOpKey) {
        self.remove(key);
    }

    /// Move `key` to the most-recently-used end of the use order.
    fn touch(&mut self, key: &ImageOpKey, now: Instant) {
        self.order.retain(|(queued, _)| queued != key);
        self.order.push_back((key.clone(), now));
    }

    /// Drop `key` from the map and the use order (no stale slot survives).
    fn remove(&mut self, key: &ImageOpKey) {
        self.map.remove(key);
        self.order.retain(|(queued, _)| queued != key);
    }

    /// Evict what the TTL expired, then the least recently used entries
    /// while over either budget. An entry whose outcome is not settled yet
    /// is never expired by age: its executor still owns the single-flight
    /// cell. Evicted-key reuse re-executes honestly.
    fn trim(&mut self, now: Instant) {
        let expired: Vec<ImageOpKey> = self
            .order
            .iter()
            .filter(|(key, touched)| {
                now.duration_since(*touched) >= IMAGE_OP_DEDUP_TTL
                    && self
                        .map
                        .get(key)
                        .is_some_and(|entry| entry.outcome.initialized())
            })
            .map(|(key, _)| key.clone())
            .collect();
        for key in expired {
            self.remove(&key);
        }
        while self.map.len() > IMAGE_OP_DEDUP_MAX_ENTRIES
            || self.retained_bytes() > IMAGE_OP_DEDUP_MAX_BYTES
        {
            let Some((oldest, _)) = self.order.pop_front() else {
                break;
            };
            self.map.remove(&oldest);
        }
    }

    /// Sum of retained response bytes.
    fn retained_bytes(&self) -> usize {
        self.map
            .values()
            .map(|entry| entry.retained_bytes.load(Ordering::Relaxed))
            .sum()
    }
}

/// The image-op idempotency ledger (process-global, like the job registry).
pub(super) static IMAGE_OP_DEDUP: LazyLock<Mutex<ImageOpDedup>> =
    LazyLock::new(|| Mutex::new(ImageOpDedup::default()));

/// The op wire name for sidecars/labels (the tag of the command).
pub(super) fn op_label(command: &ImageOpCommand) -> &'static str {
    match command {
        ImageOpCommand::Resize(_) => "resize",
        ImageOpCommand::Crop(_) => "crop",
        ImageOpCommand::Rotate(_) => "rotate",
        ImageOpCommand::Grayscale => "grayscale",
        ImageOpCommand::Format => "format",
        ImageOpCommand::Matting => "matting",
    }
}

/// Lowercase-hex SHA-256 of `bytes` (sidecar + response digests).
pub(super) fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut out = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

#[cfg(test)]
#[path = "image_ops_dedup/tests.rs"]
mod tests;
