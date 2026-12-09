//! Opt-in rendered-prefix layout diagnostics
//! (TASK-llm-prefix-layout-diagnostics).
//!
//! Strictly observational: enabling diagnostics NEVER alters admission,
//! generation, response bytes, or cache keys. The capture hashes and
//! tokenizes the request's rendered blocks (via the pipeline's own
//! tokenizer seam, the same call the `n_ctx` guard uses — no inference, no
//! sampler, no KV state touched), compares the leading block hashes against
//! the last observation under the same verified identity, and records:
//!
//! - `rendered_tokens` / `rendered_hash`: the original rendered prompt's
//!   deterministic fingerprint.
//! - `stable_blocks` / `volatile_blocks`: leading system-role blocks vs the
//!   rest of the conversation.
//! - `lcp_tokens`: tokens of the longest cached prefix (the leading run of
//!   blocks whose canonical hashes match the previous observation); stops
//!   at the first differing block.
//! - `prefill_tokens`: `rendered_tokens - lcp_tokens`.
//! - `ttft_ms`: time-to-first-token, reported by the backend's reply.
//! - `outcome`: `hit` | `miss` | `identity_incomplete` | `excluded_attached`.
//!
//! Bounded by construction: the per-identity fingerprint store and the
//! recent-observation ring both cap at [`STORE_CAP`]/[`RING_CAP`] entries,
//! and NOTHING prompt-shaped is ever recorded — no message text, no raw
//! cache keys, no token ids. Only counts, a 64-hex content hash, block
//! counts, and millisecond durations leave the capture. Missing identity is
//! a diagnostic miss (`identity_incomplete`), never a stable sentinel;
//! backends without local token/prefix instrumentation report
//! `excluded_attached` and never enter the fingerprint store.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use honkbox_api_types::{ChatMessage, ChatRole};
use honkbox_llm_worker::{LlmPipeline, TokenizeRequest};
use sha2::{Digest, Sha256};

use crate::metrics::{PrefixOutcome, note_prefix_layout};

/// Per-identity fingerprint store capacity (LRU-ish: oldest insert evicted).
const STORE_CAP: usize = 64;
/// Recent-observation ring capacity.
const RING_CAP: usize = 64;

/// One block's fingerprint: canonical hash + the block's own token count.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BlockFingerprint {
    hash: String,
    tokens: u32,
}

/// The stored fingerprint of one prior request under one verified identity.
#[derive(Debug, Clone)]
struct StoredRequest {
    blocks: Vec<BlockFingerprint>,
}

/// Why/how one observation was classified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagOutcome {
    /// A cached prefix matched the leading blocks.
    Hit,
    /// No cached prefix matched.
    Miss,
    /// The verified identity was missing: a diagnostic miss, never a
    /// stable sentinel.
    IdentityIncomplete,
    /// The backend has no local token/prefix instrumentation (or no
    /// tokenizer seam answered): excluded from the diagnostic population.
    ExcludedAttached,
}

impl DiagOutcome {
    /// The bounded metric label (`honkbox_prefix_layout_total{outcome}`).
    /// Read by the readout/tests; the metric uses the slot mapping.
    #[allow(dead_code)] // integration-test readout helper
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Miss => "miss",
            Self::IdentityIncomplete => "identity_incomplete",
            Self::ExcludedAttached => "excluded_attached",
        }
    }

    fn metric(self) -> PrefixOutcome {
        match self {
            Self::Hit => PrefixOutcome::Hit,
            Self::Miss => PrefixOutcome::Miss,
            Self::IdentityIncomplete => PrefixOutcome::IdentityIncomplete,
            Self::ExcludedAttached => PrefixOutcome::ExcludedAttached,
        }
    }
}

/// One rendered-layout observation. No prompt text, no cache key, no token
/// id — only counts, the content hash, and durations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixLayoutObservation {
    /// Token count of the original rendered prompt (per-block tokenizer
    /// seam counts, summed).
    pub rendered_tokens: u32,
    /// SHA-256 of the canonical rendered block sequence (stable across
    /// identical prompts).
    pub rendered_hash: String,
    /// Leading stable (system-role) block count.
    pub stable_blocks: u32,
    /// Volatile (non-system) block count.
    pub volatile_blocks: u32,
    /// Tokens of the longest cached prefix (leading blocks matching the
    /// previous observation under the same identity).
    pub lcp_tokens: u32,
    /// `rendered_tokens - lcp_tokens`: what a replay must prefill.
    pub prefill_tokens: u32,
    /// Time to first token as reported by the backend reply.
    pub ttft_ms: u64,
    /// Classification (see [`DiagOutcome`]).
    pub outcome: DiagOutcome,
}

/// Bounded diagnostic store: per-identity last-request fingerprints plus
/// the recent-observation ring. One short `Mutex` per field; neither is
/// ever held across inference.
pub struct Diagnostics {
    store: Mutex<HashMap<String, StoredRequest>>,
    ring: Mutex<VecDeque<PrefixLayoutObservation>>,
}

impl Default for Diagnostics {
    fn default() -> Self {
        Self {
            store: Mutex::new(HashMap::new()),
            ring: Mutex::new(VecDeque::new()),
        }
    }
}

impl Diagnostics {
    /// Record a finished observation (bounded ring + bounded metric).
    fn push(&self, observation: PrefixLayoutObservation) {
        let mut ring = self
            .ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if ring.len() >= RING_CAP {
            ring.pop_front();
        }
        ring.push_back(observation);
    }

    /// Recent observations, oldest first (readout/tests).
    #[must_use]
    #[allow(dead_code)] // readout/test seam; the plain bin never reads it
    pub fn recent(&self) -> Vec<PrefixLayoutObservation> {
        self.ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .cloned()
            .collect()
    }

    /// Clear every stored fingerprint and observation (test isolation).
    #[allow(dead_code)] // test-isolation seam; the plain bin never calls it
    pub fn reset(&self) {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        self.ring
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }

    fn store_fingerprint(&self, key: &str, blocks: Vec<BlockFingerprint>) {
        let mut store = self
            .store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if store.len() >= STORE_CAP && !store.contains_key(key) {
            // Bound the store: drop an arbitrary entry (HashMap order) —
            // the store is a best-effort reuse hint, never authoritative.
            if let Some(victim) = store.keys().next().cloned() {
                store.remove(&victim);
            }
        }
        store.insert(key.to_owned(), StoredRequest { blocks });
    }

    fn stored(&self, key: &str) -> Option<Vec<BlockFingerprint>> {
        self.store
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(key)
            .map(|stored| stored.blocks.clone())
    }
}

/// The global diagnostics store (`GET`-side capture writes, tests read).
#[must_use]
pub fn global() -> &'static Diagnostics {
    static DIAG: std::sync::LazyLock<Diagnostics> = std::sync::LazyLock::new(Diagnostics::default);
    &DIAG
}

/// Canonical hash of one rendered block (the prompt-layout shadow's
/// canonical serialization — role, parts, tool calls; no raw text stored).
fn block_hash(message: &ChatMessage) -> Option<String> {
    crate::routes::prompt_layout::canonical_block(message)
        .ok()
        .map(|bytes| crate::routes::prompt_layout::sha256_hex(&bytes))
}

/// Hash of the whole canonical block sequence (the `rendered_hash`).
fn sequence_hash(hashes: &[String]) -> String {
    let mut seq = Sha256::new();
    seq.update(b"honkbox-prefix-layout-diag-v1\0");
    for hash in hashes {
        seq.update((hash.len() as u64).to_be_bytes());
        seq.update(hash.as_bytes());
    }
    let digest = seq.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Per-block token counts via the pipeline's own tokenizer seam (`None`
/// when the backend has no local instrumentation — the excluded case).
fn block_tokens(pipe: &dyn LlmPipeline, message: &ChatMessage) -> Option<u32> {
    let text = message.content.text.as_deref().unwrap_or("");
    if text.is_empty() {
        return Some(0);
    }
    let request = TokenizeRequest {
        prompt: Some(text.to_owned()),
        ..TokenizeRequest::default()
    };
    pipe.tokenize(&request).ok().map(|result| result.count)
}

/// Capture one observation (called AFTER the pipeline is resolved, BEFORE
/// admission/generation — nothing here mutates the request). Excluded and
/// identity-incomplete observations are recorded immediately; hit/miss
/// observations are returned unfinished for [`DiagCapture::finish`] once
/// the backend reports its TTFT.
pub fn capture(
    messages: &[ChatMessage],
    identity: Option<&str>,
    pipe: &dyn LlmPipeline,
) -> Option<DiagCapture> {
    // Block fingerprints: hashes always; token counts only when the
    // backend exposes its tokenizer seam.
    let excluded = |tokens: u32, hash: String| {
        global().push(PrefixLayoutObservation {
            rendered_tokens: tokens,
            rendered_hash: hash,
            stable_blocks: 0,
            volatile_blocks: 0,
            lcp_tokens: 0,
            prefill_tokens: tokens,
            ttft_ms: 0,
            outcome: DiagOutcome::ExcludedAttached,
        });
        note_prefix_layout(PrefixOutcome::ExcludedAttached);
    };
    let mut hashes: Vec<String> = Vec::with_capacity(messages.len());
    let mut blocks: Vec<BlockFingerprint> = Vec::with_capacity(messages.len());
    for message in messages {
        let Some(hash) = block_hash(message) else {
            // Canonical serialization failure: excluded, no store write.
            excluded(0, String::new());
            return None;
        };
        // A backend whose tokenizer seam does not answer has no local
        // instrumentation: excluded, no store write, tokens never guessed.
        let Some(tokens) = block_tokens(pipe, message) else {
            excluded(0, String::new());
            return None;
        };
        hashes.push(hash.clone());
        blocks.push(BlockFingerprint { hash, tokens });
    }
    let stable_blocks = u32::try_from(
        messages
            .iter()
            .take_while(|message| message.role == ChatRole::System)
            .count(),
    )
    .unwrap_or(u32::MAX);
    let volatile_blocks = u32::try_from(
        messages
            .len()
            .saturating_sub(usize::try_from(stable_blocks).unwrap_or(usize::MAX)),
    )
    .unwrap_or(u32::MAX);
    let rendered_tokens = blocks.iter().map(|block| block.tokens).sum();
    let rendered_hash = sequence_hash(&hashes);

    let Some(key) = identity else {
        // Missing identity: a diagnostic miss, never a stable sentinel;
        // nothing enters the fingerprint store.
        global().push(PrefixLayoutObservation {
            rendered_tokens,
            rendered_hash,
            stable_blocks,
            volatile_blocks,
            lcp_tokens: 0,
            prefill_tokens: rendered_tokens,
            ttft_ms: 0,
            outcome: DiagOutcome::IdentityIncomplete,
        });
        note_prefix_layout(PrefixOutcome::IdentityIncomplete);
        return None;
    };

    let lcp_tokens = global().stored(key).map_or(0, |stored| {
        stored
            .iter()
            .zip(blocks.iter())
            .take_while(|(stored, block)| stored.hash == block.hash)
            .map(|(stored, _)| stored.tokens)
            .sum::<u32>()
    });
    let outcome = if lcp_tokens > 0 {
        DiagOutcome::Hit
    } else {
        DiagOutcome::Miss
    };
    global().store_fingerprint(key, blocks);
    Some(DiagCapture {
        observation: PrefixLayoutObservation {
            rendered_tokens,
            rendered_hash,
            stable_blocks,
            volatile_blocks,
            lcp_tokens,
            prefill_tokens: rendered_tokens.saturating_sub(lcp_tokens),
            ttft_ms: 0,
            outcome,
        },
    })
}

/// A hit/miss observation awaiting its TTFT. `finish` records it; dropping
/// a capture without finishing simply records nothing for that request.
pub struct DiagCapture {
    observation: PrefixLayoutObservation,
}

impl DiagCapture {
    /// Seal the observation with the backend-reported time-to-first-token
    /// and record it (bounded ring + bounded metric). Read-only otherwise.
    pub fn finish(self, ttft_ms: u64) {
        let mut observation = self.observation;
        observation.ttft_ms = ttft_ms;
        note_prefix_layout(observation.outcome.metric());
        global().push(observation);
    }
}
