//! Operator-triggered remote metadata refresh (`TASK-remote-model-hash-lookup-refresh`).
//!
//! Pure planner over persisted [`ProvenanceRecord`]s: a provider adapter
//! answers a verified local digest with a normalized [`LookupOutcome`]
//! taxonomy (`found` / `not_found` / `rate_limited` / `unavailable` /
//! `ambiguous`), and this module decides what may be written back. Every
//! write is a conservative fill: fields the local evidence already
//! establishes are never overwritten, missing license/revision data is never
//! guessed, and a record without a verified digest is never looked up at all.
//! No IO, no clock, no network lives here — the adapter supplies both.

use std::collections::BTreeMap;
use std::fmt;

use crate::provenance::{IdentityStatus, ProvenanceRecord};

/// Evidence token recorded on every record a hash lookup enriched.
pub const REMOTE_HASH_LOOKUP: &str = "remote_hash_lookup";

/// Default abort threshold for consecutive `rate_limited` / `unavailable`
/// lookups inside one bounded batch.
pub const DEFAULT_MAX_CONSECUTIVE_FAILURES: usize = 3;

/// One provider-answered remote identity candidate. `license` is carried
/// only when the provider's own lookup response supplied it; an adapter that
/// guesses license or revision data breaks the refresh contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdentifiedSource {
    /// Provider identifier, such as `hf` (must match provenance vocabulary).
    pub provider: String,
    /// Upstream repository identifier, in `owner/name` form.
    pub repo_id: String,
    /// Upstream revision, only when the provider documented it for this
    /// artifact; a mutable default branch is omitted, never recorded as fact.
    pub revision: Option<String>,
    /// Path of the file within the upstream repository.
    pub source_path: Option<String>,
    /// Provider-declared license tag, when the lookup response supplied one.
    pub license: Option<String>,
}

/// Normalized result taxonomy every provider adapter must answer with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LookupOutcome {
    /// Exactly one remote artifact matches the verified digest.
    Found(IdentifiedSource),
    /// The provider knows the digest namespace but has no such artifact.
    NotFound,
    /// The provider refused the request for rate reasons; retry later.
    RateLimited,
    /// The provider (or transport) is unavailable; the reason is provider
    /// text and must never be parsed for identity data.
    Unavailable(String),
    /// More than one remote artifact matches the digest; nothing is written.
    Ambiguous(Vec<IdentifiedSource>),
}

/// Provider adapter seam: resolves one verified local digest against a
/// remote, provider-documented lookup API. Sync and blocking; the caller
/// decides where that blocking is acceptable (server: `spawn_blocking`).
pub trait HashLookup: fmt::Debug {
    /// Look up one verified SHA-256 digest. `repo_hint` carries the local
    /// evidence's repository candidate, when one exists; adapters may need it
    /// because some documented APIs only enumerate within a known repository.
    fn lookup(&self, sha256: &str, repo_hint: Option<&str>) -> LookupOutcome;
}

/// Bounded-batch knobs for [`refresh_provenance`].
#[derive(Debug, Clone)]
pub struct RefreshOptions {
    /// Only look up records whose identity is not yet established
    /// (`IdentityStatus::Identified` records are skipped untouched).
    pub missing_only: bool,
    /// Abort the batch after this many consecutive `RateLimited` /
    /// `Unavailable` lookups (transport trouble, not definitive answers).
    pub max_consecutive_failures: usize,
}

impl Default for RefreshOptions {
    fn default() -> Self {
        Self {
            missing_only: true,
            max_consecutive_failures: DEFAULT_MAX_CONSECUTIVE_FAILURES,
        }
    }
}

/// Per-slug refresh verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshOutcome {
    /// A `found` lookup filled previously-unknown identity fields.
    Updated,
    /// The lookup resolved to the identity the local evidence already
    /// established (same repository); nothing was written.
    SameKnownArtifact,
    /// The lookup contradicted established local evidence; the local verdict
    /// is kept and nothing was written.
    LocalConflictKept,
    /// Definitive `not_found`; the prior verdict is kept.
    NoMatch,
    /// The provider rate-limited the lookup; the prior verdict is kept.
    RateLimited,
    /// The provider or transport was unavailable; the prior verdict is kept.
    Unavailable,
    /// Multiple remote candidates matched; nothing was written.
    Ambiguous,
    /// No verified SHA-256 digest on the record; no lookup was performed.
    SkippedNoDigest,
    /// The record's digest is not a valid SHA-256 hex string.
    SkippedInvalidDigest,
    /// `missing_only` scope: identity already established; untouched.
    SkippedIdentified,
    /// The digest was already resolved for another slug in this batch
    /// (identity-reconciliation dedupe); no repeated lookup.
    SkippedKnown,
    /// The slug was not part of the batch (unknown to the caller's filter).
    UnknownSlug,
}

impl RefreshOutcome {
    /// True for the two transport-shaped outcomes the failure threshold
    /// counts (a rate limit or an outage says nothing about the artifact).
    #[must_use]
    pub fn is_transport_failure(self) -> bool {
        matches!(self, Self::RateLimited | Self::Unavailable)
    }
}

/// One slug's result row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlugRefresh {
    /// Registry slug the row describes.
    pub slug: String,
    /// What happened to this slug in the batch.
    pub outcome: RefreshOutcome,
}

/// Structured batch report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefreshReport {
    /// One row per input record, in input order.
    pub slugs: Vec<SlugRefresh>,
    /// Number of provider lookups actually performed.
    pub looked_up: usize,
    /// True when the consecutive-failure threshold aborted the batch early;
    /// rows after the abort point are absent.
    pub aborted_after_consecutive_failures: bool,
}

/// A SHA-256 digest is 64 lowercase hex characters; anything else is invalid
/// evidence and must never reach a provider.
#[must_use]
pub fn is_sha256_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Conservative merge of one `found` lookup into a record's identity fields.
/// Header/curated/user-authored facts (`declared_name`, `architecture`,
/// `base_model`, the verdict tuple) are never touched; identity fields the
/// local evidence already established are never overwritten.
fn merge_found(record: &mut ProvenanceRecord, source: &IdentifiedSource) -> RefreshOutcome {
    if record.repo_id.as_deref() == Some(source.repo_id.as_str()) {
        return RefreshOutcome::SameKnownArtifact;
    }
    if record.repo_id.is_some() {
        return RefreshOutcome::LocalConflictKept;
    }
    if record.provider == "user_supplied" {
        record.provider.clone_from(&source.provider);
    }
    record.repo_id = Some(source.repo_id.clone());
    record.revision.clone_from(&source.revision);
    record.source_path.clone_from(&source.source_path);
    if !record.evidence.iter().any(|e| e == REMOTE_HASH_LOOKUP) {
        record.evidence.push(REMOTE_HASH_LOOKUP.to_owned());
        record.evidence.sort();
    }
    RefreshOutcome::Updated
}

/// Fill a fresh offline verdict with remote-lookup identity fields a prior
/// persisted record established, so a registry rescan (which recomputes
/// verdicts from local evidence alone) does not silently erase enrichment.
/// Only fills `None` slots, and only when the verified digest agrees.
pub fn merge_remote_fields(records: &mut [ProvenanceRecord], prior: &[ProvenanceRecord]) {
    let prior_by_slug: BTreeMap<&str, &ProvenanceRecord> =
        prior.iter().map(|r| (r.slug.as_str(), r)).collect();
    for record in records {
        let Some(old) = prior_by_slug.get(record.slug.as_str()) else {
            continue;
        };
        if !old.evidence.iter().any(|e| e == REMOTE_HASH_LOOKUP) {
            continue;
        }
        if old.file_sha256.is_some() && old.file_sha256 != record.file_sha256 {
            continue;
        }
        if record.provider == "user_supplied" && old.provider != "user_supplied" {
            record.provider = old.provider.clone();
        }
        if record.repo_id.is_none() {
            record.repo_id = old.repo_id.clone();
        }
        if record.revision.is_none() {
            record.revision = old.revision.clone();
        }
        if record.source_path.is_none() {
            record.source_path = old.source_path.clone();
        }
        if !record.evidence.iter().any(|e| e == REMOTE_HASH_LOOKUP) {
            record.evidence.push(REMOTE_HASH_LOOKUP.to_owned());
            record.evidence.sort();
        }
    }
}

/// Run one bounded refresh batch over `records` (already scoped by the
/// caller's slug filter, if any). Returns the full updated record list and
/// the structured report. Records without a verified digest are never looked
/// up; a batch aborts after `max_consecutive_failures` consecutive
/// rate-limit/unavailable answers, leaving later rows unreported.
#[must_use]
pub fn refresh_provenance(
    records: &[ProvenanceRecord],
    lookup: &dyn HashLookup,
    opts: &RefreshOptions,
) -> (Vec<ProvenanceRecord>, RefreshReport) {
    let mut updated = records.to_vec();
    let mut slugs = Vec::with_capacity(records.len());
    let mut looked_up = 0usize;
    let mut consecutive_failures = 0usize;
    let mut aborted = false;
    // Digest -> provider source already resolved in this batch: identity
    // reconciliation dedupes repeats without a second provider call, and
    // repeats without local identity are filled from the stored answer.
    let mut known: BTreeMap<String, IdentifiedSource> = BTreeMap::new();
    for (index, record) in updated.iter_mut().enumerate() {
        let outcome = if let Some(source) = record
            .file_sha256
            .as_deref()
            .and_then(|d| known.get(d).cloned())
        {
            if record.repo_id.as_deref() == Some(source.repo_id.as_str()) {
                RefreshOutcome::SameKnownArtifact
            } else if record.repo_id.is_some() {
                RefreshOutcome::LocalConflictKept
            } else {
                // No repeated lookup happened, but the batch already holds
                // the provider answer for this exact digest: fill the
                // record's remote fields exactly as a direct `Found` would
                // have. `SkippedKnown` means "no repeated lookup, identity
                // filled from the batch-known answer".
                merge_found(record, &source);
                RefreshOutcome::SkippedKnown
            }
        } else if record.file_sha256.is_none() {
            RefreshOutcome::SkippedNoDigest
        } else if !is_sha256_digest(record.file_sha256.as_deref().unwrap_or_default()) {
            RefreshOutcome::SkippedInvalidDigest
        } else if opts.missing_only && record.identity_status == IdentityStatus::Identified {
            RefreshOutcome::SkippedIdentified
        } else {
            looked_up += 1;
            let hint = record.repo_id.clone();
            let digest = record.file_sha256.clone().unwrap_or_default();
            let answer = lookup.lookup(&digest, hint.as_deref());
            match answer {
                LookupOutcome::Found(source) => {
                    let outcome = merge_found(record, &source);
                    if outcome == RefreshOutcome::Updated
                        && !source.repo_id.is_empty()
                        && let Some(digest) = record.file_sha256.clone()
                    {
                        known.insert(digest, source);
                    }
                    outcome
                }
                LookupOutcome::NotFound => RefreshOutcome::NoMatch,
                LookupOutcome::RateLimited => RefreshOutcome::RateLimited,
                LookupOutcome::Unavailable(_) => RefreshOutcome::Unavailable,
                LookupOutcome::Ambiguous(_) => RefreshOutcome::Ambiguous,
            }
        };
        if outcome.is_transport_failure() {
            consecutive_failures += 1;
        } else {
            consecutive_failures = 0;
        }
        slugs.push(SlugRefresh {
            slug: records[index].slug.clone(),
            outcome,
        });
        if consecutive_failures >= opts.max_consecutive_failures {
            aborted = true;
            break;
        }
    }
    (
        updated,
        RefreshReport {
            slugs,
            looked_up,
            aborted_after_consecutive_failures: aborted,
        },
    )
}

#[cfg(test)]
#[path = "refresh/tests.rs"]
mod tests;
