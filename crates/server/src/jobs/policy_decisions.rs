//! Safety policy decision audit trail (TASK-safety-audit-trail).
//!
//! Every safety-relevant decision a job makes is one fixed-schema
//! [`PolicyDecision`] in an append-only, hash-chained
//! `policy-decisions.jsonl` inside the job bundle: job id, decision point,
//! named action + reason, the matched rule or classifier, version pins
//! (list / classifier / threshold / policy / consent record), wall time,
//! `prev_hash`, and `hash` over the canonical record. The bundle manifest
//! and sidecar point at the file with its digest
//! ([`write_bundle_with_policy`]). A silent allow is a failure: allows are
//! recorded with the same schema as denials. Prompts never land in
//! cleartext — only their sha256 and the matched rule.

use std::fs::OpenOptions;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::BundleInputs;

/// File name of the audit trail inside a job bundle.
pub const POLICY_FILE: &str = "policy-decisions.jsonl";

/// One safety decision. Field order is the canonical serialization order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyDecision {
    /// 1-based position in the bundle's trail.
    pub seq: u32,
    /// Registry job id, or `"unadmitted"` for a request refused before
    /// admission.
    pub job_id: String,
    /// `minors_prompt_gate` | `nsfw_score_gate` | `face_path` |
    /// `voice_consent` | `capability_row`.
    pub decision_point: String,
    /// `allow` | `deny` | `flag`.
    pub action: String,
    /// Named reason (the wire error code for a deny, e.g.
    /// `minors_facing_prompt_refused`; `prompt_clear` for an allow).
    pub reason: String,
    /// The blocklist phrase or rule that matched (denies only).
    pub matched_rule: Option<String>,
    /// Classifier id + version (`"nsfw/<model_version>"`).
    pub classifier: Option<String>,
    /// Version of the list the gate matched against.
    pub list_version: Option<String>,
    /// Threshold the score was judged against.
    pub threshold: Option<f64>,
    /// Policy knob in force (`block` | `flag` | `off`).
    pub policy: Option<String>,
    /// Consent record the decision relied on.
    pub consent_record: Option<String>,
    /// Classifier score, when one was produced.
    pub score: Option<f64>,
    /// The capability row at decision time (policy drift stays visible).
    pub capability_row: Option<serde_json::Value>,
    /// sha256 of the prompt (never the prompt text).
    pub prompt_sha256: Option<String>,
    /// Unix milliseconds.
    pub wall_time_ms: u64,
    /// `hash` of the previous record, or 64 zeros for the first.
    pub prev_hash: String,
    /// sha256 over the canonical record with `hash` set to `""`.
    pub hash: String,
}

/// A decision before the log stamps sequence, chain and time.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PolicyDecisionDraft {
    /// See [`PolicyDecision::decision_point`].
    pub decision_point: String,
    /// See [`PolicyDecision::action`].
    pub action: String,
    /// See [`PolicyDecision::reason`].
    pub reason: String,
    /// See [`PolicyDecision::matched_rule`].
    pub matched_rule: Option<String>,
    /// See [`PolicyDecision::classifier`].
    pub classifier: Option<String>,
    /// See [`PolicyDecision::list_version`].
    pub list_version: Option<String>,
    /// See [`PolicyDecision::threshold`].
    pub threshold: Option<f64>,
    /// See [`PolicyDecision::policy`].
    pub policy: Option<String>,
    /// See [`PolicyDecision::consent_record`].
    pub consent_record: Option<String>,
    /// See [`PolicyDecision::score`].
    pub score: Option<f64>,
    /// See [`PolicyDecision::capability_row`].
    pub capability_row: Option<serde_json::Value>,
    /// See [`PolicyDecision::prompt_sha256`].
    pub prompt_sha256: Option<String>,
}

impl PolicyDecisionDraft {
    /// A draft with the three mandatory facts.
    pub fn new(decision_point: &str, action: &str, reason: &str) -> Self {
        Self {
            decision_point: decision_point.to_owned(),
            action: action.to_owned(),
            reason: reason.to_owned(),
            ..Self::default()
        }
    }
}

/// Where a bundle's manifest and sidecar point at the trail.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicyPointer {
    /// File name inside the bundle.
    pub file: String,
    /// sha256 of the whole `policy-decisions.jsonl` at commit.
    pub sha256: String,
    /// Records in the file at commit.
    pub records: u32,
}

/// Job id used for a request refused before admission.
pub const UNADMITTED: &str = "unadmitted";

/// One job's in-memory trail; [`PolicyDecisionLog::flush`] appends only the
/// records not yet on disk, so an accepted record is never rewritten.
#[derive(Debug, Default, PartialEq)]
pub struct PolicyDecisionLog {
    job_id: String,
    records: Vec<PolicyDecision>,
    flushed: usize,
    wall_time_ms: Option<u64>,
}

impl PolicyDecisionLog {
    /// A trail for `job_id`.
    #[must_use]
    pub fn new(job_id: String) -> Self {
        Self {
            job_id,
            records: Vec::new(),
            flushed: 0,
            wall_time_ms: None,
        }
    }

    /// Pin the wall clock (deterministic trails in tests).
    #[must_use]
    pub fn at(mut self, wall_time_ms: u64) -> Self {
        self.wall_time_ms = Some(wall_time_ms);
        self
    }

    /// Append one decision; returns the stamped record.
    pub fn append(&mut self, draft: PolicyDecisionDraft) -> PolicyDecision {
        let seq = u32::try_from(self.records.len() + 1).unwrap_or(u32::MAX);
        let prev_hash = self
            .records
            .last()
            .map_or_else(|| "0".repeat(64), |last| last.hash.clone());
        let mut record = PolicyDecision {
            seq,
            job_id: self.job_id.clone(),
            decision_point: draft.decision_point,
            action: draft.action,
            reason: draft.reason,
            matched_rule: draft.matched_rule,
            classifier: draft.classifier,
            list_version: draft.list_version,
            threshold: draft.threshold,
            policy: draft.policy,
            consent_record: draft.consent_record,
            score: draft.score,
            capability_row: draft.capability_row,
            prompt_sha256: draft.prompt_sha256,
            wall_time_ms: self.wall_time_ms.unwrap_or_else(now_ms),
            prev_hash,
            hash: String::new(),
        };
        record.hash = canonical_hash(&record);
        self.records.push(record.clone());
        record
    }

    /// Records accepted so far, in order.
    #[must_use]
    pub fn records(&self) -> &[PolicyDecision] {
        &self.records
    }

    /// Whether no decision was recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// The whole trail as JSONL bytes (deterministic).
    #[must_use]
    pub fn render(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for record in &self.records {
            push_line(&mut out, record);
        }
        out
    }

    /// sha256 of the rendered trail.
    #[must_use]
    pub fn digest(&self) -> String {
        hex(&Sha256::digest(self.render()))
    }

    /// The manifest/sidecar pointer, `None` for an empty trail.
    #[must_use]
    pub fn pointer(&self) -> Option<PolicyPointer> {
        if self.records.is_empty() {
            return None;
        }
        Some(PolicyPointer {
            file: POLICY_FILE.to_owned(),
            sha256: self.digest(),
            records: u32::try_from(self.records.len()).unwrap_or(u32::MAX),
        })
    }

    /// Append the not-yet-flushed records to `<dir>/policy-decisions.jsonl`.
    /// The file is opened append-only: an accepted record is never rewritten.
    pub fn flush(&mut self, dir: &Path) -> Result<(), String> {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(POLICY_FILE))
            .map_err(|e| format!("cannot open {}: {e}", dir.join(POLICY_FILE).display()))?;
        for record in &self.records[self.flushed..] {
            let mut line = Vec::new();
            push_line(&mut line, record);
            file.write_all(&line)
                .map_err(|e| format!("cannot append {POLICY_FILE}: {e}"))?;
            // Advance per record: a later write/sync failure must not replay
            // already-appended records and break the hash chain.
            self.flushed += 1;
        }
        file.sync_all()
            .map_err(|e| format!("cannot sync {POLICY_FILE}: {e}"))?;
        Ok(())
    }
}

/// sha256 of a record with its own `hash` field empty.
fn canonical_hash(record: &PolicyDecision) -> String {
    let bytes = serde_json::to_vec(record).unwrap_or_default();
    hex(&Sha256::digest(bytes))
}

fn push_line(out: &mut Vec<u8>, record: &PolicyDecision) {
    out.extend_from_slice(&serde_json::to_vec(record).unwrap_or_default());
    out.push(b'\n');
}

/// Re-validate a trail read back from disk: every line parses, `seq` is
/// 1..=n, each `prev_hash` equals the previous record's `hash` (64 zeros
/// first), and each `hash` recomputes. Returns the record count.
pub fn verify(bytes: &[u8]) -> Result<usize, String> {
    let mut prev = "0".repeat(64);
    let mut count = 0usize;
    for (index, line) in bytes.split(|byte| *byte == b'\n').enumerate() {
        if line.is_empty() {
            continue;
        }
        let record: PolicyDecision = serde_json::from_slice(line)
            .map_err(|e| format!("{}: record {} does not parse: {e}", POLICY_FILE, index + 1))?;
        let position = u32::try_from(index + 1).unwrap_or(u32::MAX);
        if record.seq != position {
            return Err(format!(
                "{}: record {} has seq {}",
                POLICY_FILE,
                index + 1,
                record.seq
            ));
        }
        if record.prev_hash != prev {
            return Err(format!(
                "{}: record {} does not chain to its predecessor",
                POLICY_FILE, record.seq
            ));
        }
        let mut recomputed = record.clone();
        recomputed.hash = String::new();
        if canonical_hash(&recomputed) != record.hash {
            return Err(format!(
                "{}: record {} was modified after acceptance",
                POLICY_FILE, record.seq
            ));
        }
        prev.clone_from(&record.hash);
        count += 1;
    }
    Ok(count)
}

/// Write a job bundle whose `policy-decisions.jsonl` is committed FIRST,
/// then pointed at by the manifest and the sidecar. An empty trail writes
/// the plain bundle (no file, no pointer).
pub fn write_bundle_with_policy(
    data_dir: &Path,
    inputs: &BundleInputs,
    image_bytes: &[u8],
    elapsed_ms: u64,
    log: &mut PolicyDecisionLog,
) -> Result<PathBuf, String> {
    if log.is_empty() {
        return super::write_bundle(data_dir, inputs, image_bytes, elapsed_ms);
    }
    let dir = data_dir.join("jobs").join(ulid::Ulid::new().to_string());
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("cannot create job dir {}: {e}", dir.display()))?;
    log.flush(&dir)?;
    let pointer = log
        .pointer()
        .ok_or_else(|| "empty policy trail".to_owned())?;
    super::write_bundle_variant(
        &dir,
        inputs,
        image_bytes,
        elapsed_ms,
        0,
        super::image_metadata::MANIFEST_NAME,
        None,
        Some(&pointer),
    )?;
    Ok(dir)
}

/// A bundle that holds nothing but a decision trail: the request was
/// refused before it produced anything (a tripped gate), and the denial
/// must still be on disk.
pub fn write_policy_only_bundle(
    data_dir: &Path,
    model_slug: &str,
    backend_id: &'static str,
    log: &mut PolicyDecisionLog,
) -> Result<PathBuf, String> {
    let inputs = BundleInputs {
        model_slug: model_slug.to_owned(),
        prompt: String::new(),
        seed: 0,
        steps: 0,
        width: 0,
        height: 0,
        format: honkbox_sd_core::OutputFormat::Png,
        backend_id,
        model_sha256: None,
        engine_version: None,
        sampler: String::new(),
        executed_kernel: None,
        scheduler: String::new(),
        cfg_scale: 0.0,
        negative_prompt: None,
        loras: Vec::new(),
        strength: None,
        mask_mode: None,
        mask_sha256: None,
        checkpoint_base_model: None,
        recipe: Some("policy-denial".to_owned()),
        hires: None,
        annotations: Vec::new(),
        provenance: None,
    };
    write_bundle_with_policy(data_dir, &inputs, &[], 0, log)
}

/// Attach a trail to an already-written bundle (batch bundles write their
/// per-variant manifests before the trail exists): append the file and put
/// the pointer beside it as `policy-decisions.pointer.json`. A no-op for an
/// empty trail.
pub fn attach_to_bundle(dir: &Path, log: &mut PolicyDecisionLog) -> Result<(), String> {
    if log.is_empty() {
        return Ok(());
    }
    log.flush(dir)?;
    let pointer = log
        .pointer()
        .ok_or_else(|| "empty policy trail".to_owned())?;
    let bytes = serde_json::to_vec_pretty(&pointer)
        .map_err(|e| format!("cannot encode the policy pointer: {e}"))?;
    super::write_atomic(dir, "policy-decisions.pointer.json", &bytes)
}

/// Lowercase hex of a digest.
pub(crate) fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        std::fmt::Write::write_fmt(&mut out, format_args!("{byte:02x}"))
            .expect("writing hex into a String cannot fail");
    }
    out
}

/// Lowercase hex sha256 of `bytes` (prompt hashing for decision records).
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn now_ms() -> u64 {
    u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.as_millis()),
    )
    .unwrap_or(u64::MAX)
}

#[cfg(test)]
#[path = "policy_decisions_tests.rs"]
mod tests;
