//! Private, atomic inference-job journals.
// size-allow: 640
//!
//! The journal is recovery metadata, never the public completion marker. A
//! bundle's `status.json` remains authoritative for consumers.

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const SCHEMA: &str = "honkbox.job-journal.v1";
const DIAGNOSTIC_MAX_CHARS: usize = 512;
const HEX: &[u8; 16] = b"0123456789abcdef";
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[path = "job_journal/terminal.rs"]
mod terminal;

pub use terminal::{Terminal, terminal_status};

/// Canonical stage ids and plans. Every producer uses this one vocabulary;
/// the landed Blender records already carry the same `prepare`/`blender` ids.
pub mod stages {
    pub const PREPARE: &str = "prepare";
    pub const RENDER: &str = "render";
    #[allow(
        dead_code,
        reason = "stage vocabulary is asserted by the journal harness"
    )]
    pub const BLENDER: &str = "blender";
    pub const INFER: &str = "infer";

    /// Image generation: verified request plan, then one render stage.
    pub const IMAGE: &[(&str, bool)] = &[(PREPARE, true), (RENDER, false)];
    /// Chat completions: one in-process inference stage.
    pub const CHAT: &[(&str, bool)] = &[(INFER, false)];
}

/// Durable lifecycle state. `Succeeded` is recovery metadata only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Running,
    Interrupted,
    Failed,
    Cancelled,
    Succeeded,
}

/// One declared stage and whether a verified completed stage may be skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageState {
    Pending,
    Running,
    Done,
    Failed,
    Cancelled,
}

/// External submission certainty. `Unknown` always blocks resume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExternalState {
    NotSubmitted,
    Submitted,
    Reaped,
    Unknown,
}

/// Stages an explicit resume may skip after verifying their output hashes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[allow(dead_code, reason = "harness-only contract")]
pub struct ResumePlan {
    pub attempt: u32,
    pub completed_stages: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Stage {
    id: String,
    state: StageState,
    idempotent: bool,
    output_sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Record {
    schema: String,
    job_id: String,
    bundle_id: String,
    plan_sha256: String,
    status: Status,
    attempt: u32,
    stages: Vec<Stage>,
    external_state: ExternalState,
    diagnostic: Option<String>,
}

/// One caller-owned journal. Every transition durably replaces `job.json`.
pub struct Journal {
    root: PathBuf,
    record: Record,
}

impl Journal {
    /// Create the running record before any expensive work starts.
    pub fn create(
        data_dir: &Path,
        job_id: &str,
        bundle_id: &str,
        plan_sha256: &str,
        stages: &[(&str, bool)],
    ) -> Result<Self, String> {
        validate_id(job_id)?;
        validate_id(bundle_id)?;
        validate_hash(plan_sha256)?;
        let mut ids = std::collections::HashSet::new();
        let stages = stages
            .iter()
            .map(|(id, idempotent)| {
                validate_id(id)?;
                if !ids.insert((*id).to_owned()) {
                    return Err(format!("duplicate journal stage {id:?}"));
                }
                Ok(Stage {
                    id: (*id).to_owned(),
                    state: StageState::Pending,
                    idempotent: *idempotent,
                    output_sha256: None,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let root = data_dir.join("job-journal");
        let path = journal_path(&root, job_id);
        if path.exists() {
            return Err(format!("journal already exists for job {job_id}"));
        }
        let journal = Self {
            root,
            record: Record {
                schema: SCHEMA.to_owned(),
                job_id: job_id.to_owned(),
                bundle_id: bundle_id.to_owned(),
                plan_sha256: plan_sha256.to_owned(),
                status: Status::Running,
                attempt: 1,
                stages,
                external_state: ExternalState::NotSubmitted,
                diagnostic: None,
            },
        };
        journal.write()?;
        Ok(journal)
    }

    /// Load and validate one journal.
    #[allow(dead_code, reason = "harness-only contract")]
    pub fn load(data_dir: &Path, job_id: &str) -> Result<Self, String> {
        validate_id(job_id)?;
        let root = data_dir.join("job-journal");
        let path = journal_path(&root, job_id);
        let bytes = fs::read(&path)
            .map_err(|err| format!("cannot read journal {}: {err}", path.display()))?;
        let record: Record = serde_json::from_slice(&bytes)
            .map_err(|err| format!("invalid journal {job_id}: {err}"))?;
        validate_record(&record, job_id)?;
        Ok(Self { root, record })
    }

    /// Current lifecycle state.
    #[allow(dead_code, reason = "harness-only contract")]
    pub fn status(&self) -> Status {
        self.record.status
    }

    /// Current attempt number.
    pub fn attempt(&self) -> u32 {
        self.record.attempt
    }

    /// Bundle whose public terminal record owns completion.
    #[allow(dead_code, reason = "called by the journal harness")]
    pub fn bundle_id(&self) -> &str {
        &self.record.bundle_id
    }

    /// Move one pending stage to running.
    pub fn start_stage(&mut self, id: &str) -> Result<(), String> {
        let stage = self.stage_mut(id)?;
        if stage.state != StageState::Pending {
            return Err(format!("journal stage {id:?} is not pending"));
        }
        stage.state = StageState::Running;
        stage.output_sha256 = None;
        self.write()
    }

    /// Commit one stage output digest and its durable verification evidence.
    pub fn complete_stage(
        &mut self,
        id: &str,
        output_sha256: &str,
        evidence: &[&[u8]],
    ) -> Result<(), String> {
        validate_hash(output_sha256)?;
        if hash_parts(evidence) != output_sha256 {
            return Err(format!("journal stage {id:?} evidence hash mismatch"));
        }
        if self.stage_mut(id)?.state != StageState::Running {
            return Err(format!("journal stage {id:?} is not running"));
        }
        for (index, bytes) in evidence.iter().enumerate() {
            let path = evidence_path(&self.root, &self.record.job_id, id, index);
            write_bytes(&self.root, &path, bytes)?;
        }
        let stage = self.stage_mut(id)?;
        stage.state = StageState::Done;
        stage.output_sha256 = Some(output_sha256.to_owned());
        self.write()
    }

    /// Record external submission certainty before/after a child runs.
    pub fn set_external(&mut self, state: ExternalState) -> Result<(), String> {
        self.record.external_state = state;
        self.write()
    }

    /// Mark failure while preserving the last committed stage.
    pub fn fail(&mut self, diagnostic: &str) -> Result<(), String> {
        self.record.status = Status::Failed;
        self.record.diagnostic = bounded(diagnostic);
        if let Some(stage) = self
            .record
            .stages
            .iter_mut()
            .find(|stage| stage.state == StageState::Running)
        {
            stage.state = StageState::Failed;
        }
        if self.record.external_state == ExternalState::Submitted {
            self.record.external_state = ExternalState::Unknown;
        }
        self.write()
    }

    /// Mark cancellation without promoting partial output.
    pub fn cancel(&mut self) -> Result<(), String> {
        self.record.status = Status::Cancelled;
        if let Some(stage) = self
            .record
            .stages
            .iter_mut()
            .find(|stage| stage.state == StageState::Running)
        {
            stage.state = StageState::Cancelled;
        }
        if self.record.external_state == ExternalState::Submitted {
            self.record.external_state = ExternalState::Unknown;
        }
        self.write()
    }

    /// Mark recovery metadata succeeded. For a job with a bundle, prefer
    /// [`Self::finish_published`], which proves the terminal publication
    /// instead of trusting the caller's ordering.
    pub fn finish(&mut self) -> Result<(), String> {
        if self
            .record
            .stages
            .iter()
            .any(|stage| stage.state != StageState::Done)
        {
            return Err("cannot finish a journal with incomplete stages".to_owned());
        }
        self.record.status = Status::Succeeded;
        self.record.diagnostic = None;
        self.write()
    }

    /// Mark recovery metadata succeeded only once the bundle's terminal
    /// publication is durable: publication writes the manifest and then the
    /// terminal record, and this journal is settled strictly after both.
    pub fn finish_published(&mut self, bundle: &Path) -> Result<(), String> {
        if terminal_status(bundle) != Some(Terminal::Done) {
            return Err(
                "cannot finish: the bundle has no published done terminal record".to_owned(),
            );
        }
        self.finish()
    }

    /// Verify a resume plan without mutating the journal. Re-dispatch is a
    /// fresh submission; this only reports which completed stages are
    /// provably reusable from their durable evidence.
    #[allow(dead_code, reason = "harness-only contract")]
    pub fn resume(
        &mut self,
        expected_plan_sha256: &str,
        mut verify: impl FnMut(&str, &str) -> Result<(), String>,
    ) -> Result<ResumePlan, String> {
        if !matches!(self.record.status, Status::Interrupted | Status::Failed) {
            return Err("only interrupted or failed journals can resume".to_owned());
        }
        if self.record.plan_sha256 != expected_plan_sha256 {
            return Err("journal plan hash mismatch".to_owned());
        }
        if matches!(
            self.record.external_state,
            ExternalState::Submitted | ExternalState::Unknown
        ) {
            return Err("external submission is not reconciled".to_owned());
        }
        let mut completed_stages = Vec::new();
        for stage in &self.record.stages {
            if stage.state != StageState::Done {
                continue;
            }
            let hash = stage
                .output_sha256
                .as_deref()
                .ok_or_else(|| format!("journal stage {:?} has no output hash", stage.id))?;
            verify(&stage.id, hash)?;
            if stage.idempotent {
                completed_stages.push(stage.id.clone());
            }
        }
        Ok(ResumePlan {
            attempt: self.record.attempt,
            completed_stages,
        })
    }

    fn stage_mut(&mut self, id: &str) -> Result<&mut Stage, String> {
        self.record
            .stages
            .iter_mut()
            .find(|stage| stage.id == id)
            .ok_or_else(|| format!("unknown journal stage {id:?}"))
    }

    fn write(&self) -> Result<(), String> {
        write_record(&self.root, &self.record)
    }
}

/// One admitted HTTP job's journal. `succeed`/`cancel` write an explicit
/// terminal record; a plain drop records a failure, so an early return or a
/// panic never leaves a Running journal for restart to guess at.
pub struct Guard {
    journal: Journal,
    settled: bool,
}

#[allow(
    dead_code,
    reason = "Guard methods are called from route modules, which are not linked into every test harness"
)]
impl Guard {
    pub fn new(journal: Journal) -> Self {
        Self {
            journal,
            settled: false,
        }
    }

    /// Move the next declared stage to running.
    pub fn start(&mut self, stage: &str) -> Result<(), String> {
        self.journal.start_stage(stage)
    }

    /// Commit verified durable evidence for a completed stage.
    pub fn complete(&mut self, stage: &str, hash: &str, evidence: &[&[u8]]) -> Result<(), String> {
        self.journal.complete_stage(stage, hash, evidence)
    }

    /// Commit the final stage's evidence, then mark recovery metadata done.
    pub fn succeed(&mut self, stage: &str, evidence: &[&[u8]]) -> Result<(), String> {
        let hash = hash_parts(evidence);
        self.journal.complete_stage(stage, &hash, evidence)?;
        self.journal.finish()?;
        self.settled = true;
        Ok(())
    }

    /// Record a failed job with a bounded diagnostic.
    pub fn fail(&mut self, diagnostic: &str) {
        let _ = self.journal.fail(diagnostic);
        self.settled = true;
    }

    /// Record a cancelled job without promoting partial output.
    pub fn cancel(&mut self) {
        let _ = self.journal.cancel();
        self.settled = true;
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        if self.settled {
            return;
        }
        tracing::warn!(
            job_id = %self.journal.record.job_id,
            "job exited without a terminal journal outcome"
        );
        let _ = self
            .journal
            .fail("handler exited before a terminal outcome");
    }
}

/// Create the admission journal for one HTTP job. `None` data dir means
/// durable journals are disabled on this server; an I/O error is returned so
/// the caller can log it and continue without recovery metadata.
pub fn admit(
    data_dir: Option<&Path>,
    job_id: &str,
    plan_sha256: &str,
    plan_stages: &'static [(&'static str, bool)],
) -> Result<Option<Guard>, String> {
    let Some(data_dir) = data_dir else {
        return Ok(None);
    };
    // HTTP jobs have no Blender-style bundle of their own. The registry job
    // id is the stable handle; reconciliation only looks for a `done`
    // status.json, which these jobs never publish.
    let journal = Journal::create(data_dir, job_id, job_id, plan_sha256, plan_stages)?;
    Ok(Some(Guard::new(journal)))
}

/// Mark orphaned running journals interrupted. A durable `done` bundle wins.
#[allow(dead_code, reason = "harness-only contract")]
pub fn reconcile(data_dir: &Path) -> Vec<String> {
    let root = data_dir.join("job-journal");
    let mut errors = Vec::new();
    let Ok(entries) = fs::read_dir(&root) else {
        return errors;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            continue;
        }
        let Some(job_id) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        let mut journal = match Journal::load(data_dir, job_id) {
            Ok(journal) => journal,
            Err(err) => {
                errors.push(err);
                continue;
            }
        };
        if journal.status() != Status::Running {
            continue;
        }
        let bundle = data_dir.join("jobs").join(&journal.record.bundle_id);
        if let Err(err) = settle_after_bundle(&mut journal, terminal_status(&bundle)) {
            errors.push(err);
        }
    }
    errors
}

/// Settle a running journal from its bundle's durable terminal publication.
/// The public record wins: a terminal status is mirrored, and only a
/// published `done` is success. No terminal record means the process died
/// mid-flight - `interrupted`, never a silent restart.
fn settle_after_bundle(journal: &mut Journal, terminal: Option<Terminal>) -> Result<(), String> {
    match terminal {
        Some(Terminal::Done) => {
            journal.record.status = Status::Succeeded;
            journal.record.external_state = ExternalState::Reaped;
            journal.record.diagnostic = None;
            journal.write()
        }
        Some(Terminal::Failed) => journal.fail("bundle terminal status is failed"),
        Some(Terminal::Unpublished) => {
            journal.fail("bundle status is done without a published manifest")
        }
        Some(Terminal::Cancelled) => journal.cancel(),
        None => {
            journal.record.status = Status::Interrupted;
            if journal.record.external_state == ExternalState::Submitted {
                journal.record.external_state = ExternalState::Unknown;
            }
            journal.write()
        }
    }
}

/// Canonical JSON plan bytes and their digest, so a producer can record the
/// exact admitted plan as durable stage evidence.
pub fn plan_bytes(value: &impl Serialize) -> Result<(Vec<u8>, String), String> {
    let bytes =
        serde_json::to_vec(value).map_err(|err| format!("cannot encode journal plan: {err}"))?;
    let hash = hash_parts(&[bytes.as_slice()]);
    Ok((bytes, hash))
}

/// Hash a canonical JSON value for the durable plan identity.
pub fn hash_json(value: &impl Serialize) -> Result<String, String> {
    plan_bytes(value).map(|(_, hash)| hash)
}

/// Hash length-delimited byte parts without ambiguous concatenation.
pub fn hash_parts(parts: &[&[u8]]) -> String {
    let mut hash = Sha256::new();
    for part in parts {
        hash.update((part.len() as u64).to_be_bytes());
        hash.update(part);
    }
    let digest = hash.finalize();
    let mut encoded = String::with_capacity(64);
    for byte in digest {
        let byte = usize::from(byte);
        encoded.push(HEX[byte >> 4] as char);
        encoded.push(HEX[byte & 0x0f] as char);
    }
    encoded
}

#[allow(dead_code, reason = "used by harness-only load/reconcile")]
fn validate_record(record: &Record, job_id: &str) -> Result<(), String> {
    if record.schema != SCHEMA || record.job_id != job_id || record.attempt == 0 {
        return Err(format!("journal schema or identity mismatch for {job_id}"));
    }
    validate_id(&record.bundle_id)?;
    validate_hash(&record.plan_sha256)?;
    let mut ids = std::collections::HashSet::new();
    for stage in &record.stages {
        validate_id(&stage.id)?;
        if !ids.insert(&stage.id) {
            return Err(format!("duplicate journal stage {:?}", stage.id));
        }
        if stage.state == StageState::Done {
            validate_hash(stage.output_sha256.as_deref().unwrap_or_default())?;
        }
    }
    Ok(())
}

fn validate_id(id: &str) -> Result<(), String> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
    {
        return Err(format!("unsafe journal id {id:?}"));
    }
    Ok(())
}

fn validate_hash(hash: &str) -> Result<(), String> {
    if hash.len() != 64
        || !hash
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err("journal hash must be 64 lowercase hex characters".to_owned());
    }
    Ok(())
}

fn bounded(text: &str) -> Option<String> {
    (!text.is_empty()).then(|| text.chars().take(DIAGNOSTIC_MAX_CHARS).collect())
}

fn journal_path(root: &Path, job_id: &str) -> PathBuf {
    root.join(format!("{job_id}.json"))
}

fn write_record(root: &Path, record: &Record) -> Result<(), String> {
    let bytes =
        serde_json::to_vec_pretty(record).map_err(|err| format!("cannot encode journal: {err}"))?;
    write_bytes(root, &journal_path(root, &record.job_id), &bytes)
}

fn evidence_path(root: &Path, job_id: &str, stage: &str, index: usize) -> PathBuf {
    root.join(format!("{job_id}.{stage}.{index}.evidence"))
}

/// Durable parts whose `hash_parts` equals the committed stage digest.
/// Stored beside the journal so bundle cleanup cannot invalidate a resume.
#[allow(dead_code, reason = "harness-only contract")]
pub fn stage_evidence(data_dir: &Path, job_id: &str, stage: &str) -> Result<Vec<Vec<u8>>, String> {
    let root = data_dir.join("job-journal");
    let mut parts = Vec::new();
    for index in 0..32 {
        match fs::read(evidence_path(&root, job_id, stage, index)) {
            Ok(bytes) => parts.push(bytes),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => break,
            Err(err) => return Err(format!("cannot read stage evidence: {err}")),
        }
    }
    if parts.is_empty() {
        return Err(format!("no durable evidence for stage {stage:?}"));
    }
    Ok(parts)
}

fn write_bytes(root: &Path, path: &Path, bytes: &[u8]) -> Result<(), String> {
    fs::create_dir_all(root)
        .map_err(|err| format!("cannot create journal root {}: {err}", root.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(root, fs::Permissions::from_mode(0o700))
            .map_err(|err| format!("cannot protect journal root {}: {err}", root.display()))?;
    }
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("journal");
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let temp = root.join(format!(
        ".{name}.{nonce}.{}.part",
        TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temp)
        .map_err(|err| format!("cannot create journal temp {}: {err}", temp.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|err| format!("cannot write journal temp {}: {err}", temp.display()))?;
    drop(file);
    fs::rename(&temp, path)
        .map_err(|err| format!("cannot commit journal {}: {err}", path.display()))?;
    if let Ok(dir) = File::open(root) {
        let _ = dir.sync_all();
    }
    Ok(())
}
