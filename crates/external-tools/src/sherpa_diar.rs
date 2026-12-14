//! sherpa-onnx speaker diarization adapter contract (`TASK-diarization-spike`).
//!
//! sherpa-onnx stays an operator-provisioned process boundary exactly like
//! the other external tools: honkbox never links onnxruntime, never installs
//! Python, and never downloads a segmentation model. One adapter binary (a
//! thin wrapper the operator provides around the sherpa-onnx offline
//! speaker-diarization pipeline) reads a WAV plus a JSON config and prints
//! one segment JSON document on stdout. This module is everything pure the
//! job needs: the exact argv, the output parser, the identity hash and the
//! transcript sidecar writer. The live round trip is `#[ignore]`d in the
//! tests because no adapter or model exists on this box.
//!
//! Honest scope: this is the fixture-backed spike slice. The wire shape is
//! the local sidecar only — no `OpenAI` DTO field is added (the transcript
//! sidecar carries model version + config hash, replayable and structurally
//! verifiable), and no cloud fallback or speaker database exists here.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::external_process::{ProcessError, RunRequest, run as run_process};
use crate::recipe::sha256_hex;

/// Stable engine id recorded in the sidecar.
pub const ENGINE_ID: &str = "sherpa-onnx-diar";

/// Sidecar schema tag; bumped before any wire-visible change.
pub const SIDECAR_SCHEMA: &str = "diarization-sidecar/v1";

/// Sidecar file name written next to the transcript in the job bundle.
pub const SIDECAR_FILE: &str = "diarization.sidecar.json";

/// Adapter binary resolved on `PATH` when the operator configures none.
pub const DEFAULT_ADAPTER: &str = "sherpa-onnx-diar-adapter";

/// Environment variable naming the operator's adapter binary.
pub const ADAPTER_ENV: &str = "HONKBOX_SHERPA_DIAR";

/// Wall-clock deadline for one bounded diarization run.
pub const DEFAULT_DEADLINE: Duration = Duration::from_secs(120);

/// One continuous speaker stretch, in milliseconds from the audio start.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiarSegment {
    /// Raw sherpa-onnx speaker index rendered as `speaker_<n>`.
    pub speaker: String,
    /// Turn start in milliseconds.
    pub start_ms: u64,
    /// Turn end (exclusive) in milliseconds.
    pub end_ms: u64,
    /// Upstream confidence, `0.0..=1.0`; `0.0` when the adapter omits it.
    pub confidence: f32,
}

/// One finished diarization run: what the job bundle records.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SherpaDiarization {
    /// Always [`ENGINE_ID`].
    pub engine_id: String,
    /// Adapter-reported model version, when the adapter prints one.
    pub model_version: Option<String>,
    /// sha256 over the exact config file bytes (identity of the run).
    pub config_hash: String,
    /// Audio length covered by the segments, in milliseconds.
    pub duration_ms: u64,
    /// Wall-clock adapter time in milliseconds.
    pub millis: u64,
    /// Distinct speakers, in order of first speech.
    pub speakers: Vec<String>,
    /// Speech spans, ordered by start time.
    pub turns: Vec<DiarSegment>,
    /// sha256 of the adapter binary that produced the run (the immutable
    /// pin; the adapter exposes no version flag, so `model_version` stays
    /// the recorded version identity).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binary_sha256: Option<String>,
    /// Always `contract` when a binary hash is recorded — never `bitexact`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub determinism_class: Option<String>,
}

/// Diarization failures (hand-rolled, no thiserror).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SherpaDiarError {
    /// The adapter could not be started, timed out or was cancelled.
    Process(ProcessError),
    /// The adapter exited non-zero.
    Failed(i32),
    /// The adapter's stdout was not the documented segment document.
    Output(String),
    /// A file the run depends on (config, sidecar target) misbehaved.
    Io(String),
}

impl fmt::Display for SherpaDiarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Process(err) => write!(f, "sherpa-onnx adapter process: {err}"),
            Self::Failed(status) => write!(f, "sherpa-onnx adapter failed: exit {status}"),
            Self::Output(detail) => write!(f, "sherpa-onnx adapter output: {detail}"),
            Self::Io(detail) => write!(f, "sherpa-onnx diarization file: {detail}"),
        }
    }
}

impl std::error::Error for SherpaDiarError {}

/// The configured adapter binary (never a value from a request).
#[must_use]
pub fn adapter() -> PathBuf {
    std::env::var_os(ADAPTER_ENV).map_or_else(|| PathBuf::from(DEFAULT_ADAPTER), PathBuf::from)
}

/// The exact adapter argv: config first, WAV last, both relative to the
/// per-job work dir the supervisor passes as cwd.
#[must_use]
pub fn diarize_args(config: &Path, wav: &Path) -> Vec<String> {
    vec![
        String::from("--config"),
        config.display().to_string(),
        String::from("--wav"),
        wav.display().to_string(),
    ]
}

/// sha256 over the exact config file bytes; a replaced model path, threshold
/// or cluster setting changes the identity and thereby the sidecar.
pub fn config_identity(config: &Path) -> Result<String, SherpaDiarError> {
    let bytes = std::fs::read(config)
        .map_err(|err| SherpaDiarError::Io(format!("{}: {err}", config.display())))?;
    Ok(sha256_hex(&bytes))
}

/// One adapter segment as documented on stdout.
#[derive(Debug, Deserialize)]
struct RawSegment {
    speaker: String,
    /// Seconds from the audio start.
    start: f64,
    /// Exclusive end, seconds.
    end: f64,
    #[serde(default)]
    confidence: Option<f32>,
}

/// The adapter's stdout document.
#[derive(Debug, Deserialize)]
struct RawOutput {
    #[serde(default)]
    model_version: Option<String>,
    #[serde(default)]
    segments: Vec<RawSegment>,
}

fn seconds_to_ms(seconds: f64) -> u64 {
    // `max(0.0)` makes the cast sign-safe; round-trip inputs are bounded by
    // the audio length, so truncation cannot occur for real inputs.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (seconds * 1_000.0).round().max(0.0) as u64
    }
}

/// Parse the adapter's stdout segment document. Segments are ordered by start
/// time; an empty segment list is the honest "no speech found" result, not
/// an error.
pub fn parse_output(stdout: &str) -> Result<(Option<String>, Vec<DiarSegment>), SherpaDiarError> {
    let raw: RawOutput = serde_json::from_str(stdout)
        .map_err(|err| SherpaDiarError::Output(format!("not segment JSON: {err}")))?;
    let mut turns = Vec::with_capacity(raw.segments.len());
    for seg in raw.segments {
        if seg.speaker.is_empty() {
            return Err(SherpaDiarError::Output(String::from("empty speaker label")));
        }
        let (start, end) = (seconds_to_ms(seg.start), seconds_to_ms(seg.end));
        if end < start {
            return Err(SherpaDiarError::Output(format!(
                "segment ends before it starts: {seg:?}"
            )));
        }
        turns.push(DiarSegment {
            speaker: format!("speaker_{}", seg.speaker.trim_start_matches("speaker_")),
            start_ms: start,
            end_ms: end,
            confidence: seg.confidence.unwrap_or(0.0).clamp(0.0, 1.0),
        });
    }
    turns.sort_by_key(|turn| (turn.start_ms, turn.speaker.clone()));
    Ok((raw.model_version, turns))
}

/// Run the adapter once under the supervisor and assemble the result. The
/// config hash is taken from the file bytes before the process starts, so a
/// cancelled run still records the identity it would have carried. Setting
/// `cancel` writes the `cancel` marker in `cwd` and terminates the adapter
/// process group promptly (kill-on-cancel), not at the deadline.
pub fn diarize(
    binary: &Path,
    cwd: &Path,
    config: &Path,
    wav: &Path,
    cancel: &AtomicBool,
) -> Result<SherpaDiarization, SherpaDiarError> {
    let config_hash = config_identity(config)?;
    let started = Instant::now();
    let req = RunRequest {
        binary: binary.to_path_buf(),
        args: diarize_args(config, wav),
        cwd: cwd.to_path_buf(),
        deadline: DEFAULT_DEADLINE,
        cancel: Some(cwd.join("cancel")),
    };
    let result = run_process(&req, cancel).map_err(SherpaDiarError::Process)?;
    if !result.ok() {
        return Err(SherpaDiarError::Failed(result.status.unwrap_or(-1)));
    }
    let (model_version, turns) = parse_output(&result.stdout)?;
    let mut speakers = Vec::new();
    for turn in &turns {
        if !speakers.contains(&turn.speaker) {
            speakers.push(turn.speaker.clone());
        }
    }
    let binary_sha256 = Some(crate::sidecar_pin::hash_binary_streaming(binary).map_err(
        |error| match error {
            crate::sidecar_pin::PinError::Io(reason) => SherpaDiarError::Io(reason),
            other => SherpaDiarError::Io(other.to_string()),
        },
    )?);
    Ok(SherpaDiarization {
        engine_id: String::from(ENGINE_ID),
        binary_sha256,
        determinism_class: Some(crate::sidecar_pin::SIDECAR_DETERMINISM_CLASS.to_owned()),
        model_version,
        config_hash,
        duration_ms: turns.iter().map(|turn| turn.end_ms).max().unwrap_or(0),
        millis: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        speakers,
        turns,
    })
}

/// Write the transcript sidecar: replayable, structurally verifiable, and
/// carrying model version + config hash. Returns the written path.
pub fn write_sidecar(dir: &Path, result: &SherpaDiarization) -> Result<PathBuf, SherpaDiarError> {
    let doc = json!({
        "schema": SIDECAR_SCHEMA,
        "engine_id": result.engine_id,
        "model_version": result.model_version,
        "config_hash": result.config_hash,
        "duration_ms": result.duration_ms,
        "millis": result.millis,
        "speakers": result.speakers,
        "turns": result.turns,
    });
    let path = dir.join(SIDECAR_FILE);
    let body = serde_json::to_string_pretty(&doc)
        .map_err(|err| SherpaDiarError::Output(format!("sidecar serialize: {err}")))?;
    std::fs::write(&path, body)
        .map_err(|err| SherpaDiarError::Io(format!("{}: {err}", path.display())))?;
    Ok(path)
}

#[cfg(test)]
#[path = "sherpa_diar/tests.rs"]
mod tests;
