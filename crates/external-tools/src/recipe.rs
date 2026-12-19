//! The shared result protocol of the supervised external recipes
//! (scene render, rig, splat turntable, ...).
//!
//! A recipe is handed `<job.json> <result.json>` after `--`. It writes one
//! JSON document to the result path and prints `HONKBOX_PROGRESS={json}`
//! lines on stdout. The document is closed: `artifacts`, `warnings`,
//! `cancelled`, `failed_stage`, `error` and `tool_version`. A non-zero exit
//! with a result document keeps the recipe's own named failure; a missing
//! or unreadable document is [`RecipeError::NoResult`], never an invented
//! reason.

use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::ProgressEvent;

/// The marker every recipe prints before a progress event.
const PROGRESS_PREFIX: &str = "HONKBOX_PROGRESS=";

/// The files one recipe run needs on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipeFiles {
    /// The recipe script (`--python`); `None` for a binary without a script.
    pub script: Option<PathBuf>,
    /// The job JSON the recipe reads.
    pub job: PathBuf,
    /// Where the recipe writes its result.
    pub result: PathBuf,
    /// The cancel marker the recipe checks between units of work.
    pub cancel: PathBuf,
}

/// One artifact a recipe produced.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct RecipeArtifact {
    /// Absolute path the recipe wrote.
    pub path: PathBuf,
    /// What it is (`render`, `model`, `report`, ...).
    #[serde(default)]
    pub kind: String,
}

/// What a recipe wrote to its result file.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct RecipeResult {
    /// The files the recipe produced, in emission order.
    #[serde(default)]
    pub artifacts: Vec<RecipeArtifact>,
    /// Non-fatal notes.
    #[serde(default)]
    pub warnings: Vec<String>,
    /// The recipe stopped at a unit boundary because cancel was requested.
    #[serde(default)]
    pub cancelled: bool,
    /// The unit that failed.
    #[serde(default)]
    pub failed_stage: Option<String>,
    /// The recipe's own message.
    #[serde(default)]
    pub error: Option<String>,
    /// The tool version string the recipe reported.
    #[serde(default)]
    pub tool_version: String,
}

impl RecipeResult {
    /// Read the result document a recipe wrote.
    pub fn read(path: &Path) -> Result<Self, RecipeError> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| RecipeError::NoResult(format!("the recipe wrote no result: {e}")))?;
        serde_json::from_str(&raw)
            .map_err(|e| RecipeError::NoResult(format!("unreadable result: {e}")))
    }

    /// The named failure the recipe recorded, if any.
    #[must_use]
    pub fn failure(&self) -> Option<RecipeError> {
        if self.cancelled {
            return Some(RecipeError::Cancelled);
        }
        match (&self.failed_stage, &self.error) {
            (Some(stage), Some(error)) => Some(RecipeError::Failed(format!(
                "stage {stage} failed: {error}"
            ))),
            (Some(stage), None) => Some(RecipeError::Failed(format!("stage {stage} failed"))),
            (None, Some(error)) => Some(RecipeError::Failed(error.clone())),
            (None, None) => None,
        }
    }

    /// Whether the recipe listed `path` among its artifacts.
    #[must_use]
    pub fn lists(&self, path: &Path) -> bool {
        self.artifacts.iter().any(|artifact| artifact.path == path)
    }
}

/// Why a supervised recipe did not finish.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecipeError {
    /// The binary is not installed (or not where it was pointed).
    NotInstalled,
    /// The job description cannot be handed to the recipe.
    InvalidJob(String),
    /// The job outlived its deadline and was killed.
    Timeout(Duration),
    /// The job was cancelled at a unit boundary.
    Cancelled,
    /// The recipe failed; the reason is its own message.
    Failed(String),
    /// The recipe finished without writing a usable result.
    NoResult(String),
}

impl fmt::Display for RecipeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotInstalled => f.write_str("the external tool is not installed"),
            Self::InvalidJob(reason) => write!(f, "invalid job: {reason}"),
            Self::Timeout(limit) => write!(f, "the job exceeded its {limit:?} deadline"),
            Self::Cancelled => f.write_str("the job was cancelled"),
            Self::Failed(reason) => write!(f, "the recipe failed: {reason}"),
            Self::NoResult(reason) => write!(f, "no result: {reason}"),
        }
    }
}

impl std::error::Error for RecipeError {}

/// The named failure a non-zero exit left behind, when the recipe wrote one.
#[must_use]
pub fn structured_error(result_path: &Path) -> Option<RecipeError> {
    RecipeResult::read(result_path).ok()?.failure()
}

/// Write a recipe script and its job JSON into `dir`. The job is encoded
/// by `job`, which sees the final file paths (the recipe's result and
/// cancel paths are part of its description).
pub fn write_recipe(
    dir: &Path,
    script: Option<(&str, &str)>,
    job: impl FnOnce(&RecipeFiles) -> Result<Vec<u8>, RecipeError>,
) -> Result<RecipeFiles, RecipeError> {
    std::fs::create_dir_all(dir)
        .map_err(|e| RecipeError::Failed(format!("cannot create {}: {e}", dir.display())))?;
    let files = RecipeFiles {
        script: script.map(|(name, _)| dir.join(name)),
        job: dir.join("job.json"),
        result: dir.join("result.json"),
        cancel: dir.join("cancel"),
    };
    if let Some((_, source)) = script {
        let path = files.script.clone().expect("a script path");
        std::fs::write(&path, source)
            .map_err(|e| RecipeError::Failed(format!("cannot write the recipe: {e}")))?;
    }
    let job_bytes = job(&files)?;
    std::fs::write(&files.job, job_bytes)
        .map_err(|e| RecipeError::Failed(format!("cannot write the job: {e}")))?;
    Ok(files)
}

/// The `--` tail every recipe takes: the job JSON and the result path.
#[must_use]
pub fn recipe_tail(files: &RecipeFiles) -> Vec<String> {
    vec![
        "--".to_owned(),
        files.job.display().to_string(),
        files.result.display().to_string(),
    ]
}

/// The progress events a recipe printed on stdout.
#[must_use]
pub fn parse_progress(stdout: &str) -> Vec<ProgressEvent> {
    stdout
        .lines()
        .filter_map(|line| line.trim().strip_prefix(PROGRESS_PREFIX))
        .filter_map(|payload| serde_json::from_str(payload).ok())
        .collect()
}

/// The sha256 of a byte slice, lowercase hex.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        use std::fmt::Write as _;
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Whether `bytes` starts with the PNG signature and an `IHDR`, and the
/// dimensions that header declares.
#[must_use]
pub fn png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 24 || !bytes.starts_with(b"\x89PNG\r\n\x1a\n") || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    Some((width, height))
}

/// Why a process could not be started.
#[must_use]
pub fn spawn_error(bin: &Path, err: &std::io::Error) -> RecipeError {
    if err.kind() == std::io::ErrorKind::NotFound {
        RecipeError::NotInstalled
    } else {
        RecipeError::Failed(format!("cannot start {}: {err}", bin.display()))
    }
}

/// Drain cap shared by every tool-output reader (the process supervisor's
/// `external_process::run` drains and the `run_tool_output` probe path). A
/// chatty child is killed by its deadline, not by its byte count, so the
/// buffer must be bounded independently: past this cap the drain keeps
/// reading to EOF but discards. The result types have no room for a
/// `truncated` flag and this crate has no logging dependency, so
/// truncation is silent by design (parsers here only read progress
/// headers and small diagnostic text, well under the cap).
pub const DRAIN_CAP_BYTES: usize = 1024 * 1024;

/// Read a pipe to the end (tool output is bytes; invalid UTF-8 is replaced),
/// buffering at most [`DRAIN_CAP_BYTES`] and silently discarding anything
/// beyond it (this crate has no logging dependency, so truncation is not
/// otherwise observable; tool messages are progress/diagnostic text, and
/// the first megabyte is what every parser here reads).
#[must_use]
pub fn drain(mut stream: impl Read) -> String {
    let mut buffer = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let keep = n.min(DRAIN_CAP_BYTES.saturating_sub(buffer.len()));
                buffer.extend_from_slice(&chunk[..keep]);
            }
        }
    }
    String::from_utf8_lossy(&buffer).into_owned()
}

/// The last lines of a tool message.
#[must_use]
pub fn tail(text: &str, lines: usize) -> String {
    let collected: Vec<&str> = text.lines().collect();
    let start = collected.len().saturating_sub(lines);
    collected[start..].join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_progress_reads_one_valid_line() {
        let events =
            parse_progress("HONKBOX_PROGRESS={\"stage\":\"render\",\"event\":\"start\"}\n");
        assert_eq!(
            events,
            vec![ProgressEvent {
                stage: "render".into(),
                event: "start".into()
            }]
        );
    }

    #[test]
    fn parse_progress_keeps_lines_in_order() {
        let stdout = "HONKBOX_PROGRESS={\"stage\":\"a\",\"event\":\"start\"}\n\
                      noise before the recipe ran\n\
                      HONKBOX_PROGRESS={\"stage\":\"a\",\"event\":\"done\"}\n";
        let events = parse_progress(stdout);
        assert_eq!(events.len(), 2);
        assert_eq!(
            events[0],
            ProgressEvent {
                stage: "a".into(),
                event: "start".into()
            }
        );
        assert_eq!(
            events[1],
            ProgressEvent {
                stage: "a".into(),
                event: "done".into()
            }
        );
    }

    #[test]
    fn parse_progress_drops_malformed_payload_but_keeps_neighbours() {
        let stdout = "HONKBOX_PROGRESS={\"stage\":\"a\",\"event\":\"start\"}\n\
                      HONKBOX_PROGRESS=not json\n\
                      HONKBOX_PROGRESS={\"stage\":\"a\",\"event\":\"done\"}\n";
        let events = parse_progress(stdout);
        assert_eq!(
            events,
            vec![
                ProgressEvent {
                    stage: "a".into(),
                    event: "start".into()
                },
                ProgressEvent {
                    stage: "a".into(),
                    event: "done".into()
                }
            ]
        );
    }

    #[test]
    fn parse_progress_keeps_duplicate_lines() {
        let line = "HONKBOX_PROGRESS={\"stage\":\"s\",\"event\":\"done\"}\n";
        let events = parse_progress(&line.repeat(2));
        assert_eq!(
            events,
            vec![
                ProgressEvent {
                    stage: "s".into(),
                    event: "done".into()
                };
                2
            ]
        );
    }

    #[test]
    fn parse_progress_ignores_marker_inside_other_text() {
        let stdout = "the marker is HONKBOX_PROGRESS={\"stage\":\"x\",\"event\":\"start\"} mid-line\n\
                      and  HONKBOX_PROGRESS={\"stage\":\"y\",\"event\":\"done\"} is indented\n";
        assert_eq!(parse_progress(stdout), Vec::new());
    }

    #[test]
    fn parse_progress_drops_payload_missing_a_required_field() {
        let stdout = "HONKBOX_PROGRESS={\"stage\":\"only-stage\"}\n";
        assert_eq!(parse_progress(stdout), Vec::new());
    }

    #[test]
    fn parse_progress_empty_input_is_empty() {
        assert_eq!(parse_progress(""), Vec::new());
    }

    #[test]
    fn png_dimensions_reads_ihdr_width_and_height() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&[0, 0, 0, 13]);
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&4u32.to_be_bytes());
        png.extend_from_slice(&3u32.to_be_bytes());
        assert_eq!(png_dimensions(&png), Some((4, 3)));

        png[16..20].copy_from_slice(&1u32.to_be_bytes());
        png[20..24].copy_from_slice(&1u32.to_be_bytes());
        assert_eq!(png_dimensions(&png), Some((1, 1)));
    }

    #[test]
    fn png_dimensions_none_below_24_bytes() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&[0u8; 10]);
        assert_eq!(png_dimensions(&png), None);
    }

    #[test]
    fn png_dimensions_none_without_ihdr_chunk() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&[0, 0, 0, 13]);
        png.extend_from_slice(b"IDAT");
        png.extend_from_slice(&[0u8; 8]);
        assert_eq!(png_dimensions(&png), None);
    }

    #[test]
    fn png_dimensions_allows_zero_dimensions() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&[0, 0, 0, 13]);
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&0u32.to_be_bytes());
        png.extend_from_slice(&0u32.to_be_bytes());
        assert_eq!(png_dimensions(&png), Some((0, 0)));
    }

    #[test]
    fn tail_empty_when_zero_lines_requested() {
        assert_eq!(tail("a\nb\nc", 0), "");
    }

    #[test]
    fn tail_returns_the_last_lines() {
        assert_eq!(tail("a\nb\nc\nd", 2), "c\nd");
    }

    #[test]
    fn tail_whole_input_when_asked_for_more_lines() {
        assert_eq!(tail("a\nb", 10), "a\nb");
    }

    #[test]
    fn tail_empty_input_is_empty() {
        assert_eq!(tail("", 5), "");
    }

    #[test]
    fn tail_drops_a_trailing_newline() {
        assert_eq!(tail("a\nb\n", 2), "a\nb");
        assert_eq!(tail("a\nb\n", 1), "b");
    }

    #[test]
    fn sha256_hex_empty_input() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn sha256_hex_abc_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn parse_progress_handles_empty_and_whitespace() {
        assert_eq!(parse_progress(""), [] as [ProgressEvent; 0]);
        let event = ProgressEvent {
            stage: "rig".to_owned(),
            event: "done".to_owned(),
        };
        assert_eq!(
            parse_progress("  HONKBOX_PROGRESS={\"stage\":\"rig\",\"event\":\"done\"}\n"),
            vec![event]
        );
    }
}
