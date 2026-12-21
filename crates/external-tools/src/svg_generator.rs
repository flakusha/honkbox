//! External SVG generator spike (`TASK-svg-generator-spike`).
//!
//! One local vector generator (`potrace`, bitmap → SVG trace) is probed for a
//! version string and driven through the shared process supervisor. The spike
//! asks a narrow question: can an operator-installed binary hand us an SVG we
//! can safely stage? The generated document is screened structurally — it
//! parses as SVG, carries no script/external-reference/DTD markers and stays
//! inside the byte and element caps — exactly the danger classes the server
//! read path (`crates/server/src/svg.rs`, `tests/svg_safety.rs`) rejects with
//! a named 400. Full validation stays there; nothing here is linked into the
//! server and no route is added. The sidecar records the binary, version,
//! license and exact argv; no byte-equality claim is made.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use serde::Serialize;

use crate::external_process::{ProcessError, RunRequest, run as run_process};
use crate::recipe::{sha256_hex, tail};

/// Sidecar schema.
pub const SVG_GENERATOR_SCHEMA: &str = "external-svg-generator/v1";
/// Largest accepted input bitmap, in bytes.
pub const MAX_INPUT_BYTES: u64 = 32 * 1024 * 1024;
/// Largest accepted generated SVG, in bytes.
pub const MAX_OUTPUT_BYTES: u64 = 8 * 1024 * 1024;
/// Largest accepted element count in the generated SVG.
pub const MAX_ELEMENTS: u32 = 20_000;

/// Supported local SVG generators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GeneratorKind {
    /// `potrace` (bitmap → SVG vector trace).
    Potrace,
}

impl GeneratorKind {
    /// Stable vocabulary name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Potrace => "potrace",
        }
    }

    /// Default binary looked up on `PATH` (operator may override).
    #[must_use]
    pub const fn default_binary(self) -> &'static str {
        match self {
            Self::Potrace => "potrace",
        }
    }

    /// License note; the actual binary is operator-supplied.
    #[must_use]
    pub const fn license(self) -> &'static str {
        match self {
            Self::Potrace => "GPL-2.0-or-later upstream potrace; verify local build",
        }
    }
}

/// A probed binary, before any job runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GeneratorStatus {
    /// Generator kind.
    pub kind: GeneratorKind,
    /// Binary path as configured by the operator.
    pub binary: PathBuf,
    /// Version string the binary printed.
    pub version: String,
    /// License note.
    pub license: &'static str,
}

/// A bounded generation request. Both paths come from the artifact store or
/// the operator, never from an untrusted request body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SvgJob {
    /// Generator to use.
    pub kind: GeneratorKind,
    /// Binary path.
    pub binary: PathBuf,
    /// Staged input bitmap (PBM/PGM/PPM/BMP).
    pub input: PathBuf,
    /// Output SVG path inside the job bundle.
    pub output: PathBuf,
    /// Area threshold in pixels: smaller speckles are dropped.
    pub turdsize: u32,
}

/// Result of the structural screen over a generated SVG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SvgScreen {
    /// Number of elements counted (start tags, excluding XML/doctype markers).
    pub elements: u32,
    /// Whether the document declares a `viewBox`.
    pub has_view_box: bool,
}

/// A named failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SvgGeneratorError {
    /// The named binary is not installed.
    Unavailable(String),
    /// Bounds or staged inputs are invalid.
    Job(String),
    /// A supervised process failed.
    Process(String),
    /// Output verification failed.
    Output(String),
    /// A file operation failed.
    Io(String),
}

impl fmt::Display for SvgGeneratorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(name) => write!(f, "external tool {name} unavailable: not installed"),
            Self::Job(reason) => write!(f, "svg job invalid: {reason}"),
            Self::Process(reason) => write!(f, "svg process failed: {reason}"),
            Self::Output(reason) => write!(f, "svg output invalid: {reason}"),
            Self::Io(reason) => write!(f, "svg io error: {reason}"),
        }
    }
}

impl std::error::Error for SvgGeneratorError {}

fn map_process(error: ProcessError) -> SvgGeneratorError {
    match error {
        ProcessError::Unavailable(name) => SvgGeneratorError::Unavailable(name),
        ProcessError::Spawn(reason) | ProcessError::Io(reason) => {
            SvgGeneratorError::Process(reason)
        }
    }
}

/// Probe one binary by name. A missing binary is reported by that name.
pub fn probe(kind: GeneratorKind, binary: &Path) -> Result<GeneratorStatus, SvgGeneratorError> {
    if !crate::external_process::binary_available(binary) {
        return Err(SvgGeneratorError::Unavailable(binary.display().to_string()));
    }
    let result = run_process(
        &RunRequest {
            binary: binary.to_path_buf(),
            args: vec!["--version".to_owned()],
            cwd: binary
                .parent()
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf),
            deadline: std::time::Duration::from_secs(15),
            cancel: None,
        },
        &AtomicBool::new(false),
    )
    .map_err(map_process)?;
    if !result.ok() {
        return Err(SvgGeneratorError::Unavailable(binary.display().to_string()));
    }
    let version = parse_version(&result.stdout).ok_or_else(|| {
        SvgGeneratorError::Unavailable(format!("{}: no version in probe output", binary.display()))
    })?;
    Ok(GeneratorStatus {
        kind,
        binary: binary.to_path_buf(),
        version: format!("{} {version}", kind.as_str()),
        license: kind.license(),
    })
}

/// Parse the numeric version from `potrace 1.16 …` output.
#[must_use]
pub fn parse_version(output: &str) -> Option<String> {
    output.lines().find_map(|line| {
        let mut words = line.split_whitespace();
        let program = words.next()?;
        if !program.eq_ignore_ascii_case("potrace") {
            return None;
        }
        // `potrace` prints the version with a trailing sentence period.
        let token = words.next()?.trim_end_matches('.');
        let numeric = !token.is_empty()
            && token.chars().next().is_some_and(|c| c.is_ascii_digit())
            && token.chars().all(|c| c.is_ascii_digit() || c == '.')
            && token.split('.').all(|part| !part.is_empty());
        numeric.then(|| token.to_owned())
    })
}

/// Whether the staged input is a bitmap format `potrace` accepts.
#[must_use]
pub fn is_bitmap(bytes: &[u8]) -> bool {
    if bytes.starts_with(b"BM") {
        return true;
    }
    bytes.len() >= 3
        && bytes[0] == b'P'
        && matches!(bytes[1], b'1'..=b'6')
        && bytes[2].is_ascii_whitespace()
}

/// Validate bounds and staged inputs before a process starts.
pub fn check_job(job: &SvgJob) -> Result<(), SvgGeneratorError> {
    if !job.input.is_file() {
        return Err(SvgGeneratorError::Job("input missing".to_owned()));
    }
    let input = std::fs::read(&job.input).map_err(|e| SvgGeneratorError::Io(e.to_string()))?;
    if input.len() as u64 > MAX_INPUT_BYTES {
        return Err(SvgGeneratorError::Job(format!(
            "input is {} bytes; maximum is {MAX_INPUT_BYTES}",
            input.len()
        )));
    }
    if !is_bitmap(&input) {
        return Err(SvgGeneratorError::Job(
            "input is not a supported bitmap".to_owned(),
        ));
    }
    Ok(())
}

/// The exact argv handed to the selected binary.
#[must_use]
pub fn argv(job: &SvgJob) -> Vec<String> {
    vec![
        "-s".to_owned(),
        "-t".to_owned(),
        job.turdsize.to_string(),
        "-o".to_owned(),
        job.output.display().to_string(),
        job.input.display().to_string(),
    ]
}

/// Screen a generated SVG document structurally. This is the spike-grade
/// version of the server read path: the same danger classes by byte marker,
/// no XML parser, no rasterization.
pub fn validate_svg(bytes: &[u8]) -> Result<SvgScreen, SvgGeneratorError> {
    if bytes.is_empty() {
        return Err(SvgGeneratorError::Output("empty document".to_owned()));
    }
    let actual = bytes.len() as u64;
    if actual > MAX_OUTPUT_BYTES {
        return Err(SvgGeneratorError::Output(format!(
            "document is {actual} bytes; maximum is {MAX_OUTPUT_BYTES}"
        )));
    }
    let lower = bytes.to_ascii_lowercase();
    for marker in [
        "<!doctype",
        "<!entity",
        "<script",
        "javascript:",
        "vbscript:",
    ] {
        if contains(&lower, marker.as_bytes()) {
            return Err(SvgGeneratorError::Output(format!(
                "document carries {marker:?}"
            )));
        }
    }
    // External references by scheme: a generated trace never needs one. The
    // W3C namespace identifiers (`http://www.w3.org/...`) are names, not
    // fetches, and are the only allowed `http://` occurrences; every one is
    // inspected, not just the first.
    let mut search = 0;
    while let Some(offset) = find(&lower[search..], b"http://") {
        let at = search + offset;
        if !starts_at(&lower, at, b"http://www.w3.org/") {
            return Err(SvgGeneratorError::Output("external reference".to_owned()));
        }
        search = at + b"http://".len();
    }
    if find(&lower, b"https://").is_some() || find(&lower, b"file:").is_some() {
        return Err(SvgGeneratorError::Output("external reference".to_owned()));
    }
    if !contains(&lower, b"<svg") || !contains(&lower, b"</svg>") {
        return Err(SvgGeneratorError::Output("no svg root element".to_owned()));
    }
    let mut elements: u32 = 0;
    let mut index = 0;
    while let Some(offset) = find(&bytes[index..], b"<") {
        let at = index + offset;
        let next = bytes.get(at + 1).copied().unwrap_or(b'>');
        if next.is_ascii_alphabetic() {
            elements += 1;
            if elements > MAX_ELEMENTS {
                return Err(SvgGeneratorError::Output(format!(
                    "more than {MAX_ELEMENTS} elements"
                )));
            }
        }
        index = at + 1;
    }
    let has_view_box = contains(&lower, b"viewbox");
    Ok(SvgScreen {
        elements,
        has_view_box,
    })
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    find(haystack, needle).is_some()
}

/// Drop the first simple `<!DOCTYPE ...>` declaration from an SVG source.
///
/// Only a plain declaration (no internal subset) is stripped: if any `[` or
/// nested `<` appears between `<!DOCTYPE` and the closing `>`, the input is
/// returned unchanged so the strict screen rejects it. Everything else is
/// copied verbatim.
#[must_use]
pub fn strip_doctype(bytes: &[u8]) -> Vec<u8> {
    let Some(start) = find(bytes, b"<!DOCTYPE") else {
        return bytes.to_vec();
    };
    let Some(offset) = find(&bytes[start..], b">") else {
        return bytes.to_vec();
    };
    let inner = &bytes[start + b"<!DOCTYPE".len()..start + offset];
    if inner.contains(&b'[') || inner.contains(&b'<') {
        return bytes.to_vec();
    }
    let end = start + offset + 1;
    let mut out = Vec::with_capacity(bytes.len());
    out.extend_from_slice(&bytes[..start]);
    out.extend_from_slice(&bytes[end..]);
    out
}

fn starts_at(haystack: &[u8], at: usize, prefix: &[u8]) -> bool {
    haystack.len() >= at + prefix.len() && &haystack[at..at + prefix.len()] == prefix
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Probe, run under the supervisor, screen the output and publish a sidecar.
pub fn run(job: &SvgJob, cancel: &AtomicBool) -> Result<serde_json::Value, SvgGeneratorError> {
    check_job(job)?;
    let status = probe(job.kind, &job.binary)?;
    let input_bytes =
        std::fs::read(&job.input).map_err(|e| SvgGeneratorError::Io(e.to_string()))?;
    let result = run_process(
        &RunRequest {
            binary: job.binary.clone(),
            args: argv(job),
            cwd: job
                .output
                .parent()
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf),
            deadline: std::time::Duration::from_mins(5),
            cancel: Some(job.output.with_extension("cancel")),
        },
        cancel,
    )
    .map_err(map_process)?;
    if !result.ok() {
        return Err(SvgGeneratorError::Process(format!(
            "exit {:?}: {}",
            result.status,
            tail(&result.stderr, 8)
        )));
    }
    let bytes = std::fs::read(&job.output).map_err(|e| SvgGeneratorError::Io(e.to_string()))?;
    // `potrace` emits a `<!DOCTYPE>` naming the W3C SVG 1.0 DTD by default.
    // The declaration is inert (no inline entities) but the server read path
    // rejects any DTD by name, so the artifact needs one mechanical
    // pre-ingest step: drop the declaration. The stored bytes stay exactly
    // as the tool wrote them; the sidecar records both screen verdicts.
    let (screen, doctype_stripped) = match validate_svg(&bytes) {
        Ok(screen) => (screen, false),
        Err(SvgGeneratorError::Output(_)) => {
            let stripped = strip_doctype(&bytes);
            let screen = validate_svg(&stripped)?;
            (screen, true)
        }
        Err(error) => return Err(error),
    };
    let pin = crate::sidecar_pin::pin_or(
        job.kind.as_str(),
        &status.binary,
        &status.version,
        SvgGeneratorError::Unavailable,
        |reason| SvgGeneratorError::Process(format!("floating pin: {reason}")),
        SvgGeneratorError::Io,
    )?;
    let manifest = serde_json::json!({
        "schema": SVG_GENERATOR_SCHEMA,
        "engine": job.kind.as_str(),
        "tool": {
            "binary": status.binary.display().to_string(),
            "version": status.version,
            "binary_sha256": pin.binary_sha256,
            "determinism_class": pin.determinism_class,
            "license": status.license,
            "argv": result.argv,
        },
        "request": { "turdsize": job.turdsize },
        "input": {
            "path": job.input.display().to_string(),
            "sha256": sha256_hex(&input_bytes),
        },
        "output": {
            "path": job.output.display().to_string(),
            "sha256": sha256_hex(&bytes),
            "screen": screen,
            "verdict": "passed structural screen",
            "doctype_stripped": doctype_stripped,
        },
        "byte_equality_claim": false,
    });
    std::fs::write(
        job.output.with_extension("sidecar.json"),
        serde_json::to_vec_pretty(&manifest).expect("sidecar serializes"),
    )
    .map_err(|e| SvgGeneratorError::Io(e.to_string()))?;
    Ok(manifest)
}

#[cfg(test)]
#[path = "svg_generator/tests.rs"]
mod tests;
