#![allow(dead_code)]
//! Caption / alt-text sidecar for generated image bundles (`TASK-caption-alt-text-sidecar`).
//!
//! Provides a stub-able [`Captioner`] trait (reusable over the VLM/OCR seam without
//! adding dependencies or network access), bounds the resulting `description` to
//! [`MAX_DESCRIPTION_CHARS`], and writes an additive `caption.json` sidecar into a
//! job bundle directory via atomic `.part` + fsync + rename.

use std::fmt::{self, Write as _};
use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

/// Sidecar filename inside a job bundle directory.
pub const CAPTION_SIDECAR_NAME: &str = "caption.json";
/// Schema version recorded in every alt-text sidecar.
pub const CAPTION_SCHEMA_VERSION: u32 = 1;
/// Maximum character length for a persisted alt-text description.
pub const MAX_DESCRIPTION_CHARS: usize = 512;

/// Errors returned by caption generation or sidecar persistence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CaptionError {
    /// Input image bytes were empty.
    EmptyImage,
    /// Captioner produced an empty/whitespace-only description.
    EmptyDescription,
    /// Backend inference failed.
    Backend(String),
    /// Filesystem persistence failed.
    Io(String),
}

impl fmt::Display for CaptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyImage => write!(f, "cannot caption empty image bytes"),
            Self::EmptyDescription => write!(f, "captioner returned an empty description"),
            Self::Backend(msg) => write!(f, "caption backend error: {msg}"),
            Self::Io(msg) => write!(f, "caption sidecar I/O error: {msg}"),
        }
    }
}

impl std::error::Error for CaptionError {}

/// Request to describe an image independently of image tagging.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptionRequest<'a> {
    pub image_bytes: &'a [u8],
    pub prompt_hint: Option<&'a str>,
}

/// Trait seam for image captioners (VLM/OCR-backed or deterministic stub).
pub trait Captioner: Send + Sync {
    /// Stable backend identifier recorded in the sidecar.
    fn backend_id(&self) -> &'static str;

    /// Produce a human-readable alt-text description for `req.image_bytes`.
    ///
    /// # Errors
    /// Returns [`CaptionError`] on invalid input or backend failure.
    fn describe(&self, req: &CaptionRequest<'_>) -> Result<String, CaptionError>;
}

/// Deterministic offline stub captioner for tests and feature-off builds.
#[derive(Debug, Default, Clone, Copy)]
pub struct StubCaptioner;

impl Captioner for StubCaptioner {
    fn backend_id(&self) -> &'static str {
        "stub-captioner"
    }

    fn describe(&self, req: &CaptionRequest<'_>) -> Result<String, CaptionError> {
        if req.image_bytes.is_empty() {
            return Err(CaptionError::EmptyImage);
        }
        let digest = sha256_hex(req.image_bytes);
        let short = &digest[..12];
        let text = match req.prompt_hint.map(str::trim).filter(|s| !s.is_empty()) {
            Some(hint) => format!(
                "Generated image ({}, {} bytes): {hint}",
                short,
                req.image_bytes.len()
            ),
            None => format!(
                "Generated image ({}, {} bytes)",
                short,
                req.image_bytes.len()
            ),
        };
        Ok(text)
    }
}

/// Additive alt-text sidecar persisted alongside a job bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptionSidecar {
    pub schema_version: u32,
    pub description: String,
    pub backend_id: String,
    pub truncated: bool,
    pub image_sha256: String,
}

/// Normalize whitespace and bound `raw` to [`MAX_DESCRIPTION_CHARS`].
///
/// Returns `(bounded_description, was_truncated)`.
///
/// # Errors
/// Returns [`CaptionError::EmptyDescription`] if the normalized string is empty.
pub fn bound_description(raw: &str) -> Result<(String, bool), CaptionError> {
    let normalized: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if normalized.is_empty() {
        return Err(CaptionError::EmptyDescription);
    }
    let char_count = normalized.chars().count();
    if char_count <= MAX_DESCRIPTION_CHARS {
        return Ok((normalized, false));
    }
    let truncated: String = normalized.chars().take(MAX_DESCRIPTION_CHARS).collect();
    Ok((truncated, true))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

/// Run `captioner` over `req`, bound the description, and atomically write
/// `caption.json` inside `bundle_dir` (`.part` + fsync + rename).
///
/// # Errors
/// Returns [`CaptionError`] if the image is empty, captioning fails, or persistence fails.
pub fn write_caption_sidecar(
    bundle_dir: &Path,
    captioner: &dyn Captioner,
    req: &CaptionRequest<'_>,
) -> Result<(PathBuf, CaptionSidecar), CaptionError> {
    if req.image_bytes.is_empty() {
        return Err(CaptionError::EmptyImage);
    }
    let raw = captioner.describe(req)?;
    let (description, truncated) = bound_description(&raw)?;
    let sidecar = CaptionSidecar {
        schema_version: CAPTION_SCHEMA_VERSION,
        description,
        backend_id: captioner.backend_id().to_owned(),
        truncated,
        image_sha256: sha256_hex(req.image_bytes),
    };
    fs::create_dir_all(bundle_dir).map_err(|e| CaptionError::Io(e.to_string()))?;
    let target = bundle_dir.join(CAPTION_SIDECAR_NAME);
    let part = bundle_dir.join(format!("{CAPTION_SIDECAR_NAME}.part"));
    let payload = serde_json::to_vec_pretty(&sidecar)
        .map_err(|e| CaptionError::Io(format!("serialize caption sidecar: {e}")))?;
    let mut file = File::create(&part).map_err(|e| CaptionError::Io(e.to_string()))?;
    file.write_all(&payload)
        .map_err(|e| CaptionError::Io(e.to_string()))?;
    file.sync_all()
        .map_err(|e| CaptionError::Io(e.to_string()))?;
    drop(file);
    fs::rename(&part, &target).map_err(|e| CaptionError::Io(e.to_string()))?;
    Ok((target, sidecar))
}

/// Read an optional additive `caption.json` sidecar from `bundle_dir`.
///
/// Missing or unreadable sidecars return `None` so existing bundle consumers
/// remain unaffected.
#[must_use]
pub fn read_caption_sidecar(bundle_dir: &Path) -> Option<CaptionSidecar> {
    let bytes = fs::read(bundle_dir.join(CAPTION_SIDECAR_NAME)).ok()?;
    serde_json::from_slice(&bytes).ok()
}
