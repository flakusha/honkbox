//! The camera-path preset contract and its validator
//! (`TASK-camera-path-schema`).
//!
//! The CONTRACT is owned by loop-lore (the `Path3D` gizmo / keyframe-list UI
//! authors the preset); honkbox only VALIDATES it, the way the model gate
//! validates an export: a magic + version check first, then the structural
//! field checks, and a NAMED rejection per offending field.
//!
//! # The contract (version 1)
//!
//! ```json
//! {
//!   "magic": "honkbox.camera-path",
//!   "version": 1,
//!   "fps": 30,
//!   "keyframes": [
//!     { "time": 0.0, "position": [0.0, 0.0, 0.0], "lookat": [0.0, 0.0, 1.0] },
//!     { "time": 2.5, "position": [1.0, 0.0, 0.0], "lookat": [0.0, 0.0, 1.0] }
//!   ]
//! }
//! ```
//!
//! - `magic` — exactly [`CAMERA_PATH_MAGIC`]; the JSON twin of the model
//!   gate's magic bytes.
//! - `version` — exactly [`CAMERA_PATH_VERSION`]; a newer authoring tool
//!   bumps the version instead of shipping fields this validator ignores.
//! - `fps` — the frame rate the timing is expressed in.
//! - `keyframes` — the path itself, in strictly increasing time order. Each
//!   keyframe names `time` (seconds), `position` and `lookat` (three
//!   coordinates each).
//!
//! Unknown fields are REJECTED, not ignored: a typo in a preset is a
//! malformed path, and silently dropping it would render a path the author
//! never wrote.
//!
//! # Timing is data, never invention
//!
//! Every keyframe carries its own time and the preset carries its frame
//! rate, so the frame count DERIVES from the contract
//! (`floor(duration * fps) + 1`). honkbox never invents timing: a keyframe
//! without a time is a malformed path, not a zero-time keyframe.
//!
//! # Rejection codes (named)
//!
//! [`PathReject::code`] yields the stable wire codes:
//! `camera_path_malformed_json`, `camera_path_not_an_object`,
//! `camera_path_unknown_field`, `camera_path_missing_field`,
//! `camera_path_wrong_type`, `camera_path_bad_magic`,
//! `camera_path_unsupported_version`, `camera_path_bad_fps`,
//! `camera_path_empty`, `camera_path_too_many_keyframes`,
//! `camera_path_non_finite`, `camera_path_out_of_bounds`,
//! `camera_path_negative_time`, `camera_path_non_monotonic_time`. Every
//! detail names the field.
//!
//! # Wiring point (no route consumes the gate yet)
//!
//! The camera-path job that runs the preset through vkgs is not landed, so
//! nothing in the binary calls this validator yet; it is the contract seam
//! that job (and loop-lore's authoring UI) will use.

#![allow(dead_code)]

#[path = "camera_path/contract.rs"]
mod contract;

// The gate has no in-crate consumer yet; the paths stay public to the
// crate so the export wiring point can name them.
#[allow(unused_imports)]
pub(crate) use contract::{Keyframe, PathReject};

use sha2::{Digest, Sha256};
use std::fmt::Write as _;

/// The magic string every camera-path preset carries.
pub(crate) const CAMERA_PATH_MAGIC: &str = "honkbox.camera-path";

/// The contract version this validator understands.
pub(crate) const CAMERA_PATH_VERSION: u64 = 1;

/// Version of THIS validator, recorded in every sidecar so a consumer can
/// tell which structural contract produced a verdict.
pub(crate) const VALIDATOR_VERSION: &str = "camera-path/1";

/// Sidecar suffix: the validation record lands as
/// `<preset>.validation.json` next to the preset.
pub(crate) const SIDECAR_SUFFIX: &str = ".validation.json";

/// A validated camera path: the parsed contract plus its provenance.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ValidatedPath {
    /// The declared frame rate (frames per second).
    pub fps: f64,
    /// The keyframes, in strictly increasing time order.
    pub keyframes: Vec<Keyframe>,
    /// The path duration in seconds (`last.time - first.time`).
    pub duration_seconds: f64,
    /// The frame count the timing derives: `floor(duration * fps) + 1`.
    pub total_frames: u64,
    /// Lowercase-hex SHA-256 of the preset bytes as they arrived.
    pub sha256: String,
    /// Lowercase-hex SHA-256 of the canonical projection (see
    /// [`canonical_bytes`]).
    pub canonical_sha256: String,
}

/// Validate camera-path preset bytes.
///
/// The bytes are the preset JSON; the verdict is a [`ValidatedPath`] with
/// its provenance digests, or a NAMED [`PathReject`] naming the field that
/// is wrong.
pub(crate) fn validate_camera_path(bytes: &[u8]) -> Result<ValidatedPath, PathReject> {
    let (fps, keyframes) = contract::parse(bytes)?;
    let first = keyframes.first().map_or(0.0, |frame| frame.time_seconds);
    let last = keyframes.last().map_or(0.0, |frame| frame.time_seconds);
    let duration_seconds = last - first;
    // Bounded by construction: the parser caps the time at MAX_TIME_SECONDS
    // and the frame rate at MAX_FPS, so the product fits a u64.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let total_frames = (duration_seconds * fps).floor() as u64 + 1;
    let canonical = canonical_bytes(fps, &keyframes);
    Ok(ValidatedPath {
        fps,
        keyframes,
        duration_seconds,
        total_frames,
        sha256: sha256_hex(bytes),
        canonical_sha256: sha256_hex(&canonical),
    })
}

/// The sidecar JSON for a validated camera path, written as
/// `<preset>.validation.json` beside the preset (the `downloads.rs`
/// sidecar-suffix convention, the `jobs.rs` JSON shape).
pub(crate) fn sidecar_json(path: &ValidatedPath) -> serde_json::Value {
    serde_json::json!({
        "format": "camera-path",
        "format_version": CAMERA_PATH_VERSION,
        "validator_version": VALIDATOR_VERSION,
        "sha256": path.sha256,
        "canonical_sha256": path.canonical_sha256,
        "keyframe_count": path.keyframes.len(),
        "fps": path.fps,
        "duration_seconds": path.duration_seconds,
        "total_frames": path.total_frames,
    })
}

/// The canonical projection of a validated path: the numbers at a fixed
/// precision, in contract order.
///
/// Two presets that differ only in float noise or JSON formatting produce
/// the same canonical digest — the projection is what a sidecar records,
/// not the raw bytes.
fn canonical_bytes(fps: f64, keyframes: &[Keyframe]) -> Vec<u8> {
    let mut out = String::with_capacity(64 + keyframes.len() * 96);
    let _ = writeln!(out, "camera-path/1 fps={:.6}", fold(fps));
    for frame in keyframes {
        let _ = writeln!(
            out,
            "{:.6}|{:.6},{:.6},{:.6}|{:.6},{:.6},{:.6}",
            fold(frame.time_seconds),
            fold(frame.position[0]),
            fold(frame.position[1]),
            fold(frame.position[2]),
            fold(frame.lookat[0]),
            fold(frame.lookat[1]),
            fold(frame.lookat[2]),
        );
    }
    out.into_bytes()
}

/// Fold `-0.0` into `0.0` so the canonical projection of a coordinate does
/// not depend on the sign of zero.
fn fold(value: f64) -> f64 {
    value + 0.0
}

/// Lowercase-hex SHA-256 — the established per-module digest form
/// (svg.rs/ora.rs/determinism.rs all carry the same five lines so each
/// module stays standalone under `#[path]` includes).
fn sha256_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        let _ = write!(out, "{byte:02x}");
    }
    out
}
