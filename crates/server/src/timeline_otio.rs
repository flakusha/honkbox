//! Deterministic OTIO sidecar for frame-sequence job bundles
//! (TASK-otio-sidecar).
//!
//! A frame-sequence job bundle carries `timeline.otio` next to its media: the
//! clip order, relative artifact paths, frame rate and per-clip frame ranges
//! as plain OTIO JSON. The sidecar is pure interchange metadata — no media
//! bytes, no absolute paths, no wall-clock timestamps, no host-specific
//! metadata — so identical bundles produce byte-identical sidecars and a
//! third-party OTIO reader can determine clip order and duration without
//! reading any other file.
//!
//! The emitter takes validated inputs and returns the file bytes (ending in
//! one `\n`); the emitter lives under `jobs` and is emitted by the
//! frame-sequence bundle writer in `jobs/video_frames.rs` alongside
//! `timeline.json` (see `FEAT-video-i2v-frames`). Key order is the construction order below and the only floats are the
//! caller-supplied `fps`, so the same timeline always serializes to the same
//! bytes.

use std::fmt;

/// One clip in the timeline: a relative media path plus its frame range.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OtioClip {
    /// Clip name (never empty; recorded verbatim, never a path).
    pub name: String,
    /// Media path RELATIVE to the bundle root (e.g. `frames/frame_00001.png`).
    pub media_path: String,
    /// First frame number of this clip's source range.
    pub start_frame: u64,
    /// Frame count of this clip's source range (`>= 1`).
    pub frame_count: u64,
}

/// A frame-sequence timeline: ordered clips at one frame rate.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct OtioTimeline {
    /// Timeline name (never empty).
    pub name: String,
    /// Frames per second (finite, `> 0`).
    pub fps: f64,
    /// Clips in play order (`>= 1`).
    pub clips: Vec<OtioClip>,
}

/// Everything that can reject a timeline before any bytes are emitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum OtioError {
    /// The timeline has no name or no clips.
    EmptyTimeline,
    /// A clip has no name.
    EmptyClipName {
        /// Zero-based clip index.
        index: usize,
    },
    /// A clip has an empty media path.
    EmptyPath {
        /// Zero-based clip index.
        index: usize,
    },
    /// A clip path escapes the bundle root (absolute, `..`, or backslash).
    NonRelativePath {
        /// Zero-based clip index.
        index: usize,
        /// The offending path.
        path: String,
    },
    /// The frame rate is not a usable rate.
    InvalidFps,
    /// A clip has a zero frame count.
    EmptyFrames {
        /// Zero-based clip index.
        index: usize,
    },
}

impl fmt::Display for OtioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OtioError::EmptyTimeline => write!(f, "the timeline needs a name and a clip"),
            OtioError::EmptyClipName { index } => write!(f, "clip {index} has no name"),
            OtioError::EmptyPath { index } => write!(f, "clip {index} has no media path"),
            OtioError::NonRelativePath { index, path } => {
                write!(f, "clip {index} path is not bundle-relative: {path}")
            }
            OtioError::InvalidFps => write!(f, "the frame rate must be finite and positive"),
            OtioError::EmptyFrames { index } => write!(f, "clip {index} has no frames"),
        }
    }
}

impl std::error::Error for OtioError {}

/// Whether a media path stays inside the bundle: non-empty, relative, no
/// parent escape, no Windows separator (bundle paths are `/`-joined).
fn is_bundle_relative(path: &str) -> bool {
    if path.is_empty() || path.starts_with('/') || path.contains('\\') {
        return false;
    }
    !path.split('/').any(|segment| segment == "..")
}

/// Emit the `timeline.otio` bytes for a validated timeline.
///
/// # Errors
///
/// Returns [`OtioError`] when the timeline is unnamed or clipless, the frame
/// rate is unusable, or a clip carries an empty name, an empty frame count,
/// or a non-bundle-relative path.
pub(crate) fn timeline_otio_json(timeline: &OtioTimeline) -> Result<String, OtioError> {
    if timeline.name.is_empty() || timeline.clips.is_empty() {
        return Err(OtioError::EmptyTimeline);
    }
    if !timeline.fps.is_finite() || timeline.fps <= 0.0 {
        return Err(OtioError::InvalidFps);
    }
    for (index, clip) in timeline.clips.iter().enumerate() {
        if clip.name.is_empty() {
            return Err(OtioError::EmptyClipName { index });
        }
        if clip.media_path.is_empty() {
            return Err(OtioError::EmptyPath { index });
        }
        if !is_bundle_relative(&clip.media_path) {
            return Err(OtioError::NonRelativePath {
                index,
                path: clip.media_path.clone(),
            });
        }
        if clip.frame_count == 0 {
            return Err(OtioError::EmptyFrames { index });
        }
    }
    let rate = serde_json::json!(timeline.fps);
    let clips: Vec<serde_json::Value> = timeline
        .clips
        .iter()
        .map(|clip| {
            let range = |value: u64, duration: u64| {
                serde_json::json!({
                    "OTIO_SCHEMA": "TimeRange.1",
                    "start_time": {"OTIO_SCHEMA": "RationalTime.1", "rate": rate, "value": value},
                    "duration": {"OTIO_SCHEMA": "RationalTime.1", "rate": rate, "value": duration}
                })
            };
            serde_json::json!({
                "OTIO_SCHEMA": "Clip.1",
                "name": clip.name,
                "source_range": range(clip.start_frame, clip.frame_count),
                "media_reference": {
                    "OTIO_SCHEMA": "External.1",
                    "target_url": clip.media_path,
                    "available_range": range(0, clip.frame_count)
                }
            })
        })
        .collect();
    let document = serde_json::json!({
        "OTIO_SCHEMA": "Timeline.1",
        "name": timeline.name,
        "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "children": [{
                "OTIO_SCHEMA": "Track.1",
                "kind": "Video",
                "children": clips
            }]
        }
    });
    let mut out = serde_json::to_string(&document).expect("the timeline is JSON-shaped");
    out.push('\n');
    Ok(out)
}

/// The timeline for a frame-sequence bundle: one clip per committed frame, in
/// play order, at `fps` frames per second.
///
/// Media paths are the bundle-relative frame names the writer commits, so an
/// identical bundle always maps to an identical timeline (and thus identical
/// bytes).
#[must_use]
pub(crate) fn frame_sequence_timeline(fps: u32, frames: &[String]) -> OtioTimeline {
    OtioTimeline {
        name: "honkbox-frame-sequence".to_owned(),
        fps: f64::from(fps),
        clips: frames
            .iter()
            .enumerate()
            .map(|(index, frame)| OtioClip {
                name: format!("frame-{index:02}"),
                media_path: frame.clone(),
                start_frame: index as u64,
                frame_count: 1,
            })
            .collect(),
    }
}
