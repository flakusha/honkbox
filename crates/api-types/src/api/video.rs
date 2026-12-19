//! Video image-to-frames DTOs (`POST /v1/jobs/video-frames`).
//!
//! One initiated job turns a generated job PNG (or a bounded data URI) into
//! a deterministic PNG frame sequence plus `timeline.json` / `timeline.otio`
//! in a job bundle. No muxer is involved yet: consumers inspect the frames
//! and sidecars directly.

use serde::{Deserialize, Serialize};
use ts_rs::TS;
use utoipa::ToSchema;

/// Init image source for one video frame-sequence job: either a bounded
/// inline data URI or a reference to a PNG artifact in an existing job
/// bundle under `<data_dir>/jobs/{bundle}/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum VideoFramesInitImage {
    /// `data:image/png;base64,…` (other image containers the server decodes
    /// are accepted too); bounded by the route's byte cap.
    DataUri(String),
    /// A prior job bundle's PNG artifact (see [`VideoFramesArtifactRef`]).
    Artifact(VideoFramesArtifactRef),
}

/// A generated job artifact PNG written by this server under
/// `<data_dir>/jobs/{bundle}/{name}`. The bundle id must be a 26-character
/// Crockford ULID and `name` a bounded top-level `.png` file name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct VideoFramesArtifactRef {
    /// Bundle id (ULID string) reported by a prior job response.
    pub bundle: String,
    /// Top-level PNG file name in that bundle (e.g. `"final_00.png"`).
    pub name: String,
}

/// `POST /v1/jobs/video-frames` request: an init image plus the bounded
/// frame-sequence parameters. `frames` is required and bounded by the
/// sd-core video contract (5..=97); `fps` defaults to 24 (1..=30); `width`
/// and `height` default to the decoded init image edges and, when given,
/// must match them (the init image is used as-is). `seed` defaults to 0.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct VideoFramesRequest {
    /// Init image: an artifact reference or a bounded data URI.
    pub init_image: VideoFramesInitImage,
    /// Prompt the init image was generated from (recorded verbatim in the
    /// sidecar; empty/whitespace or over 4000 bytes is a 400).
    pub prompt: String,
    /// Requested frame count (5..=97; outside is a 400, never clamped).
    pub frames: u32,
    /// Deterministic interpolation seed; omitted = 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Recorded frames per second (1..=30); omitted = 24.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fps: Option<u32>,
    /// Frame width in pixels; omitted = init image width. Must match the
    /// init image when provided (1..=1024).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    /// Frame height in pixels; omitted = init image height. Must match the
    /// init image when provided (1..=1024).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// Checkpoint slug that produced the init image, if known (recorded in
    /// the sidecar; bounded to 200 bytes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
}

/// `202` acceptance body (`POST /v1/jobs/video-frames`). The job id is also
/// sent as `X-Job-Id`; `frames` lists the deterministic frame file names the
/// bundle commits in order, and the sidecar names are `timeline.json` and
/// `timeline.otio`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct VideoFramesAccepted {
    /// Registry id of the accepted job.
    pub job_id: String,
    /// Fixed `"queued"` acceptance state.
    pub status: String,
    /// Frame width in pixels (decoded init image width).
    pub width: u32,
    /// Frame height in pixels (decoded init image height).
    pub height: u32,
    /// Recorded frames per second.
    pub fps: u32,
    /// Committed frame file names in generation order (`frame_00.png` …).
    pub frames: Vec<String>,
    /// Frame-parameter sidecar file name (`"timeline.json"`).
    pub timeline: String,
    /// OTIO interchange sidecar file name (`"timeline.otio"`).
    pub otio: String,
}
