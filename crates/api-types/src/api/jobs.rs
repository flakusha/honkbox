//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Deserialize, DeterminismProfile, NsfwAnnotation, Serialize, TS, ToSchema};

/// One artifact emitted by a job, as reported by both `job_result` frames
/// and the live `GET /v1/jobs` snapshot. The five fields are the selection
/// metadata a consumer needs when a frame was dropped: identity, producer
/// name/kind, emission order and the single preferred artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct JobArtifactRef {
    /// Content-addressed artifact id (same value as `JobEvent::artifact_id`).
    pub artifact_id: String,
    /// Artifact name from the producer's own record (`final_00.png` for an
    /// image, the bundle file name for a Blender artifact).
    pub name: String,
    /// Artifact kind from the producer's own record (`image`, `model`,
    /// `map`, `preview`). This is NOT the job modality (`JobInfo::kind`).
    pub kind: String,
    /// Zero-based artifact position in emission order.
    pub index: u32,
    /// `true` for the one artifact a consumer should prefer; at most one
    /// entry of a job carries it.
    pub primary: bool,
}

/// One in-flight GPU job of `GET /v1/jobs` (NEW-3). Entries appear when a
/// GPU route admits a request and vanish when the request ends — this is a
/// liveness view, not history.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct JobInfo {
    /// Registry id (`job_<ulid>`); pass to `POST /v1/jobs/{id}/cancel`.
    /// Also stamped as the `X-Job-Id` response header of the owning request
    /// (on SSE routes it precedes the stream body).
    pub id: String,
    /// Modality: `chat`, `embeddings`, `images`, `transcribe`,
    /// `synthesize`, `translations`, or `image_ops`.
    pub kind: String,
    /// Model slug the job runs against, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Registration time, Unix milliseconds.
    pub started_at_ms: u64,
    /// Whether the job checks its cancel token between work units:
    /// `true` = a cancel stops it at the next checkpoint (multi-image
    /// generations between images, streaming chat at the next token);
    /// `false` = the single blocking FFI call cannot be interrupted and
    /// runs to completion (engine-level cancellation needs a per-backend
    /// spike, per the design record).
    pub interruptible: bool,
    /// Artifacts emitted so far by this live job, in emission order (bounded
    /// to 64). Absent until the first `job_result`; a dropped frame can be
    /// reconciled from this snapshot without a second request. The snapshot
    /// disappears with the live entry — this is not history or replay.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifacts: Option<Vec<JobArtifactRef>>,
    /// Coarse lifecycle phase at snapshot time (additive). `running` and
    /// `cancel_requested` are derived from the cancel token at snapshot
    /// time; a marked token is a request, never proof of an early stop.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    /// Whether a cancel token was marked at snapshot time (additive).
    /// Independent of `interruptible` and of whether work stopped early.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cancelled_token: Option<bool>,
    /// GPU device id picked by the residency ledger for this job (e.g. `"gpu:0"`),
    /// absent for CPU-only jobs that hold no GPU slot (additive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
}

/// `GET /v1/jobs` response: OpenAI-style list envelope over in-flight GPU
/// jobs, oldest first.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct JobList {
    /// Always `"list"`.
    pub object: String,
    /// The in-flight jobs.
    pub data: Vec<JobInfo>,
}

/// One finished generation bundle, read from its on-disk sidecar.
/// `id` is the bundle ULID directory name, not the live `job_<ulid>`
/// registry id: finished jobs leave no live registry entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct GenerationRecord {
    /// Bundle ULID directory name (`<data_dir>/jobs/<id>`).
    pub id: String,
    /// Prompt actually used for this bundle.
    pub prompt: String,
    /// RNG seed actually used.
    pub seed: u64,
    /// Registry slug of the checkpoint actually used.
    pub model_slug: String,
    /// Verified weights digest; absent when the source published none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_sha256: Option<String>,
    /// Vendored engine identity; absent for in-process backends.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    /// Canonical input hash from the bundle sidecar.
    pub inputs_sha256: String,
    /// Reproducibility profile recorded for the bundle (`seeded`, `contract`,
    /// etc.). Absent on historical sidecars written before this field landed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub determinism_profile: Option<DeterminismProfile>,
    /// Bounded alt-text description from the additive `caption.json` sidecar
    /// (`POST /v1/images/caption`). Absent on bundles without a caption and
    /// on historical records.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// `GET /v1/jobs/records` page of persisted generation records.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct GenerationRecordList {
    /// Always `"list"`.
    pub object: String,
    /// Records in this page, newest bundle first.
    pub data: Vec<GenerationRecord>,
    /// Whether more records follow this page.
    pub has_more: bool,
}

/// `POST /v1/jobs/{id}/cancel` response (NEW-3). `cancelled` is `true`
/// when a cancel was requested for a found id — the cooperative-stop token
/// was marked — and is never `false` for a found id; an unknown id
/// (finished or never registered) is a plain-text 404. Whether the work can
/// actually stop early is a SEPARATE fact: `interruptible` is reported per
/// job by [`JobInfo`] (`GET /v1/jobs`) and by the `job_cancelled`
/// [`JobEvent`] (`GET /v1/events`), not by this response.
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct JobCancelResult {
    /// `true` = a cancel was requested and the token was marked (every
    /// found id); `false` is never returned here — an unknown id is a 404.
    /// Does NOT say whether the job can stop early; read `interruptible`
    /// from [`JobInfo`] or the `job_cancelled` [`JobEvent`].
    pub cancelled: bool,
}

/// Which lifecycle transition a [`JobEvent`] carries (`GET /v1/events`
/// SSE frames; the wire labels double as the SSE `event:` line).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, TS, ToSchema)]
pub enum JobEventType {
    /// The job entered the registry (route admitted the request).
    #[serde(rename = "job_registered")]
    Registered,
    /// A cancel was REQUESTED for the job (`POST /v1/jobs/{id}/cancel` or
    /// `DELETE /v1/jobs/{id}`). Not a completion event: whether the job
    /// actually stops is the `interruptible` contract.
    #[serde(rename = "job_cancelled")]
    Cancelled,
    /// The job left the registry (its request ended, any outcome).
    #[serde(rename = "job_finished")]
    Finished,
    /// Incremental work update: `step`/`total_steps` (and `pct` when the
    /// total is known) say how much has run. Not a lifecycle transition.
    #[serde(rename = "job_progress")]
    Progress,
    /// A produced artifact became available: `artifact_id`, `sha256`, and
    /// `size_bytes` identify it. A job may emit several; not a completion
    /// signal.
    #[serde(rename = "job_result")]
    Result,
}

impl JobEventType {
    /// SSE `event:` line label (mirrored in the JSON `event` field).
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Registered => "job_registered",
            Self::Cancelled => "job_cancelled",
            Self::Finished => "job_finished",
            Self::Progress => "job_progress",
            Self::Result => "job_result",
        }
    }
}

/// One job lifecycle event streamed by `GET /v1/events`. The registry is a
/// liveness view, so events are transitional — but every event carries a
/// monotonic `seq`, and reconnecting with `?since=` / `Last-Event-ID`
/// replays the events after the client cursor (`GET /v1/jobs` stays the
/// current-state snapshot for clients with no cursor).
#[derive(Debug, Clone, Serialize, TS, ToSchema)]
pub struct JobEvent {
    /// Monotonic per-process sequence number, stamped once at central emit.
    /// Reconnect cursors (`?since=`, `Last-Event-ID`) replay events with a
    /// greater `seq`; it also rides as the SSE `id:` line.
    #[serde(default)]
    pub seq: u64,
    /// Lifecycle transition (also carried as the SSE `event:` line so
    /// JSON-only consumers do not need the envelope).
    pub event: JobEventType,
    /// Registry id (`job_<ulid>`); matches `GET /v1/jobs` and `X-Job-Id`.
    pub id: String,
    /// Modality label (`chat`, `embeddings`, `images`, `transcribe`,
    /// `synthesize`, `translations`, `image_ops`, `blender`, `openscad`,
    /// `ocr`, `comfy_workflow`, `command`, `video`, `location_panorama`).
    pub kind: String,
    /// Model slug the job runs against, when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Registration time, Unix milliseconds (same value `GET /v1/jobs`
    /// reports for the live entry).
    pub started_at_ms: u64,
    /// Whether the job checks its cancel token between work units (same
    /// contract as [`JobInfo::interruptible`]).
    pub interruptible: bool,
    /// Whether a cancel had been requested for the job at the event's
    /// point in time: always `true` on `job_cancelled`, `false` on
    /// `job_registered`, and on `job_finished` `true` means the token was
    /// marked before the job ended — for a non-interruptible job that
    /// still means the work ran to completion.
    pub cancelled: bool,
    /// Work units completed so far (`job_progress` only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub step: Option<u32>,
    /// Total work units (`job_progress` only); 0 when the total is unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_steps: Option<u32>,
    /// Percent complete, `0..=100` (`job_progress` only; `None` when
    /// `total_steps` is 0, i.e. no percentage can be computed).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pct: Option<f64>,
    /// Content-addressed artifact id (`job_result` only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_id: Option<String>,
    /// Sha256 hex digest of the artifact bytes (`job_result` only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Artifact byte length (`job_result` only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// Artifact name from the producer's own record (`job_result` only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_name: Option<String>,
    /// Artifact kind from the producer's own record (`job_result` only).
    /// NOT the job modality already carried by `kind`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_kind: Option<String>,
    /// Zero-based artifact position in emission order (`job_result` only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_index: Option<u32>,
    /// `Some(true)` marks the one preferred artifact of a job (`job_result`
    /// only); `None` on older frames and on annotation re-emits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_primary: Option<bool>,
    /// NSFW annotations attached to the job's output, when a classifier
    /// ran. Absent when no annotation was produced.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub annotations: Option<Vec<NsfwAnnotation>>,
    /// Zero-based stage index within a multi-stage command job (additive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_index: Option<u32>,
    /// Stable step id of the active stage within a command job (additive).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_id: Option<String>,
}
