//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Deserialize, ImageOpCommand, Serialize, TS, ToSchema};

/// One stage input of a linear command plan: a data URI, a promoted artifact
/// id, or `stage:N` — the committed output artifact of an earlier stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum CommandInput {
    /// Inline `data:image/…;base64,…` payload (the same admission gate as
    /// `POST /v1/image-ops`).
    DataUri(String),
    /// A promoted content-addressed artifact id from a prior run.
    ArtifactId {
        /// Content-addressed artifact id from a prior run.
        artifact_id: String,
    },
    /// The committed output artifact of an earlier stage index.
    Stage {
        /// Zero-based index of the upstream stage.
        stage: u32,
    },
}

/// One stage of a linear command plan. `block`/`version` resolve in the
/// server-owned command-block catalog; `op` is the bounded image op applied
/// to exactly one `inputs` entry in this slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CommandStage {
    /// Registered block id (for example `image.resize`).
    pub block: String,
    /// Exact catalog version — no implicit "latest" resolution.
    pub version: String,
    /// The op plus its params (see [`ImageOpCommand`]).
    pub op: ImageOpCommand,
    /// Exactly one input; later stages reference an earlier stage's output.
    pub inputs: Vec<CommandInput>,
}

/// `POST /v1/commands` request. The `Idempotency-Key` header, when present,
/// overrides `request_id` as the dedupe key; neither reaches the command hash.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CommandRequest {
    /// Caller-chosen idempotency key, `1..=128` characters.
    pub request_id: String,
    /// Two-stage linear plan, in execution order.
    pub stages: Vec<CommandStage>,
    /// Free-form caller identity recorded in the durable claim, never read.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client: Option<String>,
}

/// One stage's committed output identity in a command response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
pub struct CommandStageResult {
    /// Zero-based stage index.
    pub stage: u32,
    /// Block id executed by this stage.
    pub block: String,
    /// Exact catalog version executed.
    pub version: String,
    /// Content-addressed artifact id of the committed output.
    pub artifact_id: String,
    /// SHA-256 hex digest of the committed bytes.
    pub sha256: String,
    /// Committed output size in bytes.
    pub size_bytes: u64,
}

/// `POST /v1/commands` response, persisted next to the claim and updated last
/// when the job settles. Replays return the same shape byte-for-byte.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
pub struct CommandResponse {
    /// Completion/acceptance time, Unix seconds.
    pub created: u64,
    /// Registry job id (`job_<ulid>`); matches `X-Job-Id` and `/v1/jobs`.
    pub job_id: String,
    /// Effective idempotency key, verbatim.
    pub request_id: String,
    /// Canonical hash of the original command plan.
    pub command_sha256: String,
    /// Hash of the resolved plan (identical to `command_sha256` this slice).
    pub plan_sha256: String,
    /// `accepted` until execution settles, then `completed` or `failed`.
    pub status: String,
    /// Per-stage committed artifacts; present once execution completes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stages: Option<Vec<CommandStageResult>>,
    /// Named failure message; present only when `status` is `failed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}
