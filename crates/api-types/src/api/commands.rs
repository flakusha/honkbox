//! DTOs split out of the crate root; re-exported there for a flat API.

use std::collections::BTreeMap;

use super::{
    BlockValue, CommandPlanRequest, CommandPlanScenario, Deserialize, ImageOpCommand, Serialize,
    TS, ToSchema,
};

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
/// server-owned command-block catalog (`image.generate`, `image.resize`,
/// `image.edit`). Parameters ride in typed `params` (or `op` for resize).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CommandStage {
    /// Optional stable step id (defaults to `stage_<index>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// Registered block id (for example `image.generate`, `image.resize`, `image.edit`).
    pub block: String,
    /// Exact catalog version — no implicit "latest" resolution.
    pub version: String,
    /// Optional canonical SHA-256 digest pin for the block descriptor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Bounded image op for `image.resize` stages (alternative to `params`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub op: Option<ImageOpCommand>,
    /// Closed typed block port values (prompt, size, width, height, seed, etc.).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, BlockValue>,
    /// Upstream artifact/stage inputs (empty for `image.generate`, one for resize/edit).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<CommandInput>,
}

/// `POST /v1/commands` request. The `Idempotency-Key` header, when present,
/// overrides `request_id` as the dedupe key; neither reaches the command hash.
/// Supply exactly one of `stages`, `scenario`, or `plan` (`honkbox.command.v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct CommandRequest {
    /// Caller-chosen idempotency key, `1..=128` characters (optional when
    /// `Idempotency-Key` header is supplied).
    #[serde(default)]
    pub request_id: String,
    /// Linear chain of stages in execution order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<CommandStage>,
    /// Registered scenario invocation (for example `image.refine@1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scenario: Option<CommandPlanScenario>,
    /// Typed scenario slot values (valid only when `scenario` is set).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, BlockValue>,
    /// Validated `honkbox.command.v1` linear command plan request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<CommandPlanRequest>,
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

/// Durable per-stage execution record written into `status.json` and
/// `manifest.json` (path-free).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct CommandStageRecord {
    /// Zero-based stage index in plan order.
    pub stage: u32,
    /// Origin step id.
    pub step_id: String,
    /// Block id executed by this stage.
    pub block: String,
    /// Exact catalog version executed.
    pub version: String,
    /// Canonical SHA-256 digest of the registered block descriptor.
    pub block_sha256: String,
    /// One-based execution attempt counter.
    pub attempt: u32,
    /// Terminal or current stage phase (`completed`, `failed`, `cancelled`, `skipped`).
    pub phase: String,
    /// Whether this stage honors cooperative cancellation.
    pub interruptible: bool,
    /// Honest cancel granularity (`mid_stage_cooperative` or `between_units`).
    pub cancel_boundary: String,
    /// Admission resource kind label (`sd` or `cpu`).
    pub resource_kind: String,
    /// Resource profile id from the block descriptor.
    pub resource_profile: String,
    /// Canonical digest of the resolved resource profile, when demand-bearing admission ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_sha256: Option<String>,
    /// Admission outcome reason (`acquired_fast`, `acquired_after_queue`, etc.).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admission_outcome: Option<String>,
    /// Why the stage lease was released (`completed`, `failed`, `cancelled`, `dropped`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_reason: Option<String>,
    /// Resolved backend id (`stub`, `sd-cpp`, `cpu`).
    pub backend_id: String,
    /// Resolved model slug, when applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_slug: Option<String>,
    /// Verified model digest, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_sha256: Option<String>,
    /// Cache status (`bypass` or `miss`).
    pub cache_status: String,
    /// Rewrite status (`exact_unmodified`).
    pub rewrite_status: String,
    /// Committed upstream artifact ids consumed by this stage.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub input_artifact_ids: Vec<String>,
    /// Committed artifact ids emitted by this stage.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output_artifact_ids: Vec<String>,
    /// Stage wall-clock duration in milliseconds.
    pub duration_ms: u64,
    /// Machine-readable error code, when failed or cancelled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    /// Human-readable error message, when failed or cancelled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// `POST /v1/commands` response, persisted next to the claim and updated last
/// when the job settles. Replays return the same shape byte-for-byte.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
pub struct CommandResponse {
    /// Completion/acceptance time, Unix seconds.
    pub created: u64,
    /// Registry job id (`job_<ulid>`); matches `X-Job-Id` and `/v1/jobs`.
    pub job_id: String,
    /// Bundle ULID directory under `<data_dir>/jobs/<bundle>/` for `/v1/jobs/{bundle}/content/...`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle: Option<String>,
    /// Effective idempotency key, verbatim.
    pub request_id: String,
    /// Canonical hash of the original command plan.
    pub command_sha256: String,
    /// Hash of the resolved plan.
    pub plan_sha256: String,
    /// `accepted` until execution settles, then `completed`, `failed`, or `cancelled`.
    pub status: String,
    /// Per-stage committed artifacts; present once execution completes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stages: Option<Vec<CommandStageResult>>,
    /// Per-stage execution records; present once execution settles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_records: Option<Vec<CommandStageRecord>>,
    /// Honest scheduling/execution warnings (for example P0 scheduling ceiling).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    /// Named failure message; present only when `status` is `failed` or `cancelled`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}
