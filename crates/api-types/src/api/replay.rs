//! Generation replay DTOs (`POST /v1/jobs/{id}/replay`,
//! `TASK-generation-replay-endpoint`): bounded overrides over a recorded
//! bundle sidecar, returning the new job + bundle ids and both output
//! hashes for determinism comparison without overwriting the original.

use super::{Deserialize, Serialize, TS, ToSchema};

/// Optional bounded overrides for `POST /v1/jobs/{id}/replay`. Any omitted
/// field is copied verbatim from the original bundle's `final_00.json`.
/// Every override is validated through the existing generation contract
/// before admission (unknown sampler/scheduler/recipe, out-of-range
/// `cfg_scale`/`steps`, invalid `size`/`output_format`, or refused prompt
/// all answer named 400s).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, TS, ToSchema)]
pub struct JobReplayRequest {
    /// Prompt override (subject to the same safety gate as `/v1/images/generations`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    /// RNG seed override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Diffusion steps override (`[1, 100]`, rejected not clamped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    /// Image size override (`"WxH"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    /// Sampler override (validated against sd-core `SAMPLER_NAMES`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    /// Scheduler override (validated against sd-core `SCHEDULER_NAMES`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<String>,
    /// CFG scale override (`[1.0, 30.0]`, rejected not clamped).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cfg_scale: Option<f32>,
    /// Negative prompt override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// Named recipe override.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<String>,
    /// Output format override (`png`, `jpeg`, `webp`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_format: Option<String>,
    /// Optional model slug/alias override (validated against SD catalog).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// `POST /v1/jobs/{id}/replay` response: fresh job and bundle identities
/// alongside the original and replayed hashes so determinism can be
/// compared without mutating the source bundle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct JobReplayResponse {
    /// Original bundle ULID that was replayed (left untouched on disk).
    pub original_bundle_id: String,
    /// Fresh registry job id (`job_<ulid>`) minted for the replay run.
    pub job_id: String,
    /// Fresh bundle ULID directory written for the replay output.
    pub bundle_id: String,
    /// Canonical input hash (`inputs_sha256`) of the original bundle.
    pub original_inputs_sha256: String,
    /// Canonical input hash (`inputs_sha256`) of the replayed bundle.
    pub replayed_inputs_sha256: String,
    /// SHA-256 hex digest of the original bundle's primary output bytes
    /// (`final_00.<ext>`), when present on disk.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_output_sha256: Option<String>,
    /// SHA-256 hex digest of the newly rendered primary output bytes.
    pub replayed_output_sha256: String,
    /// `true` when both output digests are known and byte-identical.
    /// Never a cross-backend equality claim; compare `original_backend_id`
    /// and `replayed_backend_id` alongside it.
    pub output_hash_match: bool,
    /// Backend id recorded on the original bundle, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub original_backend_id: Option<String>,
    /// Backend id that executed this replay.
    pub replayed_backend_id: String,
    /// Reproducibility profile recorded for the replay.
    pub determinism_profile: String,
    /// Always `false` on the default replay path: replay re-executes rather
    /// than serving a cached response.
    pub cache_hit: bool,
}
