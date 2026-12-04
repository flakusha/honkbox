//! Location panorama DTOs (`POST /v1/jobs/location-panorama`).

use serde::{Deserialize, Serialize};
use ts_rs::TS;
use utoipa::ToSchema;

/// Start one location-panorama job: a text prompt becomes a 2:1 equirect
/// sky (`1024x512`) that loop-lore consumes directly. No PanoDiT-class
/// model is bundled: the panorama is the SD-based 360 pipeline (one SD
/// generation at 2:1, then a CPU-side wrap-around seam blend), and the
/// bundle manifest names that method — never a panorama model that did not
/// run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct LocationPanoramaRequest {
    /// Scene prompt. Empty or whitespace-only prompts are a named 400.
    pub prompt: String,
    /// RNG seed; omitted = the fixed panorama default so a prompt replays.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Negative prompt; `None` = none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    /// Diffusion steps; omitted = 20, bounded to `1..=50`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    /// Width of the wrap-around blend band in pixels; omitted = 64, at most
    /// 256 (a quarter of the panorama width).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seam_blend_px: Option<u32>,
}

/// `202` acceptance body (`POST /v1/jobs/location-panorama`). The job id is
/// also sent as `X-Job-Id`, so it can be cancelled through
/// `POST /v1/jobs/{id}/cancel`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct LocationPanoramaAccepted {
    /// Registry id of the accepted job.
    pub job_id: String,
    /// Fixed `"queued"` acceptance state.
    pub status: String,
    /// Equirect output width in pixels (always 1024).
    pub width: u32,
    /// Equirect output height in pixels (always 512).
    pub height: u32,
    /// Projection identifier written to the manifest
    /// (`"equirect_seam_blend_v1"`).
    pub projection: String,
}

/// `panorama.json` in the job bundle: what produced the equirect, with a
/// sha chain from the SD source frame to the equirect and its preview.
/// `seam_delta_*_x100` is the mean absolute RGB difference between the
/// last and first equirect column, times 100 — the wrap-around jump a sky
/// consumer sees, before and after the blend. Poles are not treated
/// (zenith/nadir pinching stays); `pole_treatment` says so instead of
/// implying a correction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct LocationPanoramaManifest {
    /// Projection identifier (`"equirect_seam_blend_v1"`).
    pub projection: String,
    /// Pipeline actually run: `"sd_wrap_blend"` (never a bundled model name).
    pub method: String,
    /// Equirect width in pixels.
    pub width: u32,
    /// Equirect height in pixels.
    pub height: u32,
    /// Blend band width in pixels.
    pub seam_blend_px: u32,
    /// Wrap-around column jump before the blend, times 100.
    pub seam_delta_before_x100: u32,
    /// Wrap-around column jump after the blend, times 100.
    pub seam_delta_after_x100: u32,
    /// Always `"none"` in this pipeline.
    pub pole_treatment: String,
    /// RNG seed actually used.
    pub seed: u64,
    /// Registry slug of the SD checkpoint requested (empty when the server
    /// has no startup SD model — the stub pipeline answered).
    pub model_slug: String,
    /// `SdPipeline::backend_id` that rendered the source frame.
    pub backend_id: String,
    /// Vendored engine identity; `None` when the backend has no engine.
    pub engine_version: Option<String>,
    /// Verified weight digest; `None` = unknown, never fabricated.
    pub model_sha256: Option<String>,
    /// Lowercase sha256 of the source SD RGBA frame, before projection.
    pub source_sha256: String,
    /// Lowercase sha256 of the equirect PNG (`final_00.png`).
    pub equirect_sha256: String,
    /// Lowercase sha256 of the preview PNG (`panorama_preview.png`).
    pub preview_sha256: String,
    /// `"sha256:<source> -> sha256:<equirect> -> sha256:<preview>"`.
    pub sha_chain: String,
    /// Always `"none"`: no PanoDiT-class panorama model ran.
    pub panorama_model: String,
}
