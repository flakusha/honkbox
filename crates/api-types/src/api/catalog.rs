//! DTOs split out of the crate root; re-exported there for a flat API.

use super::{Deserialize, ModelKind, Serialize, TS, ToSchema};

/// Fit-pill verdict for a curated catalog entry against the configured
/// `[models] vram_budget_bytes`. Estimates are advisory heuristics (per-kind
/// overhead factors over weight bytes), never a measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum Pill {
    /// Estimated VRAM fits the budget (`est <= budget`).
    Ok,
    /// Weights fit but the estimate does not (`bytes <= budget < est`):
    /// loads, likely offloads — slow.
    Slow,
    /// Weights alone exceed the budget (`bytes > budget`).
    Fail,
}

/// Local scan presence for one curated catalog entry (`GET /v1/catalog`);
/// absent when no scanned root holds a matching file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct CatalogLocal {
    /// Matched catalog slug (`llm:…` / `comfy:…` / `stt:…` / `tts:…`).
    pub slug: String,
    /// On-disk weight size in bytes (the pill's byte input).
    pub bytes: u64,
    /// Estimated VRAM need (advisory heuristic, not a measurement); absent
    /// without a configured `[models] vram_budget_bytes`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub est_vram_bytes: Option<u64>,
    /// Fit pill vs the configured budget; absent without one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pill: Option<Pill>,
}

/// One curated catalog offering (`GET /v1/catalog`). The manifest is a
/// checked-in JSON list — review-by-PR is the signature; entries carry a
/// `verified_date` and rot without it (12 months ⇒ drop at release).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct CatalogEntry {
    /// Stable manifest id (e.g. `llama-3.2-1b-q4`); NOT a catalog slug.
    pub id: String,
    /// `HuggingFace` repo id the file downloads from (`owner/name`).
    pub repo: String,
    /// File path inside `repo` (last segment is the local file name).
    pub file: String,
    /// Modality (drives the download target dir and the pill factor).
    pub kind: ModelKind,
    /// Quantization/format tag (e.g. `Q4_K_M`, `fp16`).
    pub quant: String,
    /// Model license tag (e.g. `apache-2.0`, `llama3.2`).
    pub license: String,
    /// Manual verification month (`YYYY-MM`); entries unverified for 12
    /// months are dropped at release.
    pub verified_date: String,
    /// Short human note (why this entry is curated).
    pub notes: String,
    /// Human-readable terms URL, when the source publishes one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license_url: Option<String>,
    /// Territory restriction (`excludes-eu-uk-kr`) or `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub territory: Option<String>,
    /// `commercial` | `non-commercial` | `all-rights-reserved`; absent when
    /// the manifest leaves it blank.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commercial_terms: Option<String>,
    /// HF repo-level gating (`auto` | `manual`); needs an accepted token.
    #[serde(default)]
    pub gated: bool,
    /// Canonical source (HF repo) URL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_url: Option<String>,
    /// Published sha256, when the source publishes one (never fabricated).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Mandatory attribution text for CC-BY-family sources.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attribution_text: Option<String>,
    /// Local scan presence + fit pill; absent when not found under the
    /// scanned roots.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local: Option<CatalogLocal>,
}

/// Curated catalog envelope (`GET /v1/catalog`), OpenAI-style list shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct CatalogList {
    /// Always `"list"` (OpenAI-compatible envelope).
    pub object: String,
    /// Curated entries, sorted by id.
    pub data: Vec<CatalogEntry>,
}

/// One received chunk record in an artifact upload manifest
/// (`POST /v1/artifacts` chunked mode).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ArtifactChunk {
    /// 0-based chunk index within the upload.
    pub index: u32,
    /// sha256 digest (lowercase hex) of this chunk's bytes.
    pub sha256: String,
    /// Chunk size in bytes.
    pub bytes: u64,
}

/// Completed artifact descriptor: `id` is the content sha256 hex digest and
/// doubles as the `{id}` of `GET /v1/artifacts/{id}/bytes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ArtifactInfo {
    /// Content sha256 (lowercase hex) — the artifact id.
    pub id: String,
    /// Same digest, named explicitly for direct hash checks.
    pub sha256: String,
    /// Total artifact size in bytes.
    pub size_bytes: u64,
    /// Number of chunks the artifact was uploaded in (1 for single-shot).
    pub chunk_count: u32,
    /// Content type served by the bytes route (default
    /// `application/octet-stream`).
    pub content_type: String,
}

/// Upload manifest returned on every chunked `POST /v1/artifacts` request:
/// the registry of received chunks plus the completed artifact descriptor
/// once the final chunk lands.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ArtifactManifest {
    /// Server-assigned upload session id (`X-Upload-Id` on resume).
    pub upload_id: String,
    /// Declared total chunk count.
    pub chunk_count: u32,
    /// Received chunk indices, ascending (the resume worklist's complement).
    pub received: Vec<u32>,
    /// Per-chunk digests/sizes, ordered by index.
    pub chunks: Vec<ArtifactChunk>,
    /// `"uploading"` until the final chunk, then `"complete"`.
    pub status: String,
    /// Absent until the upload completes; present exactly when `status` is
    /// `"complete"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub artifact: Option<ArtifactInfo>,
}
