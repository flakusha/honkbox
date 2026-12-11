//! Read-only remote model catalog search DTOs
//! (`FEAT-remote-model-catalog-search`).
//!
//! Normalized, provider-neutral shapes for discovery/search over a remote
//! model catalog. v1 implements Hugging Face only (documented Hub API,
//! no HTML scraping); every field names its provenance in the doc comment.
//! A selected artifact hands off to the existing `POST /v1/downloads`
//! request shape via `RemoteCatalogDownloadRef` — this crate never
//! downloads bytes.

use super::{Deserialize, Serialize, TS, ToSchema};
use std::collections::BTreeMap;

/// Remote catalog provider implemented by this server. v1 ships `hf` only;
/// Civitai is a follow-up behind a policy/ToS review and must not be
/// advertised before an adapter exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum CatalogSource {
    /// Hugging Face Hub (`https://huggingface.co/api/models`).
    Hf,
}

/// Query parameters for `GET /v1/model-catalog/search`, decoded from the
/// request URL. Search is user-triggered; there is no background crawl.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, TS, ToSchema)]
pub struct ModelCatalogSearchRequest {
    /// Free-text search term (forwarded to the provider search endpoint).
    pub query: String,
    /// Provider to query. Omitted means `hf` (the only implemented source).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<CatalogSource>,
    /// Maximum models to return. Clamped to the route bound; the route
    /// reports the effective limit in the response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u32>,
}

/// One provider-native list page: normalized models plus paging facts.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct ModelCatalogSearchResponse {
    /// Provider the results came from (source attribution).
    pub source: CatalogSource,
    /// The search term as received.
    pub query: String,
    /// Normalized results, provider-native ordering (HF: most downloads).
    pub results: Vec<RemoteCatalogModel>,
    /// The effective limit applied (after clamping the request limit).
    pub limit: u32,
    /// `true` when the provider reported more matches than `limit` — the
    /// client narrows the query rather than paging a cursor (v1 has no
    /// cursor mapping).
    pub truncated: bool,
}

/// One normalized remote model entry. Fields the provider did not report
/// stay absent — never fabricated.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct RemoteCatalogModel {
    /// Provider the entry came from (source attribution).
    pub source: CatalogSource,
    /// Provider-native model id (`owner/name` for HF).
    pub model_id: String,
    /// Human-readable name when the provider reports one (HF list pages
    /// do not; absent there).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Provider-native modality tag (HF `pipeline_tag`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kind: Option<String>,
    /// SPDX-ish license tag when the provider reports one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub license: Option<String>,
    /// Whether downloads are gated behind accepted terms/credentials.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gated: Option<bool>,
    /// Reported download count (popularity signal only, provider-native).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub downloads: Option<u64>,
    /// Reported like count (popularity signal only, provider-native).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub likes: Option<u64>,
    /// Last modification timestamp as the provider reports it (ISO-8601).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_modified: Option<String>,
    /// Files of this model when the response carries them (detail view);
    /// list views leave this empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<RemoteCatalogFile>,
    /// Provider-specific fields that did not map to a normalized column,
    /// namespaced under the provider key (`hf`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider_extras: BTreeMap<String, String>,
}

/// One downloadable file of a remote model, normalized.
#[derive(Debug, Clone, PartialEq, Serialize, TS, ToSchema)]
pub struct RemoteCatalogFile {
    /// Repo-relative file path as the provider reports it.
    pub path: String,
    /// Reported size in bytes when known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// Provider-published content digest, namespaced by its hash family
    /// (HF LFS `sha256`). Never fabricated.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Quantization/format tag parsed from the file name when present
    /// (e.g. `Q4_K_M` in `model-Q4_K_M.gguf`); absent when unknown.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quant: Option<String>,
    /// Handoff reference understood by the existing download contract.
    pub download_ref: RemoteCatalogDownloadRef,
}

/// Handoff token for the existing `POST /v1/downloads` contract: the typed
/// provider coordinates of one artifact. The client posts `{repo, file,
/// revision?, kind}` built from this — the catalog route itself never
/// downloads bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct RemoteCatalogDownloadRef {
    /// Provider the artifact lives on.
    pub source: CatalogSource,
    /// Repo id (`owner/name` for HF).
    pub repo: String,
    /// Repo-relative file path.
    pub file: String,
    /// Revision the metadata was observed at (HF commit SHA when the
    /// provider reported one; mutable ref names like `main` are recorded
    /// as-is by the download contract, never invented into a SHA).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
}

/// `Capabilities.model_catalog_search`: the read-only remote catalog
/// sources this server can actually query. Additive optional field.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct ModelCatalogSearchCapability {
    /// Implemented providers — exactly what the routes accept today.
    pub sources: Vec<CatalogSource>,
}
