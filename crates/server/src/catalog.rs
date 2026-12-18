//! Curated model catalog + fit pills (NEW-5): a checked-in JSON manifest
//! (`catalog.json`, `include_str!`), merged with the local scan snapshot
//! into `GET /v1/catalog`.
//!
//! Review-by-PR is the signature — no crypto, no auto-refresh: entries are
//! added/verified by PR and carry a `verified_date` (entries unverified for
//! 12 months are dropped at release). Matching against the scan snapshot is
//! by (modality, file name): downloads land flat in the managed roots, so
//! the local file name is the stable join key; a HF repo id is not
//! recoverable from arbitrary scan roots.
//!
//! Fit pills are advisory heuristics over weight bytes with per-kind
//! overhead factors (ReviewedNewItems-Approach §2): `llm` ×1.35 (KV cache +
//! activations at modest `n_ctx`), `sd` +2.5 GiB (activations at 1024²
//! dominate), `stt`/`tts` ×1.25. Integer math only (no float casts). The
//! budget comes from `[models] vram_budget_bytes` / `HONKBOX_VRAM_BUDGET`;
//! without one, `est_vram_bytes`/`pill` are omitted and entries show bytes
//! + quant only. Pills never gate anything — advisory DTO fields only.

use std::sync::LazyLock;

use honkbox_api_types::{CatalogEntry, CatalogList, CatalogLocal, ModelCatalog, ModelKind, Pill};

// Declared here (not at the crate root) so every `#[path]` test harness that
// includes routes.rs transitively compiles the license contract too.
#[path = "asset_packs.rs"]
pub(crate) mod asset_packs;
#[path = "license_gate.rs"]
pub(crate) mod license_gate;
#[path = "licenses.rs"]
pub(crate) mod licenses;
// Fixture-licence allowlist (TASK-fixture-license-allowlist): declared next
// to `licenses` so the existing gate and the fixture harness reach it
// through the catalog module. The catalog scan consults its allowlist in
// `build_with_allowlist`; loading records/files stays test-only until an
// admitted-source list exists (OD-16), hence the dead-code allowance.
#[allow(dead_code)]
#[path = "license_allowlist.rs"]
pub(crate) mod license_allowlist;

/// Checked-in curated asset-pack manifest (kept separate from the model
/// array so existing `catalog.json` consumers keep their array shape).
const PACKS_JSON: &str = include_str!("packs.json");

/// Curated packs, parsed once; a broken checked-in list is a programmer
/// error, like a broken model manifest.
#[must_use]
pub(crate) fn packs() -> &'static [asset_packs::PackEntry] {
    static PACKS: LazyLock<Vec<asset_packs::PackEntry>> =
        LazyLock::new(|| serde_json::from_str(PACKS_JSON).expect("bad packs.json"));
    &PACKS
}

/// Checked-in curated manifest (review-by-PR is the signature).
const MANIFEST_JSON: &str = include_str!("catalog.json");

/// `sd` activation overhead at 1024² (2.5 GiB, integer bytes).
const SD_OVERHEAD_BYTES: u64 = 2_684_354_560;

/// One parsed manifest row (shape mirrors `api_types::CatalogEntry` minus
/// the locally computed fields).
#[derive(Debug, Clone, serde::Deserialize)]
pub struct ManifestEntry {
    /// Stable manifest id.
    pub id: String,
    /// `HuggingFace` repo id (`owner/name`).
    pub repo: String,
    /// File path inside `repo`.
    pub file: String,
    /// Modality.
    pub kind: ModelKind,
    /// Quantization/format tag.
    pub quant: String,
    /// Model license tag.
    pub license: String,
    /// Human-readable terms URL, when the source publishes one.
    #[serde(default)]
    pub license_url: Option<String>,
    /// Territory restriction (`excludes-eu-uk-kr`) or `None`.
    #[serde(default)]
    pub territory: Option<String>,
    /// `commercial` | `non-commercial` | `all-rights-reserved`.
    #[serde(default)]
    pub commercial_terms: String,
    /// HF repo-level gating (`auto` | `manual`); needs an accepted token.
    #[serde(default)]
    pub gated: bool,
    /// Canonical source (HF repo) URL.
    #[serde(default)]
    pub source_url: Option<String>,
    /// Published sha256, when the source publishes one (never fabricated).
    #[serde(default)]
    pub sha256: Option<String>,
    /// Mandatory attribution text for CC-BY-family sources.
    #[serde(default)]
    pub attribution_text: Option<String>,
    /// Manual verification month (`YYYY-MM`).
    pub verified_date: String,
    /// Short human note.
    pub notes: String,
}

/// The parsed manifest, loaded once (a broken checked-in manifest is a
/// programmer error, caught by the manifest unit test at review time).
pub fn manifest() -> &'static [ManifestEntry] {
    static MANIFEST: LazyLock<Vec<ManifestEntry>> = LazyLock::new(|| {
        serde_json::from_str(MANIFEST_JSON).expect("checked-in catalog manifest parses")
    });
    &MANIFEST
}

/// Advisory VRAM estimate for a weight file's bytes, per-kind factors over
/// integer math (saturating at `u64::MAX`).
#[must_use]
pub fn est_vram_bytes(kind: ModelKind, bytes: u64) -> u64 {
    match kind {
        ModelKind::Llm => bytes
            .checked_mul(135)
            .map_or(u64::MAX, |scaled| scaled / 100),
        ModelKind::Sd => bytes.saturating_add(SD_OVERHEAD_BYTES),
        ModelKind::Stt | ModelKind::Tts => bytes
            .checked_mul(125)
            .map_or(u64::MAX, |scaled| scaled / 100),
        // Video upscaler weights carry a frame-scaled activation term on top
        // of the file size (TASK-upscale-video-vram); `k` is an uncalibrated
        // conservative placeholder until one real run measures it.
        ModelKind::Upscaler => honkbox_sd_core::video_upscale::video_upscale_vram_bytes(
            bytes,
            honkbox_sd_core::video_upscale::DEFAULT_TEMPORAL_CHUNK_SIZE,
            1024,
            1024,
            honkbox_sd_core::video_upscale::VIDEO_LATENT_CHANNELS,
        ),
        // Non-download modalities never appear in the manifest; a 1:1
        // estimate is the honest neutral for anything that slips in.
        ModelKind::ControlNet
        | ModelKind::Lora
        | ModelKind::Embedding
        | ModelKind::Vae
        | ModelKind::Ocr
        | ModelKind::TextEncoder
        | ModelKind::Tae
        | ModelKind::VisionProjector
        | ModelKind::SpeculativeDecoder
        | ModelKind::ControlLora
        | ModelKind::IpAdapter
        | ModelKind::Unknown => bytes,
    }
}

/// Fit pill for weight `bytes` vs a `budget`, given the advisory `est`:
/// `est <= budget` → ok, `bytes <= budget < est` → slow, else fail.
#[must_use]
pub fn pill_for(bytes: u64, est: u64, budget: u64) -> Pill {
    if est <= budget {
        Pill::Ok
    } else if bytes <= budget {
        Pill::Slow
    } else {
        Pill::Fail
    }
}

/// Last path segment (works for both scan paths and manifest repo files).
fn file_name_of(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Manifest entries merged with the scan snapshot, sorted by id. Local
/// presence matches by (kind, file name); pills compute only from the
/// matched file's bytes and the configured budget (`None` → advisory
/// fields omitted).
#[must_use]
pub fn build(snapshot: &ModelCatalog, budget: Option<u64>) -> CatalogList {
    build_with_allowlist(snapshot, budget, None)
}

/// [`build`] consulting `allowlist` when supplied: only manifest rows whose
/// licence id it admits are listed (an empty allowlist admits nothing - fail
/// closed). Production passes `None` until an allowlist source exists
/// (OD-16); the admission policy lives in [`license_allowlist`].
#[must_use]
pub(crate) fn build_with_allowlist(
    snapshot: &ModelCatalog,
    budget: Option<u64>,
    allowlist: Option<&license_allowlist::LicenseAllowlist>,
) -> CatalogList {
    let mut data: Vec<CatalogEntry> = manifest()
        .iter()
        .filter(|m| allowlist.is_none_or(|allowlist| allowlist.is_admitted(&m.license)))
        .map(|m| {
            let local = snapshot
                .data
                .iter()
                .find(|entry| {
                    entry.kind == m.kind && file_name_of(&entry.path) == file_name_of(&m.file)
                })
                .map(|entry| {
                    let est = budget.map(|_| est_vram_bytes(m.kind, entry.bytes));
                    let pill =
                        est.map(|est| pill_for(entry.bytes, est, budget.unwrap_or_default()));
                    CatalogLocal {
                        // The matched snapshot entry's registry slug (its
                        // `id` may be an operator alias; REQ-2).
                        slug: entry.slug.clone(),
                        bytes: entry.bytes,
                        est_vram_bytes: est,
                        pill,
                    }
                });
            CatalogEntry {
                id: m.id.clone(),
                repo: m.repo.clone(),
                file: m.file.clone(),
                kind: m.kind,
                quant: m.quant.clone(),
                license: m.license.clone(),
                verified_date: m.verified_date.clone(),
                notes: m.notes.clone(),
                license_url: m.license_url.clone(),
                territory: m.territory.clone(),
                // Empty manifest string means "unset", not "no terms".
                commercial_terms: if m.commercial_terms.is_empty() {
                    None
                } else {
                    Some(m.commercial_terms.clone())
                },
                gated: m.gated,
                source_url: m.source_url.clone(),
                sha256: m.sha256.clone(),
                attribution_text: m.attribution_text.clone(),
                local,
            }
        })
        .collect();
    data.sort_by(|a, b| a.id.cmp(&b.id));
    CatalogList {
        object: "list".to_owned(),
        data,
    }
}
#[cfg(test)]
#[path = "catalog/tests.rs"]
mod tests;
