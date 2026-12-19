//! `generate` bundle writer: `<data_dir>/jobs/{ulid}/` + atomic writes.
//!
//! Layout per image job dir: `final_00.{png,jpg,webp}`, `final_00.json`,
//! and the unsigned `c2pa_manifest.json`. Every file lands via `<name>.part` +
//! best-effort fsync + rename; `*.part` leftovers are swept by `gc_jobs`
//! at server startup (plus stale scratch PNGs in the honkbox tmp `sd-*`
//! buckets).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use tracing::{debug, warn};

use self::ora_write::{OraWriteLimits, OraWriteResult, write_ora};
use super::metrics::{GcReason, note_gc_reclaim};

// Determinism machinery (TASK-determinism-contract) is registered here —
// not in `main.rs` — because main.rs is owned by the in-flight
// binary-formats wave (see .tmp/intercom/WHO-DOES-WHAT.md). Promoting it
// to a top-level module later moves this one `mod` line and re-points the
// `determinism::` call site below (and determinism.rs's `super::` use)
// to `crate::`.
#[path = "determinism.rs"]
pub mod determinism;

#[path = "image_metadata.rs"]
pub mod image_metadata;

#[path = "ora_write.rs"]
pub mod ora_write;

#[path = "media_manifest.rs"]
pub mod media_manifest;

#[path = "jobs/video_frames.rs"]
pub mod video_frames;

// OTIO sidecar emitter (TASK-otio-sidecar) is registered here for the same
// reason as determinism above: main.rs is owned by the binary-formats wave.
#[path = "timeline_otio.rs"]
pub(crate) mod timeline_otio;

/// Internal classification of one admission attempt (TASK-scheduler-lifecycle-spec).
///
/// Pure bookkeeping: every variant maps onto the status code and reason label
/// the wire already uses, so the enum cannot change a response. `None` status
/// means admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AdmissionOutcome {
    /// Idle capacity granted without touching the queue.
    AcquiredFast,
    /// A bounded-queue ticket was granted.
    AcquiredAfterQueue,
    /// Demand can never fit the configured capacity (503).
    RejectedOversized,
    /// Busy with queueing disabled (429).
    RejectedNoWait,
    /// The per-kind bounded queue was full (429).
    RejectedQueueFull,
    /// The bounded wait expired (429).
    RejectedTimeout,
    /// A queued ticket was cancelled before admission (429).
    CancelledQueued,
}

impl AdmissionOutcome {
    /// Rejection status code, or `None` when admitted.
    #[must_use]
    pub(crate) fn status(self) -> Option<u16> {
        match self {
            Self::AcquiredFast | Self::AcquiredAfterQueue => None,
            Self::RejectedOversized => Some(503),
            Self::RejectedNoWait
            | Self::RejectedQueueFull
            | Self::RejectedTimeout
            | Self::CancelledQueued => Some(429),
        }
    }

    /// Stable reason label; busy labels match the existing metric labels.
    #[allow(dead_code)] // reserved metric-label mapping used by harnesses
    #[must_use]
    pub(crate) fn reason(self) -> &'static str {
        match self {
            Self::AcquiredFast => "acquired_fast",
            Self::AcquiredAfterQueue => "acquired_after_queue",
            Self::RejectedOversized => "oversized",
            Self::RejectedNoWait => "no_wait",
            Self::RejectedQueueFull => "queue_full",
            Self::RejectedTimeout => "queue_timeout",
            Self::CancelledQueued => "cancelled_queued",
        }
    }

    /// Lifecycle phase this attempt transitions to.
    #[must_use]
    pub(crate) fn job_phase(self) -> JobPhase {
        match self {
            Self::AcquiredFast | Self::AcquiredAfterQueue => JobPhase::Admitted,
            Self::RejectedOversized
            | Self::RejectedNoWait
            | Self::RejectedQueueFull
            | Self::RejectedTimeout
            | Self::CancelledQueued => JobPhase::Rejected,
        }
    }
}

/// Internal lifecycle phase of a job (TASK-scheduler-lifecycle-spec). Names
/// the phase behind the existing job events; no event names are invented.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JobPhase {
    #[allow(dead_code)] // scheduler lifecycle phase; not constructed in this target
    Queued,
    Admitted,
    Running,
    CancelRequested,
    Finished,
    Cancelled,
    Rejected,
}

impl JobPhase {
    /// Wire label of the additive `phase` snapshot field.
    #[must_use]
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Admitted => "admitted",
            Self::Running => "running",
            Self::CancelRequested => "cancel_requested",
            Self::Finished => "finished",
            Self::Cancelled => "cancelled",
            Self::Rejected => "rejected",
        }
    }

    /// Existing job event name, or `None` where no event is emitted today.
    #[allow(dead_code)] // reserved event-name mapping for phases with no event today
    #[must_use]
    pub(crate) fn event_name(self) -> Option<&'static str> {
        match self {
            Self::Queued | Self::Rejected => None,
            Self::Admitted | Self::Running => Some("job_registered"),
            Self::CancelRequested => Some("job_cancelled"),
            Self::Finished | Self::Cancelled => Some("job_finished"),
        }
    }

    /// Live snapshot from the cancel token: a marked token is a request,
    /// never proof that work stopped early.
    #[must_use]
    pub(crate) fn snapshot(cancelled_token: bool) -> Self {
        if cancelled_token {
            Self::CancelRequested
        } else {
            Self::Running
        }
    }

    /// Terminal phase: `Cancelled` only for an observed early stop. A
    /// non-interruptible job that ran to completion is `Finished` even when
    /// its token was marked (the event's `cancelled` flag carries that fact).
    #[must_use]
    pub(crate) fn terminal(early_stop_observed: bool) -> Self {
        if early_stop_observed {
            Self::Cancelled
        } else {
            Self::Finished
        }
    }
}

/// How long a job bundle or stray temp file survives before `gc_jobs` removes
/// it (default 7 days, override via `[jobs] gc_ttl` / `HONKBOX_GC_TTL`).
pub const DEFAULT_GC_TTL: Duration = Duration::from_hours(7 * 24);
/// Total size cap across all job bundles (default 4 GiB, override via
/// `[jobs] gc_max_bytes` / `HONKBOX_GC_MAX_BYTES`).
pub const DEFAULT_GC_MAX_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[path = "jobs/policy_decisions.rs"]
// ponytail: verifier/readback seam is exercised by tests; no production reader yet.
#[allow(dead_code)]
pub(crate) mod policy_decisions;
/// Bundle inputs: everything the sidecar records.
#[derive(Debug, Clone)]
pub struct BundleInputs {
    /// Registry slug (e.g. `comfy:checkpoints/sdxl.safetensors`).
    pub model_slug: String,
    /// Text prompt.
    pub prompt: String,
    /// RNG seed.
    pub seed: u64,
    /// Diffusion steps.
    pub steps: u32,
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Output container: art file `final_00.{ext}` + sidecar `format` field.
    pub format: honkbox_sd_core::OutputFormat,
    /// `SdPipeline::backend_id` (currently `"stub"`).
    pub backend_id: &'static str,
    /// Verified sha256 of the weight file actually used, from the
    /// download provenance sidecar (`<file>.sha256.json`, written only
    /// when the source published a checksum and the streamed bytes
    /// matched). `None` = unknown — locally-placed files, unverified
    /// downloads, and the CLI path carry no digest; the bundle records
    /// null, never a fabricated hash (TASK-determinism-contract).
    pub model_sha256: Option<String>,
    /// Vendored engine identity (`sd-core::engine_version_for`); `None`
    /// when the backend has no separate engine (the stub is in-process
    /// honkbox code, covered by the record's `code_version`).
    pub engine_version: Option<&'static str>,
    /// Sampler wire name actually used (e.g. `"euler"`).
    pub sampler: String,
    /// Additive provenance: the kernel the backend actually executed. `None`
    /// when the backend exposes no stable kernel id.
    pub executed_kernel: Option<String>,
    /// Scheduler wire name actually used (`"normal"` = vendor discrete).
    pub scheduler: String,
    /// CFG guidance scale actually used (default 7.0).
    pub cfg_scale: f32,
    /// Negative prompt actually used; `None`/empty = none.
    pub negative_prompt: Option<String>,
    /// `LoRA` adapters actually applied (HTTP generations only; empty
    /// otherwise).
    pub loras: Vec<LoraRecord>,
    /// img2img/inpaint denoise strength actually used; `None` = txt2img.
    pub strength: Option<f32>,
    /// Mask mode actually used: `Some("inpaint")` when a mask PNG was
    /// supplied, `Some("replace")` for full-image img2img without one,
    /// `None` for txt2img. The vendor chooses scope by mask presence; the
    /// route records the choice explicitly (TASK-sd-inpaint-mask-semantics).
    pub mask_mode: Option<&'static str>,
    /// Lowercase sha256 of the staged mask PNG bytes; `None` without a mask.
    pub mask_sha256: Option<String>,
    /// Scan-time base-model tag of the checkpoint actually used.
    pub checkpoint_base_model: Option<String>,
    /// Named generation recipe actually applied, verbatim from the request
    /// (explicit per-field overrides may have replaced individual recipe
    /// values — the sampler/scheduler/cfg/steps fields above are what ran).
    /// `None` = no recipe named.
    pub recipe: Option<String>,
    /// Hires-fix second pass actually applied (HTTP generations only;
    /// `None` = single-pass).
    pub hires: Option<HiresRecord>,
    /// Named annotations attached to this bundle (sidecar record).
    pub annotations: Vec<BundleAnnotation>,
    /// Additive canonical model-provenance projection
    /// (`routes::provenance::canonical_projection`), folded verbatim into
    /// `determinism::bundle_record` under `model_provenance` so the
    /// `inputs_sha256` key covers identity/policy evidence. Excludes the
    /// volatile `probed_at`/`download_id`; `None` (locally-placed weights,
    /// stub runs) records nothing — the sidecar key set is unchanged.
    pub provenance: Option<serde_json::Value>,
}

/// A single named annotation attached to a generation bundle (sidecar
/// record). `name` is a stable key; `value` is any JSON value.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct BundleAnnotation {
    pub name: String,
    pub value: serde_json::Value,
}

/// One `LoRA` adapter actually applied to a generation (sidecar record).
#[derive(Debug, Clone, serde::Serialize)]
pub struct LoraRecord {
    /// Catalog slug as resolved for the request.
    pub slug: String,
    /// Multiplier actually used.
    pub strength: f32,
    /// Scan-time base-model tag, when the `LoRA` header carries one.
    pub base_model: Option<String>,
}

/// Hires-fix second pass actually applied (sidecar record).
#[derive(Debug, Clone, serde::Serialize)]
pub struct HiresRecord {
    /// Upscaler used: `"latent"` for the vendor interpolation pass, or
    /// `esrgan:<file>` naming the model-backed weight file that ran.
    pub upscaler: String,
    /// Final output size `WxH` (base * scale, rounded).
    pub target: String,
    /// Upscale factor over the base size.
    pub scale: f32,
    /// Second-pass denoising strength actually used.
    pub denoising_strength: f32,
    /// Video-upscale geometry and model metadata; `None` for a still-image
    /// hires pass (the key is omitted, so existing sidecars and their
    /// `inputs_sha256` are unchanged).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub video: Option<VideoUpscaleRecord>,
}

/// Video-upscale parameters recorded alongside the still-image hires fields
/// (`TASK-upscale-video-sidecar`): which upscaler family/model ran and the
/// frame geometry the vendor chunking used.
#[derive(Debug, Clone, serde::Serialize, PartialEq, Eq)]
pub struct VideoUpscaleRecord {
    /// Upscaler family (`"seedvr2"` or `"relayvsr"`).
    pub upscaler: String,
    /// Catalog slug or checkpoint name of the loaded weights.
    pub model: String,
    /// Output scale factor.
    pub scale: u32,
    /// Output frame count.
    pub frames: u32,
    /// Playback fps.
    pub fps: u32,
    /// `SeedVR2` temporal chunk size used.
    pub temporal_chunk_size: u32,
    /// `RelayVSR` window size used.
    pub window_size: u32,
    /// RNG seed.
    pub seed: i64,
    /// Input frame count before chunk padding.
    pub source_frames: u32,
    /// Input frame width in pixels.
    pub source_width: u32,
    /// Input frame height in pixels.
    pub source_height: u32,
}

/// Parse `WxH` (e.g. `1024x1024`) into `(width, height)`; zero dims rejected.
pub fn parse_size(raw: &str) -> Result<(u32, u32), String> {
    let err = || format!("bad --size {raw:?}: want WxH like 1024x1024");
    let (w, h) = raw.split_once(['x', 'X']).ok_or_else(err)?;
    let width: u32 = w.parse().map_err(|_| err())?;
    let height: u32 = h.parse().map_err(|_| err())?;
    if width == 0 || height == 0 {
        return Err(format!("bad --size {raw:?}: dimensions must be > 0"));
    }
    Ok((width, height))
}

/// Optional lossless master and content-addressed provenance for an image
/// generation/edit bundle (FEAT-media-master-and-derived-artifacts).
#[derive(Debug, Default, Clone, Copy)]
pub struct BundleMediaMeta<'a> {
    /// Separate lossless PNG master bytes when the requested final is lossy (JPEG).
    pub master_png: Option<&'a [u8]>,
    /// Promoted content-addressed artifact id of the requested final, if any.
    pub final_artifact_id: Option<&'a str>,
    /// Promoted content-addressed artifact id of the separate PNG master, if any.
    pub master_artifact_id: Option<&'a str>,
    /// Effective JPEG quality when `inputs.format == OutputFormat::Jpeg`.
    pub jpeg_quality: Option<u8>,
    /// SHA-256 hex digest of an edit init image (`None` for txt2img).
    pub init_image_sha256: Option<&'a str>,
}

/// Optional per-variant media metadata and promoted artifact ids for a batch
/// or grid-sweep bundle (FEAT-media-master-and-derived-artifacts).
#[derive(Debug, Default, Clone, Copy)]
pub struct BatchBundleMedia<'a> {
    /// Lossless PNG master per successful variant (aligned with `inputs`/`images`).
    pub master_pngs: &'a [Option<&'a [u8]>],
    /// Promoted content-addressed artifact id of each variant's requested final.
    pub final_artifact_ids: &'a [Option<&'a str>],
    /// Promoted content-addressed artifact id of each variant's separate PNG master.
    pub master_artifact_ids: &'a [Option<&'a str>],
    /// Promoted content-addressed artifact id of the contact sheet, when promoted.
    pub sheet_artifact_id: Option<&'a str>,
    /// Effective JPEG quality for the batch request.
    pub jpeg_quality: Option<u8>,
}
/// Write a full job bundle under `<data_dir>/jobs/{ulid}/`; returns the job dir.
pub fn write_bundle(
    data_dir: &Path,
    inputs: &BundleInputs,
    image_bytes: &[u8],
    elapsed_ms: u64,
) -> Result<PathBuf, String> {
    write_bundle_with_media(
        data_dir,
        inputs,
        image_bytes,
        elapsed_ms,
        &BundleMediaMeta::default(),
        None,
    )
}

/// Write a full job bundle with optional separate lossless master and
/// deterministic `honkbox.media-manifest/1` published LAST.
pub fn write_bundle_with_media(
    data_dir: &Path,
    inputs: &BundleInputs,
    image_bytes: &[u8],
    elapsed_ms: u64,
    media: &BundleMediaMeta<'_>,
    mut policy: Option<&mut policy_decisions::PolicyDecisionLog>,
) -> Result<PathBuf, String> {
    let dir = data_dir.join("jobs").join(ulid::Ulid::new().to_string());
    fs::create_dir_all(&dir)
        .map_err(|e| format!("cannot create job dir {}: {e}", dir.display()))?;
    if let Some(log) = policy.as_deref_mut()
        && !log.is_empty()
    {
        log.flush(&dir)?;
    }
    let pointer = policy.as_ref().and_then(|log| log.pointer());
    write_bundle_into_with_media(
        &dir,
        inputs,
        image_bytes,
        elapsed_ms,
        media,
        pointer.as_ref(),
    )?;
    Ok(dir)
}

/// Write a video-upscale job bundle: one `frame_{nnnn}.png` per output
/// frame plus a `timeline.json` sidecar carrying the `HiresRecord` and its
/// video fields. Same byte cap and atomic-write discipline as
/// [`write_bundle_into`]; the sidecar is written LAST so a crash leaves at
/// most orphan frames (swept by GC), never a complete-looking bundle.
#[allow(dead_code)] // called by the video upscale route once wired; exercised by tests
pub fn write_video_upscale_bundle(
    data_dir: &Path,
    inputs: &BundleInputs,
    frames: &[Vec<u8>],
    elapsed_ms: u64,
) -> Result<PathBuf, String> {
    if frames.is_empty() {
        return Err("video upscale bundle needs at least one frame".to_owned());
    }
    let total = frames.iter().fold(0u64, |sum, frame| {
        sum.saturating_add(u64::try_from(frame.len()).unwrap_or(u64::MAX))
    });
    if total > media_manifest::MAX_BUNDLE_BYTES {
        return Err(format!(
            "video bundle ({total} bytes) exceeds cap of {} bytes — rejected, not truncated",
            media_manifest::MAX_BUNDLE_BYTES
        ));
    }
    let dir = data_dir.join("jobs").join(ulid::Ulid::new().to_string());
    fs::create_dir_all(&dir)
        .map_err(|e| format!("cannot create job dir {}: {e}", dir.display()))?;
    let mut names = Vec::with_capacity(frames.len());
    for (index, frame) in frames.iter().enumerate() {
        let name = format!("frame_{index:04}.png");
        write_atomic(&dir, &name, frame)?;
        names.push(name);
    }
    let video = inputs.hires.as_ref().and_then(|hires| hires.video.as_ref());
    let sidecar = serde_json::json!({
        "mode": "video_upscale",
        "frame_count": frames.len(),
        "fps": video.map(|video| video.fps),
        "size": format!("{}x{}", inputs.width, inputs.height),
        "model_slug": inputs.model_slug,
        "backend_id": inputs.backend_id,
        "hires": inputs.hires,
        "annotations": inputs.annotations,
        "frames": names,
        "inputs_sha256": determinism::bundle_record_hash(inputs),
        "elapsed_ms": elapsed_ms,
    });
    write_atomic(
        &dir,
        "timeline.json",
        serde_json::to_string_pretty(&sidecar)
            .map_err(|e| format!("cannot encode timeline.json: {e}"))?
            .as_bytes(),
    )?;
    Ok(dir)
}

/// `record_for_slug` maps a slug to a curated row through a catalog's
/// slug/file-name pairs. Bundle writers have no `AppConfig`, so build that
/// map from the checked-in curated manifest — the authoritative list of
/// license rows — rather than from a scan snapshot.
fn license_catalog() -> honkbox_api_types::ModelCatalog {
    use honkbox_api_types::{ModelCapabilities, ModelCatalogEntry};
    honkbox_api_types::ModelCatalog {
        object: "list".to_owned(),
        data: crate::catalog::manifest()
            .iter()
            .map(|row| ModelCatalogEntry {
                provenance: None,
                aliases: Vec::new(),
                modality: honkbox_api_types::ModelModalities::empty(),
                id: row.id.clone(),
                slug: row.id.clone(),
                kind: row.kind,
                owned_by: "curated".to_owned(),
                context_length: None,
                max_output: None,
                thinking: false,
                tool_calling: false,
                modalities: Vec::new(),
                capabilities: ModelCapabilities::for_kind(row.kind),
                category: "curated".to_owned(),
                path: row.file.clone(),
                bytes: 0,
                metadata: None,
                components: Vec::new(),
            })
            .collect(),
    }
}

/// Sidecar license provenance from the same curated rows capabilities
/// publish. Null when the slug has no curated record — never fabricated.
fn model_license_record(slug: &str) -> Option<serde_json::Value> {
    crate::catalog::licenses::record_for_slug(slug, &license_catalog()).map(|record| {
        let non_commercial = record.commercial_terms == "non-commercial";
        serde_json::json!({
            "license": record.license,
            "license_url": record.license_url,
            "territory": record.territory,
            "commercial_terms": record.commercial_terms,
            "gated": record.gated,
            "source_url": record.source_url,
            "sha256": record.sha256,
            "attribution_text": record.attribution_text,
            "non_commercial": non_commercial,
        })
    })
}

/// CC0 pack license rows recorded by the asset-pack fetch job. Read from
/// `<data_dir>/asset-packs` rather than a global registry: every bundle
/// manifest carries the same rows the fetch wrote, joined on sha256. QAL
/// rows can never be present — the fetch guard refuses them before write.
fn pack_license_rows(bundle_dir: &Path) -> Vec<serde_json::Value> {
    let Some(data_dir) = bundle_dir.parent().and_then(Path::parent) else {
        return Vec::new();
    };
    let Ok(entries) = fs::read_dir(data_dir.join("asset-packs")) else {
        return Vec::new();
    };
    let mut rows: Vec<serde_json::Value> = entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            if !path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.ends_with(".license.json"))
            {
                return None;
            }
            let raw = fs::read_to_string(path).ok()?;
            let row: serde_json::Value = serde_json::from_str(&raw).ok()?;
            // Defense in depth: a stray row never bundles a QAL pack.
            if row["license"].as_str() == Some("QAL-1.0") {
                return None;
            }
            Some(row)
        })
        .collect();
    rows.sort_by(|a, b| {
        a["pack_id"]
            .as_str()
            .unwrap_or_default()
            .cmp(b["pack_id"].as_str().unwrap_or_default())
    });
    rows
}

/// Write the bundle files into an existing `dir` (split out for tests).
#[allow(dead_code)] // test seam; harnesses compile without it
pub fn write_bundle_into(
    dir: &Path,
    inputs: &BundleInputs,
    image_bytes: &[u8],
    elapsed_ms: u64,
) -> Result<(), String> {
    write_bundle_into_with_media(
        dir,
        inputs,
        image_bytes,
        elapsed_ms,
        &BundleMediaMeta::default(),
        None,
    )
}

/// Write an image generation/edit bundle into an existing `dir`, preserving
/// any separate lossless PNG master before publishing `manifest.json` LAST.
pub fn write_bundle_into_with_media(
    dir: &Path,
    inputs: &BundleInputs,
    image_bytes: &[u8],
    elapsed_ms: u64,
    media: &BundleMediaMeta<'_>,
    policy: Option<&policy_decisions::PolicyPointer>,
) -> Result<(), String> {
    let master_bytes = if inputs.format == honkbox_sd_core::OutputFormat::Jpeg {
        media.master_png
    } else {
        None
    };
    let total_bytes = (image_bytes.len() as u64)
        .checked_add(master_bytes.map_or(0u64, |b| b.len() as u64))
        .ok_or_else(|| "image bundle byte total overflow".to_owned())?;
    if total_bytes > media_manifest::MAX_BUNDLE_BYTES {
        return Err(format!(
            "image bundle ({total_bytes} bytes) exceeds cap of {} bytes — rejected, not truncated",
            media_manifest::MAX_BUNDLE_BYTES
        ));
    }
    if let Some(png) = master_bytes {
        write_atomic(dir, "master_00.png", png)?;
    }
    write_bundle_variant(
        dir,
        inputs,
        image_bytes,
        elapsed_ms,
        0,
        image_metadata::MANIFEST_NAME,
        None,
        policy,
    )?;
    let manifest = build_image_media_manifest(inputs, image_bytes, master_bytes, media);
    let manifest_bytes = manifest.to_canonical_bytes()?;
    write_atomic(dir, "manifest.json", &manifest_bytes)?;
    Ok(())
}

/// Whether encoded image bytes already carry the honkbox generation record
/// embed transform (PNG text/XMP or JPEG/WebP EXIF description).
fn has_generation_metadata(bytes: &[u8]) -> bool {
    [
        b"honkbox_generation_record".as_slice(),
        b"Honkbox generation provenance".as_slice(),
    ]
    .into_iter()
    .any(|marker| bytes.windows(marker.len()).any(|window| window == marker))
}

/// Parse PNG width/height from the IHDR chunk without decoding pixels.
fn png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.get(..8) != Some(b"\x89PNG\r\n\x1a\n") || bytes.get(12..16) != Some(b"IHDR") {
        return None;
    }
    let width = u32::from_be_bytes(bytes.get(16..20)?.try_into().ok()?);
    let height = u32::from_be_bytes(bytes.get(20..24)?.try_into().ok()?);
    (width > 0 && height > 0).then_some((width, height))
}

fn push_metadata_transform(
    transforms: &mut Vec<media_manifest::ManifestTransform>,
    format: &str,
    scope: &str,
) {
    let mut params = std::collections::BTreeMap::new();
    params.insert("format".to_owned(), serde_json::json!(format));
    params.insert(
        "record_type".to_owned(),
        serde_json::json!("honkbox.generation/1"),
    );
    params.insert("scope".to_owned(), serde_json::json!(scope));
    let transform = media_manifest::ManifestTransform {
        op: "embed_metadata".to_owned(),
        tool: "honkbox-server".to_owned(),
        tool_version: env!("CARGO_PKG_VERSION").to_owned(),
        params,
    };
    if !transforms.iter().any(|existing| *existing == transform) {
        transforms.push(transform);
    }
}
#[allow(clippy::too_many_lines)]
fn build_image_media_manifest(
    inputs: &BundleInputs,
    image_bytes: &[u8],
    master_png: Option<&[u8]>,
    media: &BundleMediaMeta<'_>,
) -> media_manifest::MediaManifest {
    use media_manifest::{
        ArtifactRole, DerivedFrom, MEDIA_MANIFEST_SCHEMA, ManifestArtifact, ManifestColor,
        ManifestSource, ManifestTool, ManifestTransform, MediaManifest, sha256_hex,
    };
    let final_name = format!("final_00.{}", inputs.format.extension());
    let mut artifacts = Vec::new();
    let mut transforms = Vec::new();
    if !image_bytes.is_empty() {
        let final_sha = sha256_hex(image_bytes);
        if let Some(png) = master_png {
            let master_sha = sha256_hex(png);
            artifacts.push(ManifestArtifact {
                name: "master_00.png".to_owned(),
                role: ArtifactRole::Master,
                kind: "image".to_owned(),
                format: "png".to_owned(),
                bytes: png.len() as u64,
                sha256: master_sha.clone(),
                artifact_id: media.master_artifact_id.map(str::to_owned),
                derived_from: None,
                lossless: true,
            });
            artifacts.push(ManifestArtifact {
                name: final_name,
                role: ArtifactRole::DerivedFinal,
                kind: "image".to_owned(),
                format: inputs.format.name().to_owned(),
                bytes: image_bytes.len() as u64,
                sha256: final_sha,
                artifact_id: media.final_artifact_id.map(str::to_owned),
                derived_from: Some(DerivedFrom {
                    name: "master_00.png".to_owned(),
                    sha256: master_sha,
                }),
                lossless: false,
            });
            let mut params = std::collections::BTreeMap::new();
            params.insert("format".to_owned(), serde_json::json!(inputs.format.name()));
            params.insert(
                "quality".to_owned(),
                serde_json::json!(
                    media
                        .jpeg_quality
                        .unwrap_or(honkbox_sd_core::DEFAULT_JPEG_QUALITY)
                ),
            );
            params.insert("lossless".to_owned(), serde_json::json!(false));
            transforms.push(ManifestTransform {
                op: "encode_container".to_owned(),
                tool: "honkbox-sd-core".to_owned(),
                tool_version: env!("CARGO_PKG_VERSION").to_owned(),
                params,
            });
        } else {
            let lossless = inputs.format != honkbox_sd_core::OutputFormat::Jpeg;
            let shared_id = media.final_artifact_id.map(str::to_owned);
            artifacts.push(ManifestArtifact {
                name: final_name.clone(),
                role: ArtifactRole::Master,
                kind: "image".to_owned(),
                format: inputs.format.name().to_owned(),
                bytes: image_bytes.len() as u64,
                sha256: final_sha.clone(),
                artifact_id: shared_id.clone(),
                derived_from: None,
                lossless,
            });
            artifacts.push(ManifestArtifact {
                name: final_name,
                role: ArtifactRole::DerivedFinal,
                kind: "image".to_owned(),
                format: inputs.format.name().to_owned(),
                bytes: image_bytes.len() as u64,
                sha256: final_sha,
                artifact_id: shared_id,
                derived_from: None,
                lossless,
            });
            if inputs.format == honkbox_sd_core::OutputFormat::Webp {
                let mut params = std::collections::BTreeMap::new();
                params.insert("format".to_owned(), serde_json::json!("webp"));
                params.insert("lossless".to_owned(), serde_json::json!(true));
                transforms.push(ManifestTransform {
                    op: "encode_container".to_owned(),
                    tool: "honkbox-sd-core".to_owned(),
                    tool_version: env!("CARGO_PKG_VERSION").to_owned(),
                    params,
                });
            }
        }
    }
    if has_generation_metadata(image_bytes) {
        push_metadata_transform(&mut transforms, inputs.format.name(), "final");
    }
    let mut sources = vec![
        ManifestSource {
            kind: "prompt".to_owned(),
            name: "prompt".to_owned(),
            sha256: Some(sha256_hex(inputs.prompt.as_bytes())),
            artifact_id: None,
        },
        ManifestSource {
            kind: "model".to_owned(),
            name: inputs.model_slug.clone(),
            sha256: inputs.model_sha256.clone(),
            artifact_id: None,
        },
    ];
    if let Some(init_sha) = media.init_image_sha256 {
        sources.push(ManifestSource {
            kind: "init_image".to_owned(),
            name: "init_image".to_owned(),
            sha256: Some(init_sha.to_owned()),
            artifact_id: None,
        });
    }
    if let Some(mask_sha) = &inputs.mask_sha256 {
        sources.push(ManifestSource {
            kind: "mask_image".to_owned(),
            name: "mask_image".to_owned(),
            sha256: Some(mask_sha.clone()),
            artifact_id: None,
        });
    }
    let alpha = if inputs.format == honkbox_sd_core::OutputFormat::Jpeg {
        "dropped"
    } else {
        "straight"
    };
    MediaManifest {
        schema: MEDIA_MANIFEST_SCHEMA.to_owned(),
        artifacts,
        sources,
        transforms,
        tool: ManifestTool {
            honkbox_version: env!("CARGO_PKG_VERSION").to_owned(),
            backend_id: inputs.backend_id.to_owned(),
            engine_version: inputs.engine_version.map(str::to_owned),
            encoder: "honkbox-sd-core".to_owned(),
        },
        color: Some(ManifestColor {
            pixel_encoding: "rgba8".to_owned(),
            alpha: alpha.to_owned(),
            hdr: false,
            scene_linear: false,
            transfer_function: None,
            icc_sha256: None,
        }),
        audio: None,
        measurements: Vec::new(),
        processing: Vec::new(),
    }
}

/// One numbered variant in a job bundle. Index 0 keeps the historical
/// `final_00.*` names; the manifest name is per-variant in batch mode so a
/// later cell cannot overwrite an earlier cell's provenance.
#[allow(clippy::too_many_arguments)]
fn write_bundle_variant(
    dir: &Path,
    inputs: &BundleInputs,
    image_bytes: &[u8],
    elapsed_ms: u64,
    index: usize,
    manifest_name: &str,
    grid_cell: Option<&serde_json::Value>,
    policy: Option<&policy_decisions::PolicyPointer>,
) -> Result<(), String> {
    let size = format!("{}x{}", inputs.width, inputs.height);
    let stem = format!("final_{index:02}");
    let art = format!("{stem}.{}", inputs.format.extension());
    // Canonical input key (TASK-determinism-contract): the L0
    // reproducibility handle over everything recorded below. Two runs of
    // the same request carry the same value; volatile per-run state (ULID
    // dir name, elapsed_ms) is excluded by the canonical form.
    let inputs_sha256 = determinism::bundle_record_hash(inputs);
    let model_license = model_license_record(&inputs.model_slug);
    let pack_licenses = pack_license_rows(dir);
    let mut sidecar = serde_json::json!({
        "prompt": inputs.prompt,
        "seed": inputs.seed,
        "steps": inputs.steps,
        "sampler": inputs.sampler,
        "executed_kernel": inputs.executed_kernel,
        "scheduler": inputs.scheduler,
        "cfg_scale": inputs.cfg_scale,
        "negative_prompt": inputs.negative_prompt.clone().unwrap_or_default(),
        "size": size,
        "model_slug": inputs.model_slug,
        "format": inputs.format.name(),
        "backend_id": inputs.backend_id,
        "determinism_profile": determinism::profile_for_sd_backend(inputs.backend_id).label(),
        "model_sha256": inputs.model_sha256,
        "engine_version": inputs.engine_version,
        "model_license": model_license,
        "pack_licenses": pack_licenses,
        "loras": inputs.loras,
        "strength": inputs.strength,
        "mask_mode": inputs.mask_mode,
        "mask_sha256": inputs.mask_sha256,
        "checkpoint_base_model": inputs.checkpoint_base_model,
        "recipe": inputs.recipe,
        "hires": inputs.hires,
        "annotations": inputs.annotations,
        "policy_decisions": policy,
        "inputs_sha256": inputs_sha256,
        "elapsed_ms": elapsed_ms,
    });
    if let Some(cell) = grid_cell {
        sidecar["grid_cell"] = cell.clone();
    }
    // F5: commit the artifact and provenance manifest BEFORE the sidecar.
    // A crash mid-bundle then leaves at most orphan files (swept by GC),
    // never a sidecar that makes a half-written bundle look complete.
    write_atomic(dir, &art, image_bytes)?;
    if !image_bytes.is_empty() {
        let mut manifest = image_metadata::unsigned_manifest(inputs);
        if let Some(pointer) = policy
            && let Some(assertions) = manifest
                .get_mut("assertions")
                .and_then(serde_json::Value::as_array_mut)
        {
            assertions.push(serde_json::json!({
                "label": "honkbox.policy_decisions",
                "data": pointer,
            }));
        }
        write_atomic(
            dir,
            manifest_name,
            serde_json::to_vec_pretty(&manifest)
                .map_err(|e| format!("cannot encode {manifest_name}: {e}"))?
                .as_slice(),
        )?;
    }
    let sidecar_name = format!("{stem}.json");
    write_atomic(
        dir,
        &sidecar_name,
        serde_json::to_string_pretty(&sidecar)
            .map_err(|e| format!("cannot encode {sidecar_name}: {e}"))?
            .as_bytes(),
    )?;
    Ok(())
}

/// Write one batch (N variants plus one bounded contact sheet) into a
/// single job bundle. Variant `i` lands at `final_{i:02}.*`; the sheet is
/// committed with a sidecar naming every variant (failed cells included).
#[allow(dead_code)] // called by other crates; harnesses may compile without it
pub fn write_batch_bundle(
    data_dir: &Path,
    inputs: &[BundleInputs],
    images: &[Vec<u8>],
    indices: &[u32],
    sheet: &[u8],
    elapsed_ms: u64,
) -> Result<PathBuf, String> {
    write_batch_bundle_with_meta(
        data_dir, inputs, images, indices, sheet, elapsed_ms, None, None, None,
    )
}

/// Write one batch or grid sweep (N variants plus one bounded contact sheet)
/// into a single job bundle, attaching optional per-cell `grid_cell` and
/// sheet-level `grid_sweep` provenance records to their sidecars.
#[allow(clippy::too_many_arguments)]
pub fn write_batch_bundle_with_meta(
    data_dir: &Path,
    inputs: &[BundleInputs],
    images: &[Vec<u8>],
    indices: &[u32],
    sheet: &[u8],
    elapsed_ms: u64,
    cell_extras: Option<&[serde_json::Value]>,
    sheet_grid_meta: Option<&serde_json::Value>,
    policy: Option<&mut policy_decisions::PolicyDecisionLog>,
) -> Result<PathBuf, String> {
    write_batch_bundle_with_media(
        data_dir,
        inputs,
        images,
        indices,
        sheet,
        elapsed_ms,
        cell_extras,
        sheet_grid_meta,
        &BatchBundleMedia::default(),
        policy,
    )
}

/// Write one batch or grid sweep with optional per-variant lossless PNG
/// masters, promoted artifact ids and a `manifest.json` published LAST.
#[allow(clippy::too_many_arguments)]
pub fn write_batch_bundle_with_media(
    data_dir: &Path,
    inputs: &[BundleInputs],
    images: &[Vec<u8>],
    indices: &[u32],
    sheet: &[u8],
    elapsed_ms: u64,
    cell_extras: Option<&[serde_json::Value]>,
    sheet_grid_meta: Option<&serde_json::Value>,
    media: &BatchBundleMedia<'_>,
    mut policy: Option<&mut policy_decisions::PolicyDecisionLog>,
) -> Result<PathBuf, String> {
    for (label, len) in [
        ("master_pngs", media.master_pngs.len()),
        ("final_artifact_ids", media.final_artifact_ids.len()),
        ("master_artifact_ids", media.master_artifact_ids.len()),
    ] {
        if len != 0 && len != images.len() {
            return Err(format!(
                "batch media {label} count {len} does not match {} images",
                images.len()
            ));
        }
    }
    let master_pngs: Vec<Option<&[u8]>> = images
        .iter()
        .enumerate()
        .map(|(position, _)| media.master_pngs.get(position).copied().flatten())
        .collect();
    let final_total = images.iter().try_fold(0u64, |sum, bytes| {
        sum.checked_add(u64::try_from(bytes.len()).unwrap_or(u64::MAX))
    });
    let master_total = master_pngs.iter().flatten().try_fold(0u64, |sum, png| {
        sum.checked_add(u64::try_from(png.len()).unwrap_or(u64::MAX))
    });
    let total_bytes = final_total
        .and_then(|sum| master_total.and_then(|masters| sum.checked_add(masters)))
        .and_then(|sum| sum.checked_add(u64::try_from(sheet.len()).unwrap_or(u64::MAX)))
        .ok_or_else(|| "batch bundle byte total overflow".to_owned())?;
    if total_bytes > media_manifest::MAX_BUNDLE_BYTES {
        return Err(format!(
            "batch bundle ({total_bytes} bytes) exceeds cap of {} bytes — rejected, not truncated",
            media_manifest::MAX_BUNDLE_BYTES
        ));
    }

    let dir = data_dir.join("jobs").join(ulid::Ulid::new().to_string());
    fs::create_dir_all(&dir)
        .map_err(|e| format!("cannot create job dir {}: {e}", dir.display()))?;
    if let Some(log) = policy.as_deref_mut() {
        policy_decisions::attach_to_bundle(&dir, log)?;
    }
    let pointer = policy.as_deref().and_then(|log| log.pointer());
    for (position, ((input, bytes), index)) in inputs.iter().zip(images).zip(indices).enumerate() {
        // Failed variants leave gaps: keep the original slot number in the
        // filename so a cell stays attributable to its request position.
        let slot = usize::try_from(*index).unwrap_or(position);
        if input.format == honkbox_sd_core::OutputFormat::Jpeg
            && let Some(png) = master_pngs.get(position).copied().flatten()
        {
            write_atomic(&dir, &format!("master_{slot:02}.png"), png)?;
        }
        let manifest = format!("final_{slot:02}_c2pa_manifest.json");
        let cell_extra = cell_extras.and_then(|extras| extras.get(position));
        write_bundle_variant(
            &dir,
            input,
            bytes,
            elapsed_ms,
            slot,
            &manifest,
            cell_extra,
            pointer.as_ref(),
        )?;
    }
    if !sheet.is_empty() {
        write_atomic(&dir, "contact_sheet.png", sheet)?;
        let mut record = serde_json::json!({
            "kind": "contact_sheet",
            "variants": inputs.iter().zip(indices).map(|(input, index)| {
                serde_json::json!({
                    "index": index,
                    "seed": input.seed,
                    "artifact": format!("final_{index:02}.{}", input.format.extension()),
                })
            }).collect::<Vec<_>>(),
        });
        if let Some(grid) = sheet_grid_meta {
            record["grid_sweep"] = grid.clone();
        }
        write_atomic(
            &dir,
            "contact_sheet.json",
            serde_json::to_vec_pretty(&record)
                .map_err(|e| format!("cannot encode contact_sheet.json: {e}"))?
                .as_slice(),
        )?;
    }
    let manifest = build_batch_media_manifest(inputs, images, indices, &master_pngs, media, sheet);
    let manifest_bytes = manifest.to_canonical_bytes()?;
    write_atomic(&dir, "manifest.json", &manifest_bytes)?;
    Ok(dir)
}

#[allow(clippy::too_many_lines)]
fn build_batch_media_manifest(
    inputs: &[BundleInputs],
    images: &[Vec<u8>],
    indices: &[u32],
    master_pngs: &[Option<&[u8]>],
    media: &BatchBundleMedia<'_>,
    sheet: &[u8],
) -> media_manifest::MediaManifest {
    use media_manifest::{
        ArtifactRole, DerivedFrom, MEDIA_MANIFEST_SCHEMA, ManifestArtifact, ManifestColor,
        ManifestSource, ManifestTool, ManifestTransform, MediaManifest, sha256_hex,
    };
    fn push_unique_transform(
        transforms: &mut Vec<ManifestTransform>,
        transform: ManifestTransform,
    ) {
        if !transforms.iter().any(|existing| *existing == transform) {
            transforms.push(transform);
        }
    }
    fn push_unique_source(sources: &mut Vec<ManifestSource>, source: ManifestSource) {
        if !sources.iter().any(|existing| *existing == source) {
            sources.push(source);
        }
    }
    let mut artifacts = Vec::new();
    let mut transforms: Vec<ManifestTransform> = Vec::new();
    for (position, (input, bytes)) in inputs.iter().zip(images).enumerate() {
        let slot = indices
            .get(position)
            .and_then(|index| usize::try_from(*index).ok())
            .unwrap_or(position);
        let final_name = format!("final_{slot:02}.{}", input.format.extension());
        let final_sha = sha256_hex(bytes);
        let final_id = media
            .final_artifact_ids
            .get(position)
            .copied()
            .flatten()
            .map(str::to_owned);
        let master_png = (input.format == honkbox_sd_core::OutputFormat::Jpeg)
            .then(|| master_pngs.get(position).copied().flatten())
            .flatten();
        if let Some(png) = master_png {
            let master_name = format!("master_{slot:02}.png");
            let master_sha = sha256_hex(png);
            artifacts.push(ManifestArtifact {
                name: master_name.clone(),
                role: ArtifactRole::Master,
                kind: "image".to_owned(),
                format: "png".to_owned(),
                bytes: u64::try_from(png.len()).unwrap_or(u64::MAX),
                sha256: master_sha.clone(),
                artifact_id: media
                    .master_artifact_ids
                    .get(position)
                    .copied()
                    .flatten()
                    .map(str::to_owned),
                derived_from: None,
                lossless: true,
            });
            artifacts.push(ManifestArtifact {
                name: final_name,
                role: ArtifactRole::DerivedFinal,
                kind: "image".to_owned(),
                format: input.format.name().to_owned(),
                bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                sha256: final_sha,
                artifact_id: final_id,
                derived_from: Some(DerivedFrom {
                    name: master_name,
                    sha256: master_sha,
                }),
                lossless: false,
            });
            let mut params = std::collections::BTreeMap::new();
            params.insert("format".to_owned(), serde_json::json!(input.format.name()));
            params.insert(
                "quality".to_owned(),
                serde_json::json!(
                    media
                        .jpeg_quality
                        .unwrap_or(honkbox_sd_core::DEFAULT_JPEG_QUALITY)
                ),
            );
            params.insert("lossless".to_owned(), serde_json::json!(false));
            push_unique_transform(
                &mut transforms,
                ManifestTransform {
                    op: "encode_container".to_owned(),
                    tool: "honkbox-sd-core".to_owned(),
                    tool_version: env!("CARGO_PKG_VERSION").to_owned(),
                    params,
                },
            );
        } else if input.format != honkbox_sd_core::OutputFormat::Jpeg {
            let shared_id = final_id;
            artifacts.push(ManifestArtifact {
                name: final_name.clone(),
                role: ArtifactRole::Master,
                kind: "image".to_owned(),
                format: input.format.name().to_owned(),
                bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                sha256: final_sha.clone(),
                artifact_id: shared_id.clone(),
                derived_from: None,
                lossless: true,
            });
            artifacts.push(ManifestArtifact {
                name: final_name,
                role: ArtifactRole::DerivedFinal,
                kind: "image".to_owned(),
                format: input.format.name().to_owned(),
                bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                sha256: final_sha,
                artifact_id: shared_id,
                derived_from: None,
                lossless: true,
            });
            if input.format == honkbox_sd_core::OutputFormat::Webp {
                let mut params = std::collections::BTreeMap::new();
                params.insert("format".to_owned(), serde_json::json!("webp"));
                params.insert("lossless".to_owned(), serde_json::json!(true));
                push_unique_transform(
                    &mut transforms,
                    ManifestTransform {
                        op: "encode_container".to_owned(),
                        tool: "honkbox-sd-core".to_owned(),
                        tool_version: env!("CARGO_PKG_VERSION").to_owned(),
                        params,
                    },
                );
            }
        } else {
            // A JPEG final without a retained PNG master is still only a
            // lossy derived final; never label it a master.
            artifacts.push(ManifestArtifact {
                name: final_name,
                role: ArtifactRole::DerivedFinal,
                kind: "image".to_owned(),
                format: input.format.name().to_owned(),
                bytes: u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                sha256: final_sha,
                artifact_id: final_id,
                derived_from: None,
                lossless: false,
            });
            let mut params = std::collections::BTreeMap::new();
            params.insert("format".to_owned(), serde_json::json!("jpeg"));
            params.insert(
                "quality".to_owned(),
                serde_json::json!(
                    media
                        .jpeg_quality
                        .unwrap_or(honkbox_sd_core::DEFAULT_JPEG_QUALITY)
                ),
            );
            params.insert("lossless".to_owned(), serde_json::json!(false));
            push_unique_transform(
                &mut transforms,
                ManifestTransform {
                    op: "encode_container".to_owned(),
                    tool: "honkbox-sd-core".to_owned(),
                    tool_version: env!("CARGO_PKG_VERSION").to_owned(),
                    params,
                },
            );
        }
        if has_generation_metadata(bytes) {
            push_metadata_transform(&mut transforms, input.format.name(), "final");
        }
    }
    let mut sheet_sources = Vec::new();
    if !sheet.is_empty() {
        for (position, (input, bytes)) in inputs.iter().zip(images).enumerate() {
            let slot = indices
                .get(position)
                .and_then(|index| usize::try_from(*index).ok())
                .unwrap_or(position);
            sheet_sources.push(ManifestSource {
                kind: "contact_sheet_input".to_owned(),
                name: format!("final_{slot:02}.{}", input.format.extension()),
                sha256: Some(sha256_hex(bytes)),
                artifact_id: media
                    .final_artifact_ids
                    .get(position)
                    .copied()
                    .flatten()
                    .map(str::to_owned),
            });
        }
        let derived_from = if images.len() == 1 && inputs.len() == 1 {
            let slot = indices
                .first()
                .and_then(|index| usize::try_from(*index).ok())
                .unwrap_or(0);
            Some(DerivedFrom {
                name: format!("final_{slot:02}.{}", inputs[0].format.extension()),
                sha256: sha256_hex(&images[0]),
            })
        } else {
            Some(DerivedFrom {
                name: "unknown".to_owned(),
                sha256: String::new(),
            })
        };
        artifacts.push(ManifestArtifact {
            name: "contact_sheet.png".to_owned(),
            role: ArtifactRole::DerivedFinal,
            kind: "image".to_owned(),
            format: "png".to_owned(),
            bytes: u64::try_from(sheet.len()).unwrap_or(u64::MAX),
            sha256: sha256_hex(sheet),
            artifact_id: media.sheet_artifact_id.map(str::to_owned),
            derived_from,
            lossless: false,
        });
        let mut params = std::collections::BTreeMap::new();
        params.insert("thumb_px".to_owned(), serde_json::json!(128));
        if let Some((width, height)) = png_dimensions(sheet) {
            let columns = width / 128;
            let rows = height / 128;
            params.insert("width".to_owned(), serde_json::json!(width));
            params.insert("height".to_owned(), serde_json::json!(height));
            params.insert("columns".to_owned(), serde_json::json!(columns));
            params.insert("rows".to_owned(), serde_json::json!(rows));
            let total = u64::from(columns) * u64::from(rows);
            let filled = u64::try_from(images.len()).unwrap_or(u64::MAX);
            params.insert("filled_cells".to_owned(), serde_json::json!(filled));
            params.insert(
                "blank_cells".to_owned(),
                serde_json::json!(total.saturating_sub(filled)),
            );
        }
        push_unique_transform(
            &mut transforms,
            ManifestTransform {
                op: "contact_sheet".to_owned(),
                tool: "honkbox-server".to_owned(),
                tool_version: env!("CARGO_PKG_VERSION").to_owned(),
                params,
            },
        );
        if has_generation_metadata(sheet) {
            push_metadata_transform(&mut transforms, "png", "contact_sheet");
        }
    }
    let mut sources: Vec<ManifestSource> = Vec::new();
    for input in inputs {
        push_unique_source(
            &mut sources,
            ManifestSource {
                kind: "prompt".to_owned(),
                name: "prompt".to_owned(),
                sha256: Some(sha256_hex(input.prompt.as_bytes())),
                artifact_id: None,
            },
        );
        push_unique_source(
            &mut sources,
            ManifestSource {
                kind: "model".to_owned(),
                name: input.model_slug.clone(),
                sha256: input.model_sha256.clone(),
                artifact_id: None,
            },
        );
        if let Some(mask_sha) = &input.mask_sha256 {
            push_unique_source(
                &mut sources,
                ManifestSource {
                    kind: "mask_image".to_owned(),
                    name: "mask_image".to_owned(),
                    sha256: Some(mask_sha.clone()),
                    artifact_id: None,
                },
            );
        }
    }
    for source in sheet_sources {
        push_unique_source(&mut sources, source);
    }
    let first = inputs.first();
    let alpha = if first.is_some_and(|input| input.format == honkbox_sd_core::OutputFormat::Jpeg) {
        "dropped"
    } else {
        "straight"
    };
    MediaManifest {
        schema: MEDIA_MANIFEST_SCHEMA.to_owned(),
        artifacts,
        sources,
        transforms,
        tool: ManifestTool {
            honkbox_version: env!("CARGO_PKG_VERSION").to_owned(),
            backend_id: first.map_or("", |input| input.backend_id).to_owned(),
            engine_version: first
                .and_then(|input| input.engine_version)
                .map(str::to_owned),
            encoder: "honkbox-sd-core".to_owned(),
        },
        color: first.map(|_| ManifestColor {
            pixel_encoding: "rgba8".to_owned(),
            alpha: alpha.to_owned(),
            hdr: false,
            scene_linear: false,
            transfer_function: None,
            icc_sha256: None,
        }),
        audio: None,
        measurements: Vec::new(),
        processing: Vec::new(),
    }
}
/// One recorded input of an image-ops job bundle (sidecar record): where
/// the bytes came from, what they hashed to, and — for registry-backed
/// inputs — the stable artifact id. Data-URI payloads are recorded by DIGEST
/// only; no payload bytes ever land in a sidecar.
#[derive(Debug, Clone, serde::Serialize)]
pub struct OpsInputRecord {
    /// Provenance label: `"data_uri"`, `"artifact:<bundle>/<index>"`, or
    /// `"artifact_id:<id>"`.
    pub source: String,
    /// SHA-256 hex digest of the decoded input bytes.
    pub sha256: String,
    /// The resolved artifact id when the input came from the registry.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub artifact_id: Option<String>,
    /// What became of the input's colour profile under the route's metadata
    /// policy: `preserved`, `stripped`, or `none` when it carried none
    /// (TASK-img-meta-preserve-forward).
    pub color_profile: &'static str,
}

/// One recorded output of an image-ops job bundle (sidecar record).
#[derive(Debug, Clone, serde::Serialize)]
pub struct OpsOutputRecord {
    /// File name within the bundle dir (e.g. `op_00.png`).
    pub file: String,
    /// SHA-256 hex digest of the file bytes.
    pub sha256: String,
    /// Content-addressed id of the promoted bytes (stable after GC/name
    /// changes); the bundle file name alone is not a durable handle.
    pub artifact_id: String,
    /// Size of the promoted artifact, from `Registry::put_bytes`.
    pub bytes: u64,
}

/// Everything the image-ops bundle records about the command
/// (TASK-image-ops-job-route): command hash, per-input/output hashes,
/// tool version, attempts, outcome. No data-URI payload, no token, and no
/// full URL ever lands in a bundle.
#[derive(Debug, Clone)]
pub struct OpsBundleInputs {
    /// Op wire name (`resize`, `crop`, …).
    pub op: String,
    /// SHA-256 hex over the canonical command JSON (the retry-dedup key's
    /// hash: command + params + output format + compression).
    pub command_sha256: String,
    /// The request's idempotency key, verbatim.
    pub request_id: String,
    /// Registry job id (`jobs_registry`), copied into the bundle manifest.
    pub job_id: String,
    /// Caller identity, verbatim (`None` = not supplied).
    pub client: Option<String>,
    /// Per-input provenance + digests, in order.
    pub inputs: Vec<OpsInputRecord>,
    /// Output container.
    pub format: honkbox_sd_core::OutputFormat,
    /// Debug-only provenance parsed from admitted uploads; never execution input.
    pub annotations: Vec<BundleAnnotation>,
    /// The route's metadata policy as the sidecar records it (`strip`).
    pub metadata_policy: &'static str,
    /// SHA-256 of the ICC profile every output embeds; `None` when the
    /// outputs carry none, or not all the same one (the per-input truth is
    /// `inputs[].color_profile`).
    pub icc_sha256: Option<String>,
}

/// Write an image-ops job bundle under `<data_dir>/jobs/{ulid}/`; returns
/// the bundle dir. Same atomic-write discipline as [`write_bundle_into`]
/// (`.part` + fsync + rename) and the same GC lifecycle (`gc_jobs`).
///
/// Layout: one `op_XX.{ext}` file per output, `command.json` (the bounded
/// command — no payloads), `ops.json` (the sidecar: command hash,
/// input/output hashes, `seed: null` — pixel ops are seedless, the null
/// keeps the record shape uniform with generation bundles — tool version,
/// attempts, outcome), `run.log`, and `manifest.json` LAST. A bundle whose
/// manifest is missing is never a published result. `result.ora` and its
/// `ora.json` sidecar are additive: the flat outputs keep their exact bytes.
/// A raw SVG source (`source.svg`, when the batch rasterized one) is the
/// same kind of additive payload: written BEFORE the manifest and pointed
/// to from `ops.json` (`svg.file`/`svg.sha256`), so the published bundle
/// always carries the exact bytes its sidecar hashes.
///
/// Optional per-unit lossless PNG master for an image-ops bundle.
#[derive(Debug, Default, Clone, Copy)]
pub struct OpsMasterRecord<'a> {
    /// Separate lossless PNG master bytes when the requested final is lossy (JPEG).
    pub png_bytes: Option<&'a [u8]>,
    /// Content-addressed artifact id of the promoted master PNG, if any.
    pub artifact_id: Option<&'a str>,
    /// True when the input unit came from an EXR tonemapped preview.
    pub is_exr_input: bool,
}

#[allow(clippy::too_many_lines)]
fn build_ops_media_manifest(
    inputs: &OpsBundleInputs,
    outputs: &[OpsOutputRecord],
    masters: &[OpsMasterRecord<'_>],
    jpeg_quality: Option<u8>,
    ora: Option<&OraWriteResult>,
) -> media_manifest::MediaManifest {
    use media_manifest::{
        ArtifactRole, DerivedFrom, MEDIA_MANIFEST_SCHEMA, ManifestArtifact, ManifestColor,
        ManifestSource, ManifestTool, ManifestTransform, MediaManifest, sha256_hex,
    };
    let mut artifacts = Vec::new();
    let mut any_exr = false;
    for (index, record) in outputs.iter().enumerate() {
        let master = masters.get(index).copied().unwrap_or_default();
        if master.is_exr_input {
            any_exr = true;
        }
        if inputs.format == honkbox_sd_core::OutputFormat::Jpeg
            && let Some(png) = master.png_bytes
        {
            let master_name = format!("master_{index:02}.png");
            let master_sha = sha256_hex(png);
            artifacts.push(ManifestArtifact {
                name: master_name.clone(),
                role: ArtifactRole::Master,
                kind: "image".to_owned(),
                format: "png".to_owned(),
                bytes: png.len() as u64,
                sha256: master_sha.clone(),
                artifact_id: master.artifact_id.map(str::to_owned),
                derived_from: None,
                lossless: true,
            });
            artifacts.push(ManifestArtifact {
                name: record.file.clone(),
                role: ArtifactRole::DerivedFinal,
                kind: "image".to_owned(),
                format: inputs.format.name().to_owned(),
                bytes: record.bytes,
                sha256: record.sha256.clone(),
                artifact_id: Some(record.artifact_id.clone()),
                derived_from: Some(DerivedFrom {
                    name: master_name,
                    sha256: master_sha,
                }),
                lossless: false,
            });
        } else {
            let lossless = inputs.format != honkbox_sd_core::OutputFormat::Jpeg;
            artifacts.push(ManifestArtifact {
                name: record.file.clone(),
                role: ArtifactRole::Master,
                kind: "image".to_owned(),
                format: inputs.format.name().to_owned(),
                bytes: record.bytes,
                sha256: record.sha256.clone(),
                artifact_id: Some(record.artifact_id.clone()),
                derived_from: None,
                lossless,
            });
            artifacts.push(ManifestArtifact {
                name: record.file.clone(),
                role: ArtifactRole::DerivedFinal,
                kind: "image".to_owned(),
                format: inputs.format.name().to_owned(),
                bytes: record.bytes,
                sha256: record.sha256.clone(),
                artifact_id: Some(record.artifact_id.clone()),
                derived_from: None,
                lossless,
            });
        }
    }
    if let Some(ora) = ora {
        artifacts.push(ManifestArtifact {
            name: "result.ora".to_owned(),
            role: ArtifactRole::DerivedFinal,
            kind: "archive".to_owned(),
            format: "ora".to_owned(),
            bytes: ora.bytes.len() as u64,
            sha256: ora.sha256.clone(),
            artifact_id: Some(ora.sha256.clone()),
            derived_from: None,
            lossless: true,
        });
    }
    let sources = inputs
        .inputs
        .iter()
        .map(|record| ManifestSource {
            kind: "input_image".to_owned(),
            name: record.source.clone(),
            sha256: Some(record.sha256.clone()),
            artifact_id: record.artifact_id.clone(),
        })
        .collect();
    let mut transforms = Vec::new();
    if any_exr {
        let mut params = std::collections::BTreeMap::new();
        params.insert("hdr_master".to_owned(), serde_json::json!(false));
        transforms.push(ManifestTransform {
            op: "exr_tonemap_preview".to_owned(),
            tool: "honkbox-image-ops".to_owned(),
            tool_version: env!("CARGO_PKG_VERSION").to_owned(),
            params,
        });
    }
    let mut op_params = std::collections::BTreeMap::new();
    op_params.insert(
        "command_sha256".to_owned(),
        serde_json::json!(inputs.command_sha256),
    );
    transforms.push(ManifestTransform {
        op: inputs.op.clone(),
        tool: "honkbox-image-ops".to_owned(),
        tool_version: env!("CARGO_PKG_VERSION").to_owned(),
        params: op_params,
    });
    if inputs.format == honkbox_sd_core::OutputFormat::Jpeg {
        let mut params = std::collections::BTreeMap::new();
        params.insert("format".to_owned(), serde_json::json!("jpeg"));
        params.insert(
            "quality".to_owned(),
            serde_json::json!(jpeg_quality.unwrap_or(honkbox_sd_core::DEFAULT_JPEG_QUALITY)),
        );
        params.insert("lossless".to_owned(), serde_json::json!(false));
        transforms.push(ManifestTransform {
            op: "encode_container".to_owned(),
            tool: "honkbox-sd-core".to_owned(),
            tool_version: env!("CARGO_PKG_VERSION").to_owned(),
            params,
        });
    } else if inputs.format == honkbox_sd_core::OutputFormat::Webp {
        let mut params = std::collections::BTreeMap::new();
        params.insert("format".to_owned(), serde_json::json!("webp"));
        params.insert("lossless".to_owned(), serde_json::json!(true));
        transforms.push(ManifestTransform {
            op: "encode_container".to_owned(),
            tool: "honkbox-sd-core".to_owned(),
            tool_version: env!("CARGO_PKG_VERSION").to_owned(),
            params,
        });
    }
    let alpha = if inputs.format == honkbox_sd_core::OutputFormat::Jpeg {
        "dropped"
    } else {
        "straight"
    };
    MediaManifest {
        schema: MEDIA_MANIFEST_SCHEMA.to_owned(),
        artifacts,
        sources,
        transforms,
        tool: ManifestTool {
            honkbox_version: env!("CARGO_PKG_VERSION").to_owned(),
            backend_id: "honkbox-image-ops".to_owned(),
            engine_version: Some("image-rs".to_owned()),
            encoder: "honkbox-sd-core".to_owned(),
        },
        color: Some(ManifestColor {
            pixel_encoding: "rgba8".to_owned(),
            alpha: alpha.to_owned(),
            hdr: false,
            scene_linear: false,
            transfer_function: None,
            icc_sha256: inputs.icc_sha256.clone(),
        }),
        audio: None,
        measurements: Vec::new(),
        processing: Vec::new(),
    }
}

#[allow(dead_code)] // called by other crates; harnesses compile without it
pub fn write_ops_bundle(
    data_dir: &Path,
    inputs: &OpsBundleInputs,
    outputs: &[OpsOutputRecord],
    output_bytes: &[&[u8]],
    elapsed_ms: u64,
) -> Result<PathBuf, String> {
    write_ops_bundle_with_masters(
        data_dir,
        inputs,
        outputs,
        output_bytes,
        &[],
        None,
        None,
        elapsed_ms,
    )
}

#[allow(clippy::too_many_lines)] // one linear write: masters, outputs, ORA, sidecars, manifest last
#[allow(clippy::too_many_arguments)] // one bundle writer keeps every output kind together
pub fn write_ops_bundle_with_masters(
    data_dir: &Path,
    inputs: &OpsBundleInputs,
    outputs: &[OpsOutputRecord],
    output_bytes: &[&[u8]],
    masters: &[OpsMasterRecord<'_>],
    jpeg_quality: Option<u8>,
    svg_source: Option<&[u8]>,
    elapsed_ms: u64,
) -> Result<PathBuf, String> {
    // F4: never let ops.json claim outputs that were not written. Check
    // before creating any dir so a mismatch leaves no partial bundle.
    if outputs.len() != output_bytes.len() {
        return Err(format!(
            "ops bundle output count mismatch: {} records but {} byte buffers",
            outputs.len(),
            output_bytes.len()
        ));
    }
    // The ORA is additive: build it BEFORE creating the job dir so a bad
    // image or a breached cap leaves no partial artifact behind.
    let ora = if output_bytes.is_empty() {
        None
    } else {
        Some(
            write_ora(output_bytes, &OraWriteLimits::default())
                .map_err(|err| format!("cannot write result.ora: {err}"))?,
        )
    };
    let manifest = build_ops_media_manifest(inputs, outputs, masters, jpeg_quality, ora.as_ref());
    let manifest_bytes = manifest.to_canonical_bytes()?;
    let ora_sidecar = ora.as_ref().map(|ora| {
        serde_json::json!({
            "file": "result.ora",
            "sha256": ora.sha256,
            "bytes": ora.bytes.len(),
            "width": ora.width,
            "height": ora.height,
            "layers": &ora.layers,
        })
    });
    // The raw SVG source sidecar (`source.svg`), when the batch rasterized
    // one: hashed here, written below BEFORE the manifest.
    let svg_sidecar = svg_source.map(|svg| {
        serde_json::json!({
            "file": "source.svg",
            "sha256": media_manifest::sha256_hex(svg),
            "bytes": svg.len(),
        })
    });
    let dir = data_dir.join("jobs").join(ulid::Ulid::new().to_string());
    fs::create_dir_all(&dir)
        .map_err(|e| format!("cannot create job dir {}: {e}", dir.display()))?;
    let command = serde_json::json!({
        "op": inputs.op,
        "output_format": inputs.format.name(),
        "request_id": inputs.request_id,
        "client": inputs.client,
    });
    let tool = serde_json::json!({
        "name": "honkbox-image-ops",
        "version": env!("CARGO_PKG_VERSION"),
        "engine": "image-rs",
    });
    let sidecar = serde_json::json!({
        "command_sha256": inputs.command_sha256,
        "request_id": inputs.request_id,
        "job_id": inputs.job_id,
        "op": inputs.op,
        "output_format": inputs.format.name(),
        "client": inputs.client,
        "metadata_policy": inputs.metadata_policy,
        "inputs": inputs.inputs,
        "annotations": inputs.annotations,
        "outputs": outputs,
        "ora": ora_sidecar,
        "svg": svg_sidecar,
        "determinism_profile": honkbox_api_types::DeterminismProfile::Contract.label(),
        "seed": serde_json::Value::Null,
        "tool": tool,
        "attempts": 1,
        "outcome": "done",
        "elapsed_ms": elapsed_ms,
    });
    let log = format!(
        "op={} outputs={} format={} client={:?}\ndone elapsed_ms={elapsed_ms}\n",
        inputs.op,
        outputs.len(),
        inputs.format.name(),
        inputs.client,
    );
    // Artifacts first (masters + finals + ORA), sidecars after; manifest LAST.
    if inputs.format == honkbox_sd_core::OutputFormat::Jpeg {
        for (index, master) in masters.iter().enumerate() {
            if let Some(png) = master.png_bytes {
                write_atomic(&dir, &format!("master_{index:02}.png"), png)?;
            }
        }
    }
    for (record, bytes) in outputs.iter().zip(output_bytes) {
        write_atomic(&dir, &record.file, bytes)?;
    }
    if let Some(ora) = &ora {
        write_atomic(&dir, "result.ora", &ora.bytes)?;
    }
    if let Some(svg) = svg_source {
        write_atomic(&dir, "source.svg", svg)?;
    }
    write_atomic(
        &dir,
        "command.json",
        serde_json::to_string_pretty(&command)
            .map_err(|e| format!("cannot encode command.json: {e}"))?
            .as_bytes(),
    )?;
    write_atomic(
        &dir,
        "ops.json",
        serde_json::to_string_pretty(&sidecar)
            .map_err(|e| format!("cannot encode ops.json: {e}"))?
            .as_bytes(),
    )?;
    if let Some(sidecar) = &ora_sidecar {
        write_atomic(
            &dir,
            "ora.json",
            serde_json::to_string_pretty(sidecar)
                .map_err(|e| format!("cannot encode ora.json: {e}"))?
                .as_bytes(),
        )?;
    }
    write_atomic(&dir, "run.log", log.as_bytes())?;
    write_atomic(&dir, "manifest.json", &manifest_bytes)?;
    Ok(dir)
}

/// Write `bytes` to `dir/name` via `<name>.part` + fsync + rename + directory
/// fsync. Public: every bundle writer commits the same way (the artifact
/// first, the sidecars after), so a crash never leaves a half-written file
/// that looks complete.
pub fn write_atomic(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    let tmp = dir.join(format!("{name}.part"));
    fs::write(&tmp, bytes).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    fsync_commit(dir, name, &tmp)
}

/// Copy `src` into `dir/name` via `<name>.part` + fsync + rename + directory
/// fsync; returns the copied byte count. Streamed, so a large artifact never
/// lands in memory.
pub fn copy_file_atomic(dir: &Path, name: &str, src: &Path) -> Result<u64, String> {
    let tmp = dir.join(format!("{name}.part"));
    let bytes = fs::copy(src, &tmp).map_err(|e| format!("cannot copy {}: {e}", src.display()))?;
    fsync_commit(dir, name, &tmp)?;
    Ok(bytes)
}

/// Flush the temp file, rename it into place, then flush the directory entry
/// so the rename itself survives a crash. A flush error before the rename
/// propagates (nothing was committed), but the directory flush runs only
/// after the rename succeeded, so its failure is logged, never propagated:
/// a committed artifact must never be reported as failed
/// (BUG-jobs-fsync-dir-windows). The directory flush itself is
/// `#[cfg(unix)]`-gated in [`sync_directory`] (directories are not openable
/// that way on Windows).
fn fsync_commit(dir: &Path, name: &str, tmp: &Path) -> Result<(), String> {
    fsync_commit_with(dir, name, tmp, sync_directory)
}

fn fsync_commit_with(
    dir: &Path,
    name: &str,
    tmp: &Path,
    dir_sync: fn(&Path) -> Result<(), String>,
) -> Result<(), String> {
    fs::File::open(tmp)
        .and_then(|file| file.sync_all())
        .map_err(|e| format!("cannot flush {name}: {e}"))?;
    fs::rename(tmp, dir.join(name)).map_err(|e| format!("cannot commit {name}: {e}"))?;
    if let Err(e) = dir_sync(dir) {
        warn!(
            "cannot flush {} after committing {name}: {e}",
            dir.display()
        );
    }
    Ok(())
}

/// Directory-entry flush. On Unix a directory can be opened and synced;
/// elsewhere (Windows) this is a no-op.
#[cfg(unix)]
fn sync_directory(dir: &Path) -> Result<(), String> {
    fs::File::open(dir)
        .and_then(|directory| directory.sync_all())
        .map_err(|e| format!("cannot flush {}: {e}", dir.display()))
}

#[cfg(not(unix))]
fn sync_directory(_dir: &Path) -> Result<(), String> {
    Ok(())
}
/// Directory-entry flush. On Unix a directory can be opened and synced;
/// elsewhere (Windows) this is a no-op.
#[cfg(unix)]
fn sync_directory(dir: &Path) -> Result<(), String> {
    fs::File::open(dir)
        .and_then(|directory| directory.sync_all())
        .map_err(|e| format!("cannot flush {}: {e}", dir.display()))
}
#[cfg(not(unix))]
fn sync_directory(_dir: &Path) -> Result<(), String> {
    Ok(())
}
/// Startup garbage collection over `<data_dir>/jobs` and the temp dir.
///
/// Removes: job dirs whose mtime is older than `max_age`; then, oldest
/// first, job dirs until the total bundle size is under `max_bytes`; stray
/// `*.part` files left by a crash mid-write; and stale scratch PNGs in the
/// honkbox tmp `sd-decode` / `sd-control` buckets (sd-cpp decode output and
/// the staged `ControlNet` image) older than `max_age`. Never fails:
/// problems log at `warn!` and GC continues; removals log at `debug!`.
/// `jobs_root: None` (unresolvable data dir) still sweeps the temp buckets.
pub fn gc_jobs(jobs_root: Option<&Path>, max_age: Duration, max_bytes: u64) {
    if let Some(root) = jobs_root {
        gc_dir(root, max_age, max_bytes);
        // Sidecar work dirs (`fizgig/<id>`) hold caches and resume state.
        // Sweep them with the same retention so a long training run's leftovers
        // cannot grow forever; each root has its own size cap.
        if let Some(base) = root.parent() {
            gc_dir(&base.join("fizgig"), max_age, max_bytes);
            // Recovery journals + stage evidence (`job-journal/`) age out
            // with the same retention: only TERMINAL records are removed
            // (with their evidence); Running/Interrupted records — which
            // own resume/recovery — are never touched.
            sweep_stale_journal_records(&base.join("job-journal"), max_age);
        }
    }
    sweep_stale_temp_pngs(max_age, SystemTime::now());
    sweep_stale_ocr_work_dirs_in(
        &honkbox_residency::tmp_root().join("ocr-tesseract"),
        max_age,
        SystemTime::now(),
    );
}

/// GC one jobs root (split out for tests): sweep stray root-level `*.part`
/// files, remove expired job dirs, evict oldest-first under the size cap,
/// and sweep `*.part` leftovers inside the surviving job dirs.
fn gc_dir(root: &Path, max_age: Duration, max_bytes: u64) {
    let now = SystemTime::now();
    sweep_parts_in(root);
    let mut total = 0u64;
    let mut dirs: Vec<(PathBuf, SystemTime, u64)> = Vec::new();
    match fs::read_dir(root) {
        Ok(entries) => {
            for entry in entries.flatten() {
                if !entry.file_type().is_ok_and(|t| t.is_dir()) {
                    continue;
                }
                let path = entry.path();
                let (mtime, size) = dir_stats(&path);
                let transient = entry.file_name().to_string_lossy().starts_with('.');
                if now.duration_since(mtime).unwrap_or(Duration::ZERO) > max_age {
                    if let Err(e) = fs::remove_dir_all(&path) {
                        warn!("gc: cannot remove {}: {e}", path.display());
                    } else {
                        debug!("gc: removed expired job dir {}", path.display());
                        note_gc_reclaim(GcReason::Expired, size);
                    }
                    continue;
                }
                // Fresh publish staging dirs share the jobs root but are not
                // job bundles: never charge them to retention or evict them
                // underneath a live rename. Expired ones were swept above.
                if transient {
                    continue;
                }
                total += size;
                dirs.push((path, mtime, size));
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => warn!("gc: cannot list {}: {e}", root.display()),
    }
    // Size cap: evict oldest-first until under cap.
    dirs.sort_by_key(|(_, mtime, _)| *mtime);
    for (path, _, size) in dirs {
        if total <= max_bytes {
            break;
        }
        if let Err(e) = fs::remove_dir_all(&path) {
            warn!("gc: cannot remove {}: {e}", path.display());
        } else {
            debug!("gc: evicted {} ({}) for size cap", path.display(), size);
            note_gc_reclaim(GcReason::SizeCap, size);
        }
        total -= size;
    }
    // Crash leftovers inside surviving bundles.
    if let Ok(entries) = fs::read_dir(root) {
        for entry in entries.flatten() {
            if entry.file_type().is_ok_and(|t| t.is_dir())
                && !entry.file_name().to_string_lossy().starts_with('.')
            {
                sweep_parts_in(&entry.path());
            }
        }
    }
}

/// Remove `*.part` files directly inside `dir` (crash leftovers that never
/// got renamed into place).
fn sweep_parts_in(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("part"))
        {
            let bytes = entry.metadata().map_or(0, |meta| meta.len());
            if let Err(e) = fs::remove_file(&path) {
                warn!("gc: cannot remove {}: {e}", path.display());
            } else {
                debug!("gc: swept stray part file {}", path.display());
                note_gc_reclaim(GcReason::PartSweep, bytes);
            }
        }
    }
}

/// Remove stale orphan `ocr-tesseract/<job-id>/` work dirs left behind when
/// the process died before `WorkDir`'s Drop ran. Only directories directly
/// under `ocr_root` are removed; files are ignored. Never touches anything
/// outside `ocr_root`.
fn sweep_stale_ocr_work_dirs_in(ocr_root: &Path, max_age: Duration, now: SystemTime) {
    let Ok(entries) = fs::read_dir(ocr_root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let (mtime, size) = dir_stats(&path);
        if now.duration_since(mtime).unwrap_or(Duration::ZERO) <= max_age {
            continue;
        }
        if let Err(e) = fs::remove_dir_all(&path) {
            warn!(
                "gc: cannot remove stale ocr work dir {}: {e}",
                path.display()
            );
        } else {
            debug!("gc: swept stale ocr work dir {}", path.display());
            note_gc_reclaim(GcReason::TempSweep, size);
        }
    }
}

/// Sweep stale TERMINAL journals under `<data_dir>/job-journal/`: a
/// `*.json` record whose `status` is `succeeded`/`failed`/`cancelled` and
/// whose mtime is older than `max_age` is removed together with its
/// `<job_id>.*.evidence` files (written beside it by `complete_stage`).
/// `running` and `interrupted` records are never touched — they own
/// resume/recovery — and an unparseable record is left in place. Never
/// fails: entries that cannot be removed are counted and logged at
/// `warn!`, the sweep continues.
fn sweep_stale_journal_records(journal_root: &Path, max_age: Duration) {
    const TERMINAL: [&str; 3] = ["succeeded", "failed", "cancelled"];
    let Ok(entries) = fs::read_dir(journal_root) else {
        return;
    };
    let now = SystemTime::now();
    let mut removed = 0usize;
    let mut failed = 0usize;
    for entry in entries.flatten() {
        let path = entry.path();
        if !entry.file_type().is_ok_and(|t| t.is_file()) {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let is_record = path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"));
        let is_evidence = name.ends_with(".evidence");
        if !is_record && !is_evidence {
            continue;
        }
        if is_record {
            let terminal = fs::read(&path)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
                .and_then(|record| {
                    record
                        .get("status")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_owned)
                })
                .is_some_and(|status| TERMINAL.contains(&status.as_str()));
            // Running/Interrupted/unparseable: never swept.
            if !terminal {
                continue;
            }
        }
        let mtime = entry
            .metadata()
            .and_then(|meta| meta.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        if now.duration_since(mtime).unwrap_or(Duration::ZERO) <= max_age {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            removed += 1;
            debug!("gc: removed stale journal record {}", path.display());
        } else {
            failed += 1;
        }
    }
    if failed > 0 {
        warn!(
            "gc: could not remove {failed} stale journal file(s) in {}",
            journal_root.display()
        );
    }
    if removed > 0 {
        debug!("gc: swept {removed} stale journal file(s)");
    }
}

/// Remove stale scratch PNGs in the honkbox tmp `sd-decode` / `sd-control`
/// buckets (sd-cpp decode output plus the staged `ControlNet` image) older
/// than `max_age`.
fn sweep_stale_temp_pngs(max_age: Duration, now: SystemTime) {
    for bucket in ["sd-decode", "sd-control"] {
        let Ok(entries) = fs::read_dir(honkbox_residency::tmp_root().join(bucket)) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file()
                || !path
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
            {
                continue;
            }
            let meta = entry.metadata();
            let bytes = meta.as_ref().map_or(0, std::fs::Metadata::len);
            let mtime = meta
                .and_then(|meta| meta.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            if now.duration_since(mtime).unwrap_or(Duration::ZERO) <= max_age {
                continue;
            }
            if let Err(e) = fs::remove_file(&path) {
                warn!("gc: cannot remove {}: {e}", path.display());
            } else {
                debug!("gc: swept stale temp png {}", path.display());
                note_gc_reclaim(GcReason::TempSweep, bytes);
            }
        }
    }
}

/// `(mtime, recursive byte size)` of a directory; unreadable entries count as
/// epoch mtime / zero bytes so GC can still proceed.
fn dir_stats(dir: &Path) -> (SystemTime, u64) {
    let mut size = 0u64;
    let mut mtime = SystemTime::UNIX_EPOCH;
    let Ok(entries) = fs::read_dir(dir) else {
        return (mtime, 0);
    };
    for entry in entries.flatten() {
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if meta.is_dir() {
            let (sub_mtime, sub_size) = dir_stats(&entry.path());
            size += sub_size;
            mtime = mtime.max(sub_mtime);
        } else {
            size += meta.len();
            if let Ok(t) = meta.modified() {
                mtime = mtime.max(t);
            }
        }
    }
    (mtime, size)
}

#[cfg(test)]
#[path = "jobs/tests.rs"]
mod tests;
