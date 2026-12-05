//! Blocking body of one location-panorama job: generate, project, commit.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use honkbox_api_types::LocationPanoramaManifest;
use honkbox_sd_core::{GeneratedImage, OutputFormat, SdError, SdPipeline, Txt2ImgRequest};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

use super::projection::{PROJECTION_ID, project};

/// How often the cancel bridge polls the registry token.
const CANCEL_POLL: Duration = Duration::from_millis(5);
/// Longest preview edge in pixels.
const PREVIEW_EDGE: u32 = 256;

/// Everything the worker needs, resolved before admission.
pub(super) struct Plan {
    /// The SD request (2:1 frame).
    pub txt2img: Txt2ImgRequest,
    /// Bundle sidecar inputs.
    pub inputs: crate::jobs::BundleInputs,
    /// Blend band width in pixels.
    pub seam_blend_px: u32,
}

/// Generate, project and commit. The registry token is bridged into the
/// pipeline's cancel flag by a scoped poller that stops when generation ends.
pub(super) fn run_job(
    pipeline: &Arc<dyn SdPipeline>,
    plan: &Plan,
    token: &CancellationToken,
    data_dir: &Path,
) {
    let started = Instant::now();
    let cancel = Arc::new(AtomicBool::new(false));
    let finished = Arc::new(AtomicBool::new(false));
    let source = {
        let cancel_watch = Arc::clone(&cancel);
        let finished_watch = Arc::clone(&finished);
        let token = token.clone();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                while !finished_watch.load(Ordering::Acquire) {
                    if token.is_cancelled() {
                        cancel_watch.store(true, Ordering::Release);
                        break;
                    }
                    std::thread::sleep(CANCEL_POLL);
                }
            });
            let generated = pipeline.generate(&plan.txt2img, &cancel);
            finished.store(true, Ordering::Release);
            generated
        })
    };
    let source = match source {
        Ok(source) => source,
        Err(SdError::Cancelled) => return,
        Err(err) => {
            tracing::warn!(kind = "location_panorama", error = %err, "panorama generation failed");
            return;
        }
    };
    let panorama = match project(&source, plan.seam_blend_px) {
        Ok(panorama) => panorama,
        Err(err) => {
            tracing::warn!(kind = "location_panorama", error = %err, "panorama projection failed");
            return;
        }
    };
    let seam = (
        panorama.seam_blend_px,
        panorama.seam_delta_before_x100,
        panorama.seam_delta_after_x100,
    );
    let preview = panorama.preview(PREVIEW_EDGE);
    let equirect = GeneratedImage {
        width: panorama.width,
        height: panorama.height,
        rgba: panorama.rgba,
    };
    let (Ok(equirect_png), Ok(preview_png)) = (
        honkbox_sd_core::encode_image(equirect, OutputFormat::Png),
        honkbox_sd_core::encode_image(preview, OutputFormat::Png),
    ) else {
        tracing::warn!(kind = "location_panorama", "panorama PNG encode failed");
        return;
    };
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    commit(
        data_dir,
        plan,
        &source,
        seam,
        &equirect_png,
        &preview_png,
        elapsed_ms,
    );
}

/// Bundle write, manifest-last: the equirect through `write_bundle` (atomic
/// `.part` + fsync + rename), then the preview, then `panorama.json`.
#[allow(clippy::too_many_arguments)] // one value per manifest column, by design
fn commit(
    data_dir: &Path,
    plan: &Plan,
    source: &GeneratedImage,
    seam: (u32, u32, u32),
    equirect_png: &[u8],
    preview_png: &[u8],
    elapsed_ms: u64,
) {
    let source_sha256 = sha256_hex(&source.rgba);
    let equirect_sha256 = sha256_hex(equirect_png);
    let preview_sha256 = sha256_hex(preview_png);
    let manifest = LocationPanoramaManifest {
        projection: PROJECTION_ID.to_owned(),
        method: "sd_wrap_blend".to_owned(),
        width: source.width,
        height: source.height,
        seam_blend_px: seam.0,
        seam_delta_before_x100: seam.1,
        seam_delta_after_x100: seam.2,
        pole_treatment: "none".to_owned(),
        seed: plan.inputs.seed,
        model_slug: plan.inputs.model_slug.clone(),
        backend_id: plan.inputs.backend_id.to_owned(),
        engine_version: plan.inputs.engine_version.map(str::to_owned),
        model_sha256: plan.inputs.model_sha256.clone(),
        source_sha256: source_sha256.clone(),
        equirect_sha256: equirect_sha256.clone(),
        preview_sha256: preview_sha256.clone(),
        sha_chain: format!(
            "sha256:{source_sha256} -> sha256:{equirect_sha256} -> sha256:{preview_sha256}"
        ),
        panorama_model: "none".to_owned(),
    };
    let manifest_bytes = match serde_json::to_vec_pretty(&manifest) {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::warn!(kind = "location_panorama", error = %err, "cannot encode panorama manifest");
            return;
        }
    };
    match crate::jobs::write_bundle(data_dir, &plan.inputs, equirect_png, elapsed_ms) {
        Ok(dir) => {
            if crate::jobs::write_atomic(&dir, "panorama_preview.png", preview_png).is_err() {
                tracing::warn!(kind = "location_panorama", "cannot write panorama preview");
            }
            if crate::jobs::write_atomic(&dir, "panorama.json", &manifest_bytes).is_err() {
                tracing::warn!(kind = "location_panorama", "cannot write panorama manifest");
            }
        }
        Err(err) => {
            tracing::warn!(kind = "location_panorama", error = %err, "cannot write panorama job bundle");
        }
    }
}

/// Lowercase hex sha256 of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest.iter() {
        std::fmt::Write::write_fmt(&mut out, format_args!("{byte:02x}"))
            .expect("writing hex into a String cannot fail");
    }
    out
}
