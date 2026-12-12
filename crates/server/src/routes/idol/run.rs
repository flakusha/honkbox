//! The end-to-end job: refusals, staging, the pinned sync (only when
//! enabled), the leased sample stage, the turntable ring, and the manifest
//! written LAST — so a killed run never advertises a complete bundle.

use serde_json::Value;
use tokio_util::sync::CancellationToken;

#[cfg(unix)]
use std::path::Path;

#[cfg(unix)]
use serde_json::json;

use super::{IdolError, IdolJob, IdolSettings};

#[cfg(unix)]
use super::bundle::{pack_turntable, record};
#[cfg(unix)]
use super::check::check;
#[cfg(unix)]
use super::stage::run_stage;
#[cfg(unix)]
use super::{
    DEFAULT_REPOSITORY, ENCODER_LICENSE_NOTE, MANIFEST_NAME, MANIFEST_SCHEMA, OUTPUT_CAMERA,
    OUTPUT_INPUT, OUTPUT_PLY, STAGED_INPUT, VRAM_ESTIMATE_BYTES,
};

#[cfg(unix)]
async fn acquire_threed() -> Result<crate::admission::GpuLease, IdolError> {
    use honkbox_residency::{Demand, ResourceKind};
    crate::admission::acquire_with_demand(
        ResourceKind::ThreeD,
        Demand {
            gpu_slots: 1,
            vram_bytes: VRAM_ESTIMATE_BYTES,
            ..Demand::default()
        },
    )
    .await
    .map_err(|(_, message)| IdolError::Admission(message))
}

/// Run the job end to end: refusals, staging, the pinned sync (only when
/// enabled), the leased sample stage, the turntable ring, and the manifest
/// written LAST — so a killed run never advertises a complete bundle.
///
/// # Errors
/// Named refusals and stage failures; see [`IdolError`].
#[cfg(unix)]
pub async fn run(
    job: &IdolJob,
    registry: &crate::artifacts::Registry,
    settings: &IdolSettings,
    cancel: CancellationToken,
) -> Result<Value, IdolError> {
    let pinned = check(job, settings)?;
    let Some((blob, _)) = registry.stored_blob(&job.input_id) else {
        return Err(IdolError::InputArtifactMissing {
            id: job.input_id.clone(),
        });
    };
    let bundle = job.bundle_dir.clone();
    std::fs::create_dir_all(&bundle)
        .map_err(|err| IdolError::Io(format!("create bundle: {err}")))?;
    let staged = bundle.join(STAGED_INPUT);
    std::fs::copy(&blob, &staged).map_err(|err| IdolError::Io(format!("stage input: {err}")))?;

    if !pinned.interpreter.is_file() {
        run_stage(
            "uv-sync",
            settings.uv_bin.clone(),
            vec!["sync".to_owned(), "--frozen".to_owned()],
            pinned.dir.clone(),
            settings,
            &cancel,
            None,
        )
        .await?;
    }

    let args = vec![
        "-m".to_owned(),
        "idol.sample".to_owned(),
        "--image".to_owned(),
        staged.display().to_string(),
        "--mode".to_owned(),
        job.mode.as_str().to_owned(),
        "--seed".to_owned(),
        job.seed.to_string(),
        "--num_gaussians".to_owned(),
        job.max_gaussians.to_string(),
        "--device".to_owned(),
        job.device.as_str().to_owned(),
        "--output_dir".to_owned(),
        bundle.display().to_string(),
        "--weights".to_owned(),
        DEFAULT_REPOSITORY.to_owned(),
    ];
    let lease = acquire_threed().await?;
    run_stage(
        "idol.sample",
        pinned.interpreter.clone(),
        args,
        bundle.clone(),
        settings,
        &cancel,
        Some(lease),
    )
    .await?;

    for name in [OUTPUT_PLY, OUTPUT_INPUT, OUTPUT_CAMERA] {
        if !bundle.join(name).is_file() {
            return Err(IdolError::MissingOutput(name.to_owned()));
        }
    }

    // Second lease held across the pack (named binding lives until run returns).
    let _turntable_lease = acquire_threed().await?;
    let turntable = pack_turntable(&bundle, settings, &cancel).await?;
    let manifest = manifest(job, &staged, &bundle, &turntable)?;
    std::fs::write(
        bundle.join(MANIFEST_NAME),
        serde_json::to_vec_pretty(&manifest).map_err(|err| IdolError::Io(err.to_string()))?,
    )
    .map_err(|err| IdolError::Io(format!("write manifest: {err}")))?;
    Ok(manifest)
}

/// Assemble the published bundle manifest: staged input provenance, the
/// pinned model seam, the license decision and per-output SHA-256 records.
fn manifest(
    job: &IdolJob,
    staged: &Path,
    bundle: &Path,
    turntable: &Value,
) -> Result<Value, IdolError> {
    Ok(json!({
        "schema": MANIFEST_SCHEMA,
        "input": {
            "artifact_id": job.input_id,
            "staged": record(staged)?,
        },
        "model": { "repository": DEFAULT_REPOSITORY, "rev": job.pinned_rev },
        "seed": job.seed,
        "mode": job.mode.as_str(),
        "gaussians_max": job.max_gaussians,
        "device": job.device.as_str(),
        "license": {
            "decision": job.license_decision.clone().unwrap_or_default(),
            "encoders": ENCODER_LICENSE_NOTE,
        },
        "outputs": {
            "object.ply": record(&bundle.join(OUTPUT_PLY))?,
            "object_input.png": record(&bundle.join(OUTPUT_INPUT))?,
            "object_camera.json": record(&bundle.join(OUTPUT_CAMERA))?,
        },
        "turntable": {
            "dir": "turntable",
            "webp": record(&bundle.join("turntable").join("output_turntable.webp"))?,
            "manifest": turntable.clone(),
        },
    }))
}

/// The supervisor is a unix mechanism; other platforms get the named gap
/// (the same shape the sidecar seam itself reports).
#[cfg(not(unix))]
pub async fn run(
    _job: &IdolJob,
    _registry: &crate::artifacts::Registry,
    _settings: &IdolSettings,
    _cancel: CancellationToken,
) -> Result<Value, IdolError> {
    Err(IdolError::SidecarDisabled)
}
