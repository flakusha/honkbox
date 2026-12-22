use std::path::{Path, PathBuf};

use honkbox_external_tools::AssetManifest;
use serde_json::json;

use super::super::blender::JobPlan;
use super::super::job_content::content_type_for_name;
use super::errors::{Outcome, partial_names, public_error};

/// One ordered promotion checkpoint. Production passes a no-op; the
/// integration tests fail at each step to prove no success can leak.
#[allow(dead_code)] // variants are constructed by fault-injection tests
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PublishStep {
    /// Before promoting artifact `index`.
    Artifact(usize),
    /// Before writing the success manifest.
    Manifest,
    /// Before writing the terminal record into the staged bundle.
    Terminal,
    /// Before the directory swap that publishes the bundle.
    Publish,
    /// Before promoting published artifact `index` to the shared store.
    Promote(usize),
}

/// One artifact's registry identity, retained until the whole bundle is
/// durable: `job_result` must never precede the terminal commit.
struct Promoted {
    id: String,
    sha256: String,
    size: u64,
    name: String,
    kind: String,
    content_type: &'static str,
    index: u32,
    primary: bool,
}

/// Reconcile a bundle before reuse: no previous manifest, terminal
/// record or artifacts survive into the new run.
pub(super) fn clear_bundle(bundle: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(bundle) {
        Ok(meta) if meta.is_dir() => std::fs::remove_dir_all(bundle)
            .map_err(|e| format!("cannot clear bundle {}: {e}", bundle.display())),
        Ok(_) => std::fs::remove_file(bundle)
            .map_err(|e| format!("cannot clear bundle {}: {e}", bundle.display())),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(format!("cannot inspect bundle {}: {err}", bundle.display())),
    }
}

/// Publish a fully staged bundle in one rename: artifacts and manifest
/// become visible together. The caller writes the terminal record into
/// the bundle LAST, so `done` never outruns a complete manifest.
fn publish_bundle(staged: &Path, bundle: &Path) -> Result<(), String> {
    clear_bundle(bundle)?;
    if let Some(parent) = bundle.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("cannot create bundle parent {}: {e}", parent.display()))?;
    }
    sync_dir(staged)?;
    std::fs::rename(staged, bundle).map_err(|e| format!("cannot publish the job bundle: {e}"))?;
    if let Some(parent) = bundle.parent() {
        sync_dir(parent)?;
    }
    Ok(())
}

/// Fsync directory entries, matching the file fsync of `jobs::write_atomic`.
/// `#[cfg(unix)]`-gated: directories are not openable that way on Windows,
/// where this is a no-op (BUG-jobs-fsync-dir-windows).
fn sync_dir(dir: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        let file = std::fs::File::open(dir)
            .map_err(|e| format!("cannot open the bundle directory: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("cannot sync the bundle directory: {e}"))
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

/// A fresh, never-reused staging directory beside the bundle (same
/// filesystem, so the final publish is one rename).
fn fresh_stage_dir(bundle: &Path) -> PathBuf {
    bundle.with_file_name(format!(".publish-{}", ulid::Ulid::new()))
}

/// Commit one terminal outcome. Success is staged in a FRESH directory
/// and published by one rename. A failure before publication leaves only a
/// terminal record; a failure after publication preserves the bundle and
/// replaces only its terminal record.
pub(crate) fn publish(
    plan: &JobPlan,
    bundle: &Path,
    outcome: Outcome,
    mut checkpoint: impl FnMut(PublishStep) -> Result<(), String>,
) -> Result<(), String> {
    let staged = fresh_stage_dir(bundle);
    let mut published = false;
    let result = match outcome {
        Outcome::Done(manifest) => stage_and_publish(
            plan,
            &bundle.join(".staging"),
            &staged,
            bundle,
            &manifest,
            &mut checkpoint,
            &mut published,
        ),
        Outcome::Cancelled => publish_terminal(
            bundle,
            "cancelled",
            None,
            &partial_names(plan, &bundle.join(".staging")),
        ),
        Outcome::Failed(err) => {
            let public = public_error(&err, plan, bundle);
            tracing::error!(error = %err, job_id = %plan.job_id, "blender job failed");
            publish_terminal(
                bundle,
                "failed",
                Some(&public),
                &partial_names(plan, &bundle.join(".staging")),
            )
        }
    };
    if let Err(ref err) = result {
        let public = public_error(err, plan, bundle);
        let partial = partial_names(plan, if published { bundle } else { &staged });
        let terminal = if published {
            write_terminal(bundle, "failed", Some(&public), &partial)
        } else {
            publish_terminal(bundle, "failed", Some(&public), &partial)
        };
        if let Err(terminal_err) = terminal {
            return Err(format!(
                "{err}; cannot write failed terminal record: {terminal_err}"
            ));
        }
    }
    // On success the rename consumed `staged`; on every other path it
    // holds partial outputs that must never be mistaken for a bundle.
    let _ = std::fs::remove_dir_all(&staged);
    result
}

/// Stage every artifact, the manifest and — when the run wrote one — the
/// bake sidecar, publish the bundle, promote its blobs, then write the
/// terminal record LAST. The byte cap is checked before anything is staged.
#[allow(clippy::too_many_lines)] // one ordered stage → publish → promote flow
fn stage_and_publish(
    plan: &JobPlan,
    staging: &Path,
    staged: &Path,
    bundle: &Path,
    manifest: &AssetManifest,
    checkpoint: &mut impl FnMut(PublishStep) -> Result<(), String>,
    published: &mut bool,
) -> Result<(), String> {
    let total: u64 = manifest
        .artifacts
        .iter()
        .map(|artifact| artifact.bytes as u64)
        .sum();
    if total > plan.max_output_bytes {
        return Err(format!(
            "the job produced {total} bytes; the cap is {}",
            plan.max_output_bytes
        ));
    }
    std::fs::create_dir_all(staged)
        .map_err(|e| format!("cannot create the staging directory: {e}"))?;
    // One winner for the whole job, chosen before any frame is emitted:
    // the first `model`, falling back to index 0 when a recipe has none.
    let primary_index = manifest
        .artifacts
        .iter()
        .position(|artifact| artifact.kind == "model")
        .unwrap_or(0);
    let mut promoted = Vec::with_capacity(manifest.artifacts.len());
    let mut rows = Vec::with_capacity(manifest.artifacts.len());
    let mut staged_total = 0u64;
    for (index, artifact) in manifest.artifacts.iter().enumerate() {
        checkpoint(PublishStep::Artifact(index))?;
        let name = artifact
            .path
            .file_name()
            .ok_or_else(|| "the recipe produced an artifact without a name".to_string())?
            .to_string_lossy()
            .to_string();
        crate::routes::job_content::validate_content_name(&name)
            .map_err(|_| "the recipe produced an unsafe artifact name".to_string())?;
        // Consumer-facing images leave the bundle in one container: the
        // turntable preview and every thumbnail are lossless webp (Blender
        // writes PNG), while bake data maps keep the PNG Godot imports as
        // data and models keep their own format.
        let webp_container = matches!(artifact.kind.as_str(), "preview" | "thumbnail");
        let (name, bytes, content_type) = if webp_container {
            let webp = to_webp(&artifact.path)?;
            let name = format!("{}.webp", name.trim_end_matches(".png"));
            crate::jobs::write_atomic(staged, &name, &webp)
                .map_err(|err| format!("cannot write artifact {name}: {err}"))?;
            (name, webp, "image/webp")
        } else {
            crate::jobs::copy_file_atomic(staged, &name, &artifact.path)
                .map_err(|err| format!("cannot copy artifact {name}: {err}"))?;
            let bytes = std::fs::read(staged.join(&name))
                .map_err(|err| format!("cannot read artifact {name}: {err}"))?;
            let content_type = content_type_for_name(&name);
            (name, bytes, content_type)
        };
        staged_total = staged_total
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| "the staged output size overflowed".to_string())?;
        if staged_total > plan.max_output_bytes {
            return Err(format!(
                "the job produced {staged_total} bytes; the cap is {}",
                plan.max_output_bytes
            ));
        }
        let sha256 = crate::jobs::determinism::sha256_hex(&bytes);
        promoted.push(Promoted {
            id: sha256.clone(),
            sha256: sha256.clone(),
            size: bytes.len() as u64,
            name: name.clone(),
            kind: artifact.kind.clone(),
            content_type,
            index: u32::try_from(index).unwrap_or(u32::MAX),
            primary: index == primary_index,
        });
        rows.push(json!({
            "name": name,
            "kind": artifact.kind,
            "bytes": bytes.len(),
            "sha256": sha256.clone(),
            "artifact_id": sha256,
        }));
    }
    // The bundle manifest is path-free and written only after every
    // artifact is durable in the staged directory.
    checkpoint(PublishStep::Manifest)?;
    let bytes = serde_json::to_vec_pretty(&manifest_record(plan, manifest, &rows))
        .map_err(|err| format!("cannot encode the manifest: {err}"))?;
    crate::jobs::write_atomic(staged, "manifest.json", &bytes)
        .map_err(|err| format!("cannot write the manifest: {err}"))?;
    // The bake sidecar the run wrote into the job staging (when the job
    // has image stages) rides along, so the published bundle carries the
    // roles and colorspaces beside manifest.json.
    let bake = staging.join("bake-manifest.json");
    if bake.exists() {
        crate::jobs::copy_file_atomic(staged, "bake-manifest.json", &bake)
            .map_err(|err| format!("cannot copy the bake manifest: {err}"))?;
    }
    checkpoint(PublishStep::Publish)?;
    // Artifacts and manifest become visible together in one rename.
    publish_bundle(staged, bundle)?;
    *published = true;
    // Only a durable bundle may publish blobs into the shared store.
    for (index, row) in promoted.iter().enumerate() {
        checkpoint(PublishStep::Promote(index))?;
        let bytes = std::fs::read(bundle.join(&row.name))
            .map_err(|err| format!("cannot read published artifact {}: {err}", row.name))?;
        plan.artifacts
            .put_bytes(&bytes, row.content_type)
            .map_err(|err| format!("cannot promote artifact {}: {err}", row.name))?;
    }
    // The terminal record is the universal commit marker and the LAST
    // write, so `done` can never outrun a complete manifest.
    checkpoint(PublishStep::Terminal)?;
    write_terminal(bundle, "done", None, &[])?;
    // Only now, with the whole bundle durable, are artifacts announced.
    for row in &promoted {
        crate::jobs_registry::global().emit_result(
            &plan.job_id,
            &row.id,
            &row.sha256,
            row.size,
            crate::jobs_registry::ArtifactFrameMeta {
                name: &row.name,
                kind: &row.kind,
                index: row.index,
                primary: row.primary,
            },
        );
    }
    Ok(())
}

/// The bundle manifest record — the shape `manifest.json` carries. This
/// is ALSO the API contract: `honkbox_api_types::BlenderJobCompletion`
/// mirrors it field for field, and the unit test below serializes the
/// DTO over the same inputs and requires value equality, so the file on
/// disk and the documented DTO cannot drift apart.
fn manifest_record(
    plan: &JobPlan,
    manifest: &AssetManifest,
    artifacts: &[serde_json::Value],
) -> serde_json::Value {
    json!({
        "manifest": manifest.manifest,
        "blender_version": manifest.blender_version,
        "recipe_version": manifest.recipe_version,
        "recipe_sha256": manifest.recipe_sha256,
        "job": {
            "input": {
                "artifact_id": plan.input_id,
                "format": plan.format,
            },
            "stages": plan.echo,
            "prefix": plan.prefix,
            "seed": plan.seed,
        },
        "artifacts": artifacts,
        "warnings": manifest.warnings,
        "progress": manifest.progress,
    })
}

/// A consumer-facing image (preview or thumbnail) as lossless webp: Blender
/// writes PNG, the bundle keeps webp for everything the browser displays.
fn to_webp(path: &Path) -> Result<Vec<u8>, String> {
    let bytes =
        std::fs::read(path).map_err(|err| format!("cannot read {}: {err}", path.display()))?;
    let image = image::load_from_memory(&bytes)
        .map_err(|err| format!("cannot decode {}: {err}", path.display()))?;
    let rgba = image.to_rgba8();
    let mut out = Vec::new();
    image::codecs::webp::WebPEncoder::new_lossless(&mut out)
        .encode(
            rgba.as_raw(),
            rgba.width(),
            rgba.height(),
            image::ExtendedColorType::Rgba8,
        )
        .map_err(|err| format!("cannot encode {}: {err}", path.display()))?;
    Ok(out)
}

/// Write the universal terminal record via the shared atomic helper and
/// fsync its directory entry. Partial outputs are names only, never paths.
fn write_terminal(
    bundle: &Path,
    status: &str,
    error: Option<&str>,
    partial: &[String],
) -> Result<(), String> {
    let mut record = json!({ "status": status, "partial": partial });
    if let Some(error) = error {
        record["error"] = json!(error);
    }
    let bytes = serde_json::to_vec_pretty(&record)
        .map_err(|err| format!("cannot encode the terminal record: {err}"))?;
    crate::jobs::write_atomic(bundle, "status.json", &bytes)?;
    sync_dir(bundle)
}

/// Reconcile the bundle and leave ONLY a durable terminal record. A
/// previous manifest and its artifacts are removed first, so a failed
/// rerun cannot expose stale success metadata.
fn publish_terminal(
    bundle: &Path,
    status: &str,
    error: Option<&str>,
    partial: &[String],
) -> Result<(), String> {
    clear_bundle(bundle)?;
    std::fs::create_dir_all(bundle)
        .map_err(|err| format!("cannot create the job bundle: {err}"))?;
    write_terminal(bundle, status, error, partial)
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
