//! The supervised `OpenSCAD` run behind `POST /v1/jobs/openscad`.
// size-allow: 330
//!
//! The route has already validated the closed request and taken the `3d`
//! admission lease. This module generates the only accepted recipe, runs it
//! under the process supervisor, validates the binary STL, and publishes the
//! artifact and path-free manifest with atomic file renames. `status.json` is
//! published last; only then is `job_result` emitted.

use std::path::PathBuf;

use tokio_util::sync::CancellationToken;

use crate::admission::GpuLease;
use crate::jobs_registry::JobGuard;

use super::openscad::JobPlan;

/// Start the job in the background. The guard and lease move into the task,
/// so both remain held until execution and publication have finished.
pub(super) fn start(
    plan: JobPlan,
    bundle: PathBuf,
    binary: PathBuf,
    token: CancellationToken,
    lease: GpuLease,
    guard: JobGuard,
) {
    #[cfg(unix)]
    {
        tokio::task::spawn_blocking(move || {
            let _guard = guard;
            unix::run(plan, bundle, binary, token, lease);
        });
    }
    #[cfg(not(unix))]
    {
        // The route rejects unsupported hosts before admission. Dropping the
        // guard and lease still releases their registry and capacity entries.
        drop((plan, bundle, binary, token, lease, guard));
    }
}

/// Unix implementation: the supervisor owns the process group and tears down
/// the child and every helper on success, failure, timeout, and cancellation.
#[cfg(unix)]
mod unix {
    use std::path::{Path, PathBuf};

    use honkbox_api_types::{
        OpenScadJobCompletion, OpenScadJobCompletionArtifact, OpenScadJobCompletionJob,
        OpenScadJobCompletionStats, OpenScadProp,
    };
    use honkbox_external_tools::openscad::{RECIPE_VERSION, StlStats, validate_binary_stl};
    use sha2::{Digest, Sha256};
    use tokio_util::sync::CancellationToken;

    use crate::admission::GpuLease;

    use super::super::openscad::JobPlan;
    use super::super::supervisor::{self, Termination};

    /// The one bundle artifact name and the fixed process output name.
    const OUTPUT_NAME: &str = "output.stl";
    const PROCESS_OUTPUT: &str = "prop.stl";
    const RECIPE_NAME: &str = "prop.scad";
    /// Independent structural ceiling, below the 64 MiB output ceiling.
    const MAX_TRIANGLES: u32 = 1_000_000;

    /// A validated engine result, before artifact promotion.
    struct Execution {
        recipe_sha256: String,
        bytes: Vec<u8>,
        stats: StlStats,
    }

    /// Every handled execution ends in exactly one terminal outcome.
    enum Outcome {
        Done(Execution),
        Cancelled,
        Failed(String),
    }

    /// Reconcile the bundle, execute, and commit the terminal record last.
    #[allow(clippy::needless_pass_by_value)] // owned inputs cross the spawned-task boundary
    pub(super) fn run(
        plan: JobPlan,
        bundle: PathBuf,
        binary: PathBuf,
        token: CancellationToken,
        lease: GpuLease,
    ) {
        let staging = bundle.join(".staging");
        if let Err(err) = clear_bundle(&bundle).and_then(|()| {
            std::fs::create_dir_all(&bundle)
                .map_err(|e| format!("cannot create bundle {}: {e}", bundle.display()))
        }) {
            publish(&plan, &bundle, Outcome::Failed(err));
            return;
        }
        let outcome = execute(&plan, &staging, &binary, &token, lease);
        // Publication owns the terminal record on every outcome. A failed
        // success publication is reconciled to a failed-only bundle.
        publish(&plan, &bundle, outcome);
        let _ = std::fs::remove_dir_all(&staging);
    }

    /// Generate the closed recipe, supervise `OpenSCAD`, and validate its STL.
    fn execute(
        plan: &JobPlan,
        staging: &Path,
        binary: &Path,
        token: &CancellationToken,
        lease: GpuLease,
    ) -> Outcome {
        if token.is_cancelled() {
            return Outcome::Cancelled;
        }
        let recipe = recipe(&plan.prop);
        let recipe_sha256 = crate::artifacts::hex_lower(&Sha256::digest(&recipe));
        if let Err(err) = std::fs::create_dir_all(staging)
            .map_err(|e| format!("cannot create work dir {}: {e}", staging.display()))
            .and_then(|()| crate::jobs::write_atomic(staging, RECIPE_NAME, &recipe))
        {
            return Outcome::Failed(err);
        }

        let recipe_path = staging.join(RECIPE_NAME);
        let output_path = staging.join(PROCESS_OUTPUT);
        let mut spec = supervisor::Spec::new(
            binary,
            [
                recipe_path.display().to_string(),
                "-o".to_string(),
                output_path.display().to_string(),
                "--export-format".to_string(),
                "binstl".to_string(),
            ],
            staging,
            plan.timeout,
        );
        // Unlike Blender's stage-boundary cancel, OpenSCAD is interrupted at
        // the process-group boundary through the supervisor's own token.
        spec.cancel = Some(token.clone());
        spec.lease = Some(lease);
        let outcome = match supervisor::run(spec) {
            Ok(outcome) => outcome,
            Err(err) => return Outcome::Failed(err.to_string()),
        };
        match outcome.termination {
            Termination::Exited(0) => {
                let path = staging.join(PROCESS_OUTPUT);
                let size = match std::fs::metadata(&path) {
                    Ok(meta) if meta.is_file() => meta.len(),
                    Ok(_) => {
                        return Outcome::Failed(
                            "openscad did not produce a regular STL file".to_string(),
                        );
                    }
                    Err(err) => {
                        return Outcome::Failed(format!(
                            "cannot inspect {}: {err}",
                            path.display()
                        ));
                    }
                };
                if size > plan.max_output_bytes {
                    return Outcome::Failed(format!(
                        "the job produced {size} bytes; the cap is {}",
                        plan.max_output_bytes
                    ));
                }
                let bytes = match std::fs::read(&path) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        return Outcome::Failed(format!("cannot read {}: {err}", path.display()));
                    }
                };
                if bytes.len() as u64 > plan.max_output_bytes {
                    return Outcome::Failed(format!(
                        "the job produced {} bytes; the cap is {}",
                        bytes.len(),
                        plan.max_output_bytes
                    ));
                }
                let stats = match validate_binary_stl(&bytes, plan.max_output_bytes, MAX_TRIANGLES)
                {
                    Ok(stats) => stats,
                    Err(err) => return Outcome::Failed(err.to_string()),
                };
                Outcome::Done(Execution {
                    recipe_sha256,
                    bytes,
                    stats,
                })
            }
            Termination::Exited(code) => Outcome::Failed(format!(
                "openscad exited with code {code}: {}",
                diagnostic(&outcome.stderr, 20)
            )),
            Termination::TimedOut => Outcome::Failed("the job exceeded its deadline".to_string()),
            Termination::Cancelled => Outcome::Cancelled,
            Termination::Signalled(signal) => {
                Outcome::Failed(format!("openscad was killed by signal {signal}"))
            }
            Termination::RssExceeded => {
                Outcome::Failed("the job exceeded its memory cap".to_string())
            }
        }
    }

    /// Render only the two validated closed shapes. Caller strings never enter
    /// this function or the generated source.
    fn recipe(prop: &OpenScadProp) -> Vec<u8> {
        let source = match prop {
            OpenScadProp::Box {
                width_mm,
                depth_mm,
                height_mm,
            } => format!("cube([{width_mm}, {depth_mm}, {height_mm}]);\n"),
            OpenScadProp::Cylinder {
                diameter_mm,
                height_mm,
                segments,
            } => format!("cylinder(h={height_mm}, d={diameter_mm}, $fn={segments});\n"),
        };
        source.into_bytes()
    }

    /// Commit one outcome. Success is staged in a fresh sibling directory;
    /// every failure removes stale success files and leaves only its terminal.
    fn publish(plan: &JobPlan, bundle: &Path, outcome: Outcome) {
        let staged = fresh_stage_dir(bundle);
        let terminal = match outcome {
            Outcome::Done(execution) => match stage_and_publish(plan, &staged, bundle, execution) {
                Ok(()) => Ok(()),
                Err(err) => publish_terminal(bundle, "failed", Some(&err)),
            },
            Outcome::Cancelled => publish_terminal(bundle, "cancelled", None),
            Outcome::Failed(err) => publish_terminal(bundle, "failed", Some(&err)),
        };
        if let Err(err) = terminal {
            tracing::warn!(error = %err, "cannot write the openscad job terminal record");
        }
        let _ = std::fs::remove_dir_all(&staged);
    }

    /// Promote the exact STL, stage it and the typed manifest, swap the whole
    /// directory into place, write `done` last, and only then emit the result.
    fn stage_and_publish(
        plan: &JobPlan,
        staged: &Path,
        bundle: &Path,
        execution: Execution,
    ) -> Result<(), String> {
        if execution.bytes.len() as u64 > plan.max_output_bytes {
            return Err(format!(
                "the job produced {} bytes; the cap is {}",
                execution.bytes.len(),
                plan.max_output_bytes
            ));
        }
        std::fs::create_dir_all(staged)
            .map_err(|e| format!("cannot create staging dir {}: {e}", staged.display()))?;
        crate::jobs::write_atomic(staged, OUTPUT_NAME, &execution.bytes)?;
        let info = plan
            .artifacts
            .put_bytes(&execution.bytes, "model/stl")
            .map_err(|err| format!("cannot promote {OUTPUT_NAME}: {err}"))?;
        let manifest = OpenScadJobCompletion {
            manifest: 1,
            openscad_version: plan.openscad_version.clone(),
            recipe_version: RECIPE_VERSION.to_owned(),
            recipe_sha256: execution.recipe_sha256,
            job: OpenScadJobCompletionJob {
                prop: plan.prop.clone(),
            },
            artifacts: vec![OpenScadJobCompletionArtifact {
                name: OUTPUT_NAME.to_owned(),
                kind: "stl".to_owned(),
                bytes: info.size_bytes,
                sha256: info.sha256.clone(),
                artifact_id: info.id.clone(),
            }],
            warnings: Vec::new(),
            stats: OpenScadJobCompletionStats {
                triangles: u64::from(execution.stats.triangles),
                min_mm: execution.stats.min_mm,
                max_mm: execution.stats.max_mm,
            },
        };
        let bytes = serde_json::to_vec_pretty(&manifest)
            .map_err(|err| format!("cannot encode the manifest: {err}"))?;
        crate::jobs::write_atomic(staged, "manifest.json", &bytes)?;
        sync_dir(staged);
        publish_bundle(staged, bundle)?;
        // The terminal record is the commit marker and the last file write.
        write_terminal(bundle, "done", None)?;
        crate::jobs_registry::global().emit_result(
            &plan.job_id,
            &info.id,
            &info.sha256,
            info.size_bytes,
            crate::jobs_registry::ArtifactFrameMeta {
                name: OUTPUT_NAME,
                kind: "model",
                index: 0,
                primary: true,
            },
        );
        Ok(())
    }

    /// Remove a bundle without following a symlink at its root.
    fn clear_bundle(bundle: &Path) -> Result<(), String> {
        match std::fs::symlink_metadata(bundle) {
            Ok(meta) if meta.is_dir() => std::fs::remove_dir_all(bundle)
                .map_err(|e| format!("cannot clear bundle {}: {e}", bundle.display())),
            Ok(_) => std::fs::remove_file(bundle)
                .map_err(|e| format!("cannot clear bundle {}: {e}", bundle.display())),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(err) => Err(format!("cannot inspect bundle {}: {err}", bundle.display())),
        }
    }

    /// Publish a staged directory with one same-filesystem rename.
    fn publish_bundle(staged: &Path, bundle: &Path) -> Result<(), String> {
        clear_bundle(bundle)?;
        if let Some(parent) = bundle.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create bundle parent {}: {e}", parent.display()))?;
        }
        sync_dir(staged);
        std::fs::rename(staged, bundle)
            .map_err(|e| format!("cannot publish bundle {}: {e}", bundle.display()))?;
        if let Some(parent) = bundle.parent() {
            sync_dir(parent);
        }
        Ok(())
    }

    /// A fresh, never-reused sibling stage on the bundle's filesystem.
    fn fresh_stage_dir(bundle: &Path) -> PathBuf {
        bundle.with_file_name(format!(".publish-{}", ulid::Ulid::new()))
    }

    /// Best-effort directory fsync, matching the bundle file helpers.
    fn sync_dir(dir: &Path) {
        if let Ok(file) = std::fs::File::open(dir) {
            let _ = file.sync_all();
        }
    }

    /// Write the universal terminal record with the shared atomic helper.
    fn write_terminal(bundle: &Path, status: &str, error: Option<&str>) -> Result<(), String> {
        let mut record = serde_json::json!({ "status": status });
        if let Some(error) = error {
            record["error"] = serde_json::json!(error);
        }
        let bytes = serde_json::to_vec_pretty(&record)
            .map_err(|err| format!("cannot encode the terminal record: {err}"))?;
        crate::jobs::write_atomic(bundle, "status.json", &bytes)
    }

    /// Reconcile the bundle and leave only a failed or cancelled record.
    fn publish_terminal(bundle: &Path, status: &str, error: Option<&str>) -> Result<(), String> {
        clear_bundle(bundle)?;
        std::fs::create_dir_all(bundle)
            .map_err(|e| format!("cannot create bundle {}: {e}", bundle.display()))?;
        write_terminal(bundle, status, error)
    }

    /// The last lines of `OpenSCAD`'s own diagnostic output.
    fn diagnostic(text: &str, lines: usize) -> String {
        let collected: Vec<&str> = text.lines().collect();
        let start = collected.len().saturating_sub(lines);
        collected[start..].join("\n")
    }
}
