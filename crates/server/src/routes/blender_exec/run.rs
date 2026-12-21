use std::path::{Path, PathBuf};

use honkbox_external_tools::{
    AssetError, AssetJob, AssetSource, RecipeFiles, build_bake_manifest, build_manifest, plan_bake,
    prepare, write_bake_manifest,
};
use tokio_util::sync::CancellationToken;

use crate::admission::GpuLease;
use crate::job_journal::{ExternalState, Journal, hash_parts};

use super::super::blender::JobPlan;
use super::super::supervisor::{self, Termination};
use super::errors::{Outcome, asset_error_message, structured_exit_outcome};
use super::publish::{clear_bundle, publish};

/// Run one job: the recipe files, the supervised process, and the
/// bundle the artifacts land in.
#[allow(clippy::needless_pass_by_value)] // owned inputs cross the spawned-run boundary
pub(super) fn run(
    plan: JobPlan,
    bundle: PathBuf,
    binary: PathBuf,
    token: CancellationToken,
    lease: GpuLease,
    mut journal: Journal,
) {
    let staging = bundle.join(".staging");
    // Reconcile at exec start: a reused bundle must not keep an old
    // manifest, terminal record or artifact beside the new outputs.
    let outcome = match clear_bundle(&bundle).and_then(|()| {
        std::fs::create_dir_all(&bundle)
            .map_err(|e| format!("cannot create bundle {}: {e}", bundle.display()))
    }) {
        Ok(()) => execute(&plan, &staging, &binary, &token, lease, &mut journal),
        Err(err) => {
            tracing::error!(error = %err, job_id = %plan.job_id, "cannot reconcile the blender bundle");
            if let Err(terminal) = publish(
                &plan,
                &bundle,
                Outcome::Failed("cannot prepare the job bundle".to_owned()),
                |_| Ok(()),
            ) {
                tracing::error!(error = %terminal, job_id = %plan.job_id, "cannot write the blender terminal record");
            }
            Outcome::Failed("cannot prepare the job bundle".to_owned())
        }
    };
    // Publication owns the terminal record: every outcome leaves one,
    // and the terminal record is the last file written.
    if let Err(err) = publish(&plan, &bundle, outcome, |_| Ok(())) {
        tracing::error!(error = %err, job_id = %plan.job_id, "cannot publish the blender terminal record");
    }
    record_terminal(&bundle, &mut journal);
    // Publication only returns once the terminal record is durable.
    let _ = std::fs::remove_dir_all(&staging);
}

fn record_terminal(bundle: &Path, journal: &mut Journal) {
    let result = std::fs::read(bundle.join("status.json"))
        .map_err(|err| format!("cannot read terminal record: {err}"))
        .and_then(|bytes| {
            serde_json::from_slice::<serde_json::Value>(&bytes)
                .map_err(|err| format!("invalid terminal record: {err}"))
        })
        .and_then(|record| {
            let status = record
                .get("status")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| "terminal record has no status".to_owned())?;
            match status {
                "done" => journal.finish_published(bundle),
                "cancelled" => journal.cancel(),
                _ => journal.fail(
                    record
                        .get("error")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("job failed"),
                ),
            }
        });
    if let Err(err) = result {
        tracing::warn!(
            attempt = journal.attempt(),
            "cannot update job journal: {err}"
        );
    }
}

/// Hand the job to Blender and collect what it produced.
#[allow(clippy::too_many_lines)] // one linear prepare → supervise → outcome flow
fn execute(
    plan: &JobPlan,
    staging: &Path,
    binary: &Path,
    token: &CancellationToken,
    lease: GpuLease,
    journal: &mut Journal,
) -> Outcome {
    let job = AssetJob {
        source: AssetSource::File {
            path: plan.input.clone(),
            format: plan.format,
        },
        stages: plan.stages.clone(),
        output_dir: staging.to_path_buf(),
        prefix: plan.prefix.clone(),
        seed: plan.seed,
    };
    if let Err(err) = journal.start_stage("prepare") {
        return Outcome::Failed(err);
    }
    let files = match prepare(&job, staging) {
        Ok(files) => files,
        Err(err) => {
            tracing::error!(error = %err, job_id = %plan.job_id, "cannot prepare the blender recipe");
            return Outcome::Failed("cannot prepare the blender recipe".to_owned());
        }
    };
    let (script_bytes, job_bytes) = match std::fs::read(&files.script)
        .and_then(|script| std::fs::read(&files.job).map(|job| (script, job)))
    {
        Ok(bytes) => bytes,
        Err(err) => return Outcome::Failed(format!("cannot hash prepared recipe: {err}")),
    };
    let prepare_hash = hash_parts(&[&script_bytes, &job_bytes]);
    if let Err(err) = journal.complete_stage(
        "prepare",
        &prepare_hash,
        &[script_bytes.as_slice(), job_bytes.as_slice()],
    ) {
        return Outcome::Failed(err);
    }
    let mut spec = supervisor::Spec::new(
        binary,
        vec![
            "--background".to_string(),
            "--factory-startup".to_string(),
            "-noaudio".to_string(),
            "--python".to_string(),
            files.script.display().to_string(),
            "--python-exit-code".to_string(),
            "1".to_string(),
            "--".to_string(),
            files.job.display().to_string(),
            files.result.display().to_string(),
        ],
        staging,
        plan.timeout,
    );
    // The lease is held for the child's whole lifetime and released the
    // moment it is reaped (the supervisor owns the reservation).
    spec.lease = Some(lease);
    // Cancel kills the whole process group through the shared supervisor
    // and releases the lease as soon as the child is reaped.
    spec.cancel = Some(token.clone());
    if let Err(err) = journal
        .start_stage("blender")
        .and_then(|()| journal.set_external(ExternalState::Submitted))
    {
        return Outcome::Failed(err);
    }
    let outcome = match supervisor::run(spec) {
        Ok(outcome) => outcome,
        Err(err) => {
            tracing::error!(error = %err, job_id = %plan.job_id, "cannot start blender");
            let _ = journal.set_external(ExternalState::Unknown);
            return Outcome::Failed("cannot start blender".to_owned());
        }
    };
    if let Err(err) = journal.set_external(ExternalState::Reaped) {
        tracing::warn!("cannot record reaped blender process: {err}");
    }
    match outcome.termination {
        Termination::Exited(0) => {
            // A truncated report cannot be parsed: the recipe's JSON is
            // cut in half. Say that instead of reporting a parse error.
            if outcome.stdout_truncated {
                return Outcome::Failed(
                    "the recipe's report was truncated (the log cap was hit)".to_string(),
                );
            }
            match build_manifest(&job, &files.result, &outcome.stdout) {
                Ok(manifest) => match std::fs::read(&files.result) {
                    Ok(result) => {
                        let hash = hash_parts(&[&result]);
                        match journal.complete_stage("blender", &hash, &[result.as_slice()]) {
                            Ok(()) => match emit_bake_manifest(&job, binary, &files, staging) {
                                Ok(()) => Outcome::Done(manifest),
                                Err(err) => {
                                    tracing::error!(
                                        error = %err,
                                        job_id = %plan.job_id,
                                        "cannot write the bake manifest"
                                    );
                                    Outcome::Failed(format!(
                                        "cannot write the bake manifest: {}",
                                        asset_error_message(&err)
                                    ))
                                }
                            },
                            Err(err) => Outcome::Failed(err),
                        }
                    }
                    Err(err) => Outcome::Failed(format!("cannot hash blender result: {err}")),
                },
                Err(AssetError::Cancelled) => Outcome::Cancelled,
                Err(err) => {
                    tracing::error!(error = %err, job_id = %plan.job_id, "blender recipe failed");
                    Outcome::Failed(asset_error_message(&err).to_owned())
                }
            }
        }
        Termination::Exited(code) => structured_exit_outcome(
            &files.result,
            code,
            &outcome.stderr,
            outcome.stderr_truncated,
        ),
        Termination::TimedOut => Outcome::Failed("the job exceeded its deadline".to_string()),
        Termination::Cancelled => Outcome::Cancelled,
        Termination::Signalled(signal) => {
            Outcome::Failed(format!("blender was killed by signal {signal}"))
        }
        Termination::RssExceeded => Outcome::Failed("the job exceeded its memory cap".to_string()),
    }
}

/// Build and write the Godot-facing bake sidecar into `staging`, the same
/// record the built-in runner writes beside `manifest.json`
/// (`honkbox_external_tools::run`). A job with no image stages resolves an
/// empty contract and writes nothing, so an export-only bundle stays
/// byte-identical to the pre-sidecar shape. A failure here fails the job:
/// the sidecar is part of the contract, never best-effort.
pub(super) fn emit_bake_manifest(
    job: &AssetJob,
    binary: &Path,
    files: &RecipeFiles,
    staging: &Path,
) -> Result<(), AssetError> {
    let contract = plan_bake(job, binary, files)?;
    if contract.targets.is_empty() {
        return Ok(());
    }
    let bake = build_bake_manifest(&contract, &files.result)?;
    write_bake_manifest(staging, &bake)
}
