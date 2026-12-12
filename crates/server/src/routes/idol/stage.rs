//! Stage execution under the process supervisor: explicit argv, no shell,
//! the HF token in the child env, and the GPU lease held for the child's
//! whole lifetime. Killed as a group on timeout and cancel.

use std::path::PathBuf;

use tokio_util::sync::CancellationToken;

use super::super::supervisor::{self, Spec, Termination};
use super::{HF_TOKEN_ENV, IdolError, IdolSettings};

/// Run one stage under the supervisor: explicit argv, no shell, the HF
/// token in the child env, and (for the GPU stage) the lease held for the
/// child's whole lifetime. Killed as a group on timeout and cancel.
///
/// # Errors
/// [`IdolError::Io`] when the task or the process cannot run; the named
/// termination variants otherwise.
pub(super) async fn run_stage(
    stage: &'static str,
    program: PathBuf,
    args: Vec<String>,
    work_dir: PathBuf,
    settings: &IdolSettings,
    cancel: &CancellationToken,
    lease: Option<crate::admission::GpuLease>,
) -> Result<(), IdolError> {
    let mut spec = Spec::new(program, args, work_dir, settings.timeout);
    spec.env = vec![(
        HF_TOKEN_ENV.to_owned(),
        settings.hf_token.clone().unwrap_or_default(),
    )];
    spec.cancel = Some(cancel.clone());
    spec.lease = lease;
    let outcome = tokio::task::spawn_blocking(move || supervisor::run(spec))
        .await
        .map_err(|err| IdolError::Io(format!("{stage} task failed: {err}")))?
        .map_err(|err| IdolError::Io(err.to_string()))?;
    match outcome.termination {
        Termination::Exited(0) => Ok(()),
        Termination::Exited(code) => Err(IdolError::SidecarFailed {
            stage,
            code,
            detail: tail(&outcome.stderr),
        }),
        Termination::Signalled(signal) => Err(IdolError::SidecarFailed {
            stage,
            code: -signal,
            detail: tail(&outcome.stderr),
        }),
        Termination::TimedOut => Err(IdolError::Deadline { stage }),
        Termination::Cancelled => Err(IdolError::Cancelled { stage }),
        Termination::RssExceeded => Err(IdolError::SidecarFailed {
            stage,
            code: -1,
            detail: "rss cap exceeded".to_owned(),
        }),
    }
}

/// The captured stderr tail for failure details.
fn tail(stderr: &str) -> String {
    let trimmed = stderr.trim();
    if trimmed.chars().count() <= 400 {
        trimmed.to_owned()
    } else {
        trimmed
            .chars()
            .skip(trimmed.chars().count() - 400)
            .collect()
    }
}
