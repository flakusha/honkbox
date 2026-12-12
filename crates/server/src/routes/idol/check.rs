//! Pre-flight refusals: every named capability gap is checked BEFORE any
//! process starts or any GPU lease is taken.

use std::path::PathBuf;

use super::{IdolError, IdolJob, IdolSettings, MAX_GAUSSIANS};

/// A validated job: the pinned env directory and its interpreter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedEnv {
    /// The pinned environment directory.
    pub dir: PathBuf,
    /// The interpreter the sample stage runs.
    pub interpreter: PathBuf,
}

/// Check every named refusal BEFORE any process or lease. The license
/// decision comes first (it must land before the run), then the pin, the
/// sidecar enablement, the pinned env/interpreter, and the HF token.
///
/// # Errors
/// Each refusal variant names its cause.
pub fn check(job: &IdolJob, settings: &IdolSettings) -> Result<PinnedEnv, IdolError> {
    if job
        .license_decision
        .as_deref()
        .map(str::trim)
        .is_none_or(str::is_empty)
    {
        return Err(IdolError::LicenseDecisionMissing);
    }
    let pinned = job.pinned_rev.len() == 40
        && job
            .pinned_rev
            .bytes()
            .all(|b| b.is_ascii_digit() || (b.is_ascii_hexdigit() && b.is_ascii_lowercase()));
    if !pinned {
        return Err(IdolError::EnvironmentUnpinned);
    }
    if job.max_gaussians == 0 || job.max_gaussians > MAX_GAUSSIANS {
        return Err(IdolError::Bounds("num_gaussians".to_owned()));
    }
    if !settings.python_enabled {
        return Err(IdolError::SidecarDisabled);
    }
    let Some(root) = settings.env_root.clone() else {
        return Err(IdolError::SidecarDisabled);
    };
    let dir = root.join(&job.pinned_rev);
    let interpreter = dir.join(".venv").join("bin").join("python");
    if !interpreter.is_file() && !settings.sync_enabled {
        return Err(IdolError::InterpreterMissing { path: interpreter });
    }
    if settings.sync_enabled {
        let lock = dir.join("uv.lock");
        if !lock.is_file() {
            return Err(IdolError::EnvLockMissing { path: lock });
        }
    }
    if settings.hf_token.is_none() {
        return Err(IdolError::MissingHfToken);
    }
    Ok(PinnedEnv { dir, interpreter })
}
