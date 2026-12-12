//! The named IDOL failure: every capability gap is its own variant naming
//! the cause, with a `Display` that carries the remediation.

use std::fmt;
use std::path::PathBuf;

use super::{HF_TOKEN_ENV, SYNC_ENV};

/// A named failure. Every capability gap is its own variant naming the cause.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdolError {
    /// The license decision was never recorded.
    LicenseDecisionMissing,
    /// The environment pin is absent or not a full 40-hex commit SHA.
    EnvironmentUnpinned,
    /// The `[python]` sidecar is disabled or its layout is unresolved.
    SidecarDisabled,
    /// The pinned interpreter is absent and the bootstrap is disabled.
    InterpreterMissing {
        /// The interpreter path that is missing.
        path: PathBuf,
    },
    /// The pinned env has no `uv.lock` to `--frozen` against.
    EnvLockMissing {
        /// The lock file path that is missing.
        path: PathBuf,
    },
    /// `HF_TOKEN` is absent; the gated encoders cannot be fetched.
    MissingHfToken,
    /// The input artifact id has no stored blob.
    InputArtifactMissing {
        /// The artifact id that is missing.
        id: String,
    },
    /// A stage could not start, was killed, or a file operation failed.
    Io(String),
    /// A job value violates a declared bound.
    Bounds(String),
    /// Admission refused the 7.2 GB `3d` demand.
    Admission(String),
    /// A sidecar stage exited non-zero or died by signal.
    SidecarFailed {
        /// The stage that failed.
        stage: &'static str,
        /// The exit code (negated signal numbers).
        code: i32,
        /// The captured stderr tail.
        detail: String,
    },
    /// A stage ran past the wall-clock bound; the process group was killed.
    Deadline {
        /// The stage that exceeded its bound.
        stage: &'static str,
    },
    /// A stage was cancelled; the process group was killed.
    Cancelled {
        /// The stage that was cancelled.
        stage: &'static str,
    },
    /// The sidecar finished but did not produce a declared bundle file.
    MissingOutput(String),
    /// The turntable stage failed.
    Turntable(String),
}

impl fmt::Display for IdolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LicenseDecisionMissing => write!(
                f,
                "license decision not recorded: the Tencent/FLUX.2/DINOv3 stack \
                 decision (product-licenses §1) must be recorded before the run"
            ),
            Self::EnvironmentUnpinned => write!(
                f,
                "sidecar environment is not pinned: a full 40-hex commit rev is \
                 required; refusing to run an unpinned uv env"
            ),
            Self::SidecarDisabled => write!(
                f,
                "python sidecar is disabled: enable [python] to reach the idol sidecar"
            ),
            Self::InterpreterMissing { path } => write!(
                f,
                "pinned sidecar interpreter missing at {}: run the pinned uv sync \
                 or enable {SYNC_ENV}=1",
                path.display()
            ),
            Self::EnvLockMissing { path } => write!(
                f,
                "pinned env has no uv.lock at {}: refusing `uv sync --frozen` \
                 without a lock",
                path.display()
            ),
            Self::MissingHfToken => write!(
                f,
                "{HF_TOKEN_ENV} is not set: the gated DINOv3/FLUX.2-dev encoders \
                 cannot be fetched"
            ),
            Self::InputArtifactMissing { id } => {
                write!(f, "input artifact {id} is not in the artifact store")
            }
            Self::Io(reason) => write!(f, "idol job io error: {reason}"),
            Self::Bounds(reason) => write!(f, "idol job out of bounds: {reason}"),
            Self::Admission(reason) => write!(f, "idol job admission refused: {reason}"),
            Self::SidecarFailed {
                stage,
                code,
                detail,
            } => {
                write!(f, "idol stage {stage} failed with code {code}: {detail}")
            }
            Self::Deadline { stage } => {
                write!(f, "idol stage {stage} exceeded its deadline")
            }
            Self::Cancelled { stage } => write!(f, "idol stage {stage} was cancelled"),
            Self::MissingOutput(name) => write!(f, "idol sidecar did not produce {name}"),
            Self::Turntable(reason) => write!(f, "idol turntable failed: {reason}"),
        }
    }
}

impl std::error::Error for IdolError {}
