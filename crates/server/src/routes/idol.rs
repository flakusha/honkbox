// size-allow: 460
//! IDOL image-to-3D sidecar job (`FEAT-image-to-3d-idol-spike`).
//!
//! One prepared image becomes a 3DGS bundle through the EXISTING python
//! sidecar seam: the pinned uv env is synced (`uv sync --frozen`) with an
//! explicit argv and no shell, the sample run goes through
//! [`super::supervisor::run`] holding a `ThreeD` lease whose VRAM demand is
//! the declared 7.2 GB estimate, and the outputs land in a per-job bundle
//! directory: `object.ply`, `object_input.png`, `object_camera.json`, the
//! `output_turntable.webp` ring (the landed `splat_turntable` job) and a
//! manifest with the model rev, seed, mode, gaussian bound and the sha256
//! chain over every artifact.
//!
//! Capability gaps are NAMED refusals, never stubs: an unrecorded license
//! decision, an unpinned environment, a disabled sidecar, a missing pinned
//! interpreter, a missing `HF_TOKEN` and a missing input artifact each carry
//! their own error. The sync only runs when `HONKBOX_IDOL_SYNC=1`; without
//! it a missing interpreter is the refusal, never a silent bootstrap.
//!
#![allow(dead_code)]
// job-level spike module: no route mounts it yet (DTO/api-types changes out of scope per the ticket lane).

//! Contract risk (honest, mirrors `splat_turntable`): the sidecar surface
//! (`python -m idol.sample --image --mode --seed --num_gaussians
//! --device --output_dir --weights`), its output file names and the
//! camera-seed shape handed to the turntable job are fixed by this module,
//! but no real model/GPU/uv env exists here — the fake-binary tests pin the
//! argv and bundle contract, and the first real run is the round-trip check.

#![allow(clippy::module_name_repetitions)]

use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use tokio_util::sync::CancellationToken;

use crate::artifacts::Registry;
#[cfg(unix)]
use honkbox_residency::{Demand, ResourceKind};

#[cfg(unix)]
use super::supervisor::{self, Spec, Termination};

/// Manifest schema emitted by a finished job.
pub const MANIFEST_SCHEMA: &str = "idol-object/v1";
/// The HF token env the gated encoders require.
pub const HF_TOKEN_ENV: &str = "HF_TOKEN";
/// `uv` binary override; the default resolves on `PATH`.
pub const UV_ENV: &str = "HONKBOX_UV";
/// The default `uv` binary name.
pub const DEFAULT_UV: &str = "uv";
/// Enables the one-time `uv sync --frozen` bootstrap of a pinned env.
pub const SYNC_ENV: &str = "HONKBOX_IDOL_SYNC";
/// `FFmpeg` binary override for the turntable webp pack.
pub const FFMPEG_ENV: &str = "HONKBOX_FFMPEG";
/// The default `FFmpeg` binary name (operator-supplied, never linked).
pub const DEFAULT_FFMPEG: &str = "ffmpeg";
/// The weights repository (Apache-2.0 SDK + Idol weights).
pub const DEFAULT_REPOSITORY: &str = "speridlabs/idol";
/// Peak VRAM estimate declared on the `3d` job kind: IDOL peaks at 7.2 GB
/// (DINOv3 ViT-H+/16 + FLUX.2-dev VAE + the 1.8B denoiser/decoder stack).
const GIB: u64 = 1_073_741_824;
/// The exact 7.2 GiB demand bytes handed to admission.
pub const VRAM_ESTIMATE_BYTES: u64 = 7 * GIB + 2 * GIB / 10;
/// Largest accepted gaussian count (upstream ceiling).
pub const MAX_GAUSSIANS: u32 = 1_048_576;
/// The staged input image inside the bundle directory.
pub const STAGED_INPUT: &str = "input.png";
/// The bundle `.ply` the sidecar writes.
pub const OUTPUT_PLY: &str = "object.ply";
/// What the model saw after background removal + crop.
pub const OUTPUT_INPUT: &str = "object_input.png";
/// The predicted input pose; also the turntable's camera seed.
pub const OUTPUT_CAMERA: &str = "object_camera.json";
/// The job manifest, written last (its presence = the bundle is complete).
pub const MANIFEST_NAME: &str = "manifest.json";
/// Turntable ring size (within `splat_turntable`'s 2..=16 bounds).
pub const TURNTABLE_VIEWS: u32 = 8;
/// Turntable frame edge (within `splat_turntable`'s MAX_EDGE).
pub const TURNTABLE_EDGE: u32 = 512;
/// License note for the gated encoders, recorded in every manifest.
pub const ENCODER_LICENSE_NOTE: &str = "DINOv3 (Meta) + FLUX.2-dev VAE are HF-gated \
(FLUX [dev] Non-Commercial v2 on the VAE parent); HF_TOKEN required; decision below";

/// Which IDOL mode the sampler runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdolMode {
    /// Renders/generated images; the object fills 1/1.2 of the frame.
    Synthetic,
    /// Photos; the object fills 1/1.7 of the frame.
    Real,
}

impl IdolMode {
    /// The exact `--mode` argv token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Synthetic => "synthetic",
            Self::Real => "real",
        }
    }
}

/// The sampler device, passed explicitly — the supervisor never guesses it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdolDevice {
    /// Eager CPU (the AMD-box fast path is CUDA-only upstream).
    Cpu,
    /// CUDA fast path.
    Cuda,
    /// Apple MPS.
    Mps,
}

impl IdolDevice {
    /// The exact `--device` argv token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Cuda => "cuda",
            Self::Mps => "mps",
        }
    }
}

/// One IDOL job. The input is an artifact-store id (never a caller-supplied
/// filesystem path) and the pinned rev is a full 40-hex commit SHA.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdolJob {
    /// Artifact-store sha256 id of the prepared image.
    pub input_id: String,
    /// Full commit SHA pinning the sidecar environment.
    pub pinned_rev: String,
    /// Sampler seed (deterministic per seed upstream).
    pub seed: u64,
    /// Sampler mode.
    pub mode: IdolMode,
    /// Gaussian-count bound handed to `--num_gaussians`.
    pub max_gaussians: u32,
    /// Sampler device.
    pub device: IdolDevice,
    /// Per-job bundle directory (created by [`run`]).
    pub bundle_dir: PathBuf,
    /// The recorded license decision for the Tencent/FLUX/DINOv3 stack
    /// (`product-licenses` §1); must be present before any run.
    pub license_decision: Option<String>,
}

/// Resolved settings for the sidecar seam (the `[python]` config facts plus
/// the operator-supplied `uv`/`FFmpeg` binaries). Tests build this directly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdolSettings {
    /// Whether the `[python]` sidecar is enabled.
    pub python_enabled: bool,
    /// Root under which pinned envs materialize (`<sidecar>/idol/<rev>`).
    pub env_root: Option<PathBuf>,
    /// The `uv` binary.
    pub uv_bin: PathBuf,
    /// The HF token (absent = the named refusal).
    pub hf_token: Option<String>,
    /// Whether `uv sync --frozen` may bootstrap a missing pinned env.
    pub sync_enabled: bool,
    /// Wall-clock bound per stage.
    pub timeout: Duration,
    /// The vkgs renderer binary (turntable stage).
    pub vkgs: PathBuf,
    /// The `FFmpeg` binary (turntable webp pack).
    pub ffmpeg: PathBuf,
}

impl IdolSettings {
    /// Resolve from the published `[python]` config facts, the sidecar
    /// binary seams and the operator env.
    #[must_use]
    pub fn from_runtime() -> Self {
        let venv = crate::runtime_config::python_venv();
        let env_root = venv
            .as_ref()
            .and_then(Path::parent)
            .map(|parent| parent.join("idol"));
        Self {
            python_enabled: crate::runtime_config::python_enabled(),
            env_root,
            uv_bin: std::env::var_os(UV_ENV)
                .map_or_else(|| PathBuf::from(DEFAULT_UV), PathBuf::from),
            hf_token: std::env::var(HF_TOKEN_ENV).ok().filter(|t| !t.is_empty()),
            sync_enabled: std::env::var(SYNC_ENV).is_ok_and(|v| v == "1"),
            timeout: Duration::from_secs(crate::runtime_config::python_timeout_secs()),
            vkgs: honkbox_external_tools::splat_turntable::binary(),
            ffmpeg: std::env::var_os(FFMPEG_ENV)
                .map_or_else(|| PathBuf::from(DEFAULT_FFMPEG), PathBuf::from),
        }
    }
}

/// A validated job: the pinned env directory and its interpreter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedEnv {
    /// The pinned environment directory.
    pub dir: PathBuf,
    /// The interpreter the sample stage runs.
    pub interpreter: PathBuf,
}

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

/// Run one stage under the supervisor: explicit argv, no shell, the HF
/// token in the child env, and (for the GPU stage) the lease held for the
/// child's whole lifetime. Killed as a group on timeout and cancel.
///
/// # Errors
/// [`IdolError::Io`] when the task or the process cannot run; the named
/// termination variants otherwise.
#[cfg(unix)]
async fn run_stage(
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

/// Run the job end to end: refusals, staging, the pinned sync (only when
/// enabled), the leased sample stage, the turntable ring, and the manifest
/// written LAST — so a killed run never advertises a complete bundle.
///
/// # Errors
/// Named refusals and stage failures; see [`IdolError`].
#[cfg(unix)]
pub async fn run(
    job: &IdolJob,
    registry: &Registry,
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
    let lease = crate::admission::acquire_with_demand(
        ResourceKind::ThreeD,
        Demand {
            gpu_slots: 1,
            vram_bytes: VRAM_ESTIMATE_BYTES,
            ..Demand::default()
        },
    )
    .await
    .map_err(|(_, message)| IdolError::Admission(message))?;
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

    let turntable_dir = bundle.join("turntable");
    let turntable = {
        let splat_job = honkbox_external_tools::splat_turntable::SplatJob {
            ply: bundle.join(OUTPUT_PLY),
            camera_seed: Some(bundle.join(OUTPUT_CAMERA)),
            output_dir: turntable_dir.clone(),
            views: TURNTABLE_VIEWS,
            width: TURNTABLE_EDGE,
            height: TURNTABLE_EDGE,
            binary: settings.vkgs.clone(),
            ffmpeg: settings.ffmpeg.clone(),
        };
        let flags = std::sync::atomic::AtomicBool::new(cancel.is_cancelled());
        tokio::task::spawn_blocking(move || {
            honkbox_external_tools::splat_turntable::run(&splat_job, &flags)
        })
        .await
        .map_err(|err| IdolError::Io(format!("turntable task failed: {err}")))?
        .map_err(|err| IdolError::Turntable(err.to_string()))?
    };

    let manifest = json!({
        "schema": MANIFEST_SCHEMA,
        "input": {
            "artifact_id": job.input_id,
            "staged": record(&staged)?,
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
            "webp": record(&turntable_dir.join("output_turntable.webp"))?,
            "manifest": turntable,
        },
    });
    std::fs::write(
        bundle.join(MANIFEST_NAME),
        serde_json::to_vec_pretty(&manifest).map_err(|err| IdolError::Io(err.to_string()))?,
    )
    .map_err(|err| IdolError::Io(format!("write manifest: {err}")))?;
    Ok(manifest)
}

/// The supervisor is a unix mechanism; other platforms get the named gap
/// (the same shape the sidecar seam itself reports).
#[cfg(not(unix))]
pub async fn run(
    _job: &IdolJob,
    _registry: &Registry,
    _settings: &IdolSettings,
    _cancel: CancellationToken,
) -> Result<Value, IdolError> {
    Err(IdolError::SidecarDisabled)
}

/// One bundle file recorded as name + sha256 + bytes (the sha chain links).
fn record(path: &Path) -> Result<Value, IdolError> {
    let bytes = std::fs::read(path)
        .map_err(|err| IdolError::Io(format!("read {}: {err}", path.display())))?;
    let name = path
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .unwrap_or_default()
        .to_owned();
    Ok(json!({ "name": name, "sha256": sha256_hex(&bytes), "bytes": bytes.len() }))
}

/// Lowercase hex SHA-256 of `bytes` (the same digest form the artifacts
/// store and the other bundle sidecars use).
fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(bytes) {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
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

#[cfg(test)]
#[path = "idol/tests.rs"]
mod tests;
