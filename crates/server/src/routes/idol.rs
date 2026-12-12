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
//! Contract risk (honest, mirrors `splat_turntable`): the sidecar surface
//! (`python -m idol.sample --image --mode --seed --num_gaussians
//! --device --output_dir --weights`), its output file names and the
//! camera-seed shape handed to the turntable job are fixed by this module,
//! but no real model/GPU/uv env exists here — the fake-binary tests pin the
//! argv and bundle contract, and the first real run is the round-trip check.

#![allow(clippy::module_name_repetitions)]

use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(test)]
use crate::artifacts::Registry;
#[cfg(all(test, unix))]
use tokio_util::sync::CancellationToken;

#[cfg(test)]
pub use self::check::check;
pub use self::error::IdolError;
#[cfg(test)]
pub use self::run::run;
// the sha-chain tests reach the helper through `super::*`
#[cfg(all(test, unix))]
pub(crate) use self::bundle::sha256_hex;

#[path = "idol/bundle.rs"]
mod bundle;
#[path = "idol/check.rs"]
mod check;
#[path = "idol/error.rs"]
mod error;
#[path = "idol/run.rs"]
mod run;
#[cfg(unix)]
#[path = "idol/stage.rs"]
mod stage;

#[cfg(test)]
#[path = "idol/tests.rs"]
mod tests;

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
/// (`DINOv3` ViT-H+/16 + FLUX.2-dev VAE + the 1.8B denoiser/decoder stack).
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
/// Turntable frame edge (within `splat_turntable`'s `MAX_EDGE`).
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
        let venv = crate::routes::runtime_config::python_venv();
        let env_root = venv
            .as_deref()
            .and_then(Path::parent)
            .map(|parent| parent.join("idol"));
        Self {
            python_enabled: crate::routes::runtime_config::python_enabled(),
            env_root,
            uv_bin: std::env::var_os(UV_ENV)
                .map_or_else(|| PathBuf::from(DEFAULT_UV), PathBuf::from),
            hf_token: std::env::var(HF_TOKEN_ENV).ok().filter(|t| !t.is_empty()),
            sync_enabled: std::env::var(SYNC_ENV).is_ok_and(|v| v == "1"),
            timeout: Duration::from_secs(crate::routes::runtime_config::python_timeout_secs()),
            vkgs: honkbox_external_tools::splat_turntable::binary(),
            ffmpeg: std::env::var_os(FFMPEG_ENV)
                .map_or_else(|| PathBuf::from(DEFAULT_FFMPEG), PathBuf::from),
        }
    }
}
