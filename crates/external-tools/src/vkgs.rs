//! Prebuilt `vk_gaussian_splatting` renderer probe (TASK-splat-render-vkgs-probe).
//!
//! The binary is opt-in: [`binary`] reads `HONKBOX_VKGS` and falls back to
//! `vk_gaussian_splatting` on `PATH`. Nothing is linked, downloaded or rendered
//! at discovery time — the probe only proves the executable can answer a
//! version request and records the sequencefile contract a job driver must
//! use. GPU work (RADV vs NVIDIA pipelines, one screenshot from a `.ply`)
//! stays a job concern, never a startup probe.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::{Capability, Status, ToolId, Unavailable, probe_version, status_from_probe};

/// Environment variable naming the renderer binary (operator-supplied path).
pub const VKGS_ENV: &str = "HONKBOX_VKGS";

/// Binary used when [`VKGS_ENV`] is unset.
pub const DEFAULT_VKGS: &str = "vk_gaussian_splatting";

/// The headless automation contract exposed as a capability detail.
///
/// A job writes a `.cfg` sequencefile with `SEQUENCE` blocks, selects a camera
/// preset and pipeline with `--activateCameraPreset` / `--pipeline`, and asks
/// for one frame with `--screenshot`. The probe records this contract; it does
/// not claim a render succeeded on this box.
pub const SEQUENCEFILE_CONTRACT: &str = "sequencefile .cfg: SEQUENCE blocks; \
    --activateCameraPreset <name>; --pipeline <name>; --screenshot <path>; \
    one headless frame from a .ply; no GPU render exercised by the probe";

/// The configured renderer binary (never a value from a request).
#[must_use]
pub fn binary() -> PathBuf {
    std::env::var_os(VKGS_ENV).map_or_else(|| PathBuf::from(DEFAULT_VKGS), PathBuf::from)
}

/// Probe the binary's version and record what a renderer job can drive.
pub fn probe(binary: &Path, timeout: Duration) -> Result<(String, Vec<Capability>), Unavailable> {
    let version = probe_version(binary, timeout)?;
    Ok((
        version,
        vec![
            Capability::SplatRender,
            Capability::Sequencefile,
            Capability::detail(SEQUENCEFILE_CONTRACT),
        ],
    ))
}

/// 501-ready status for the renderer: absent, broken, or available with its
/// version and the sequencefile contract.
#[must_use]
pub fn status(binary: &Path, timeout: Duration) -> Status {
    status_from_probe(ToolId::SplatRenderer, probe(binary, timeout))
}

#[cfg(test)]
#[path = "vkgs/tests.rs"]
mod tests;
