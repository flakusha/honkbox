//! `UniRig` auto-rig probe (TASK-unirig-probe).
//!
//! Upstream `UniRig` is MIT; loop-lore's `ComfyUI` wrapper is GPL-3.0, so honkbox
//! drives only a direct, operator-supplied binary. It is opt-in via
//! `HONKBOX_UNIRIG` (default `unirig` on `PATH`), never linked or vendored, and
//! never runs mesh fixtures at discovery time. The probe proves the binary
//! can answer a version request; bone plausibility and zero unweighted
//! vertices belong to a later job, not to a startup probe.

use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::{Capability, Status, ToolId, Unavailable, probe_version, status_from_probe};

/// Environment variable naming the rigger binary (operator-supplied path).
pub const UNIRIG_ENV: &str = "HONKBOX_UNIRIG";

/// Binary used when [`UNIRIG_ENV`] is unset.
pub const DEFAULT_UNIRIG: &str = "unirig";

/// The configured rigger binary (never a value from a request).
#[must_use]
pub fn binary() -> PathBuf {
    std::env::var_os(UNIRIG_ENV).map_or_else(|| PathBuf::from(DEFAULT_UNIRIG), PathBuf::from)
}

/// Probe the rigger's version.
pub fn probe(binary: &Path, timeout: Duration) -> Result<(String, Vec<Capability>), Unavailable> {
    let version = probe_version(binary, timeout)?;
    Ok((version, vec![Capability::AutoRig]))
}

/// 501-ready status: absent, broken, or available with its version.
#[must_use]
pub fn status(binary: &Path, timeout: Duration) -> Status {
    status_from_probe(ToolId::Unirig, probe(binary, timeout))
}

#[cfg(test)]
#[path = "unirig/tests.rs"]
mod tests;
