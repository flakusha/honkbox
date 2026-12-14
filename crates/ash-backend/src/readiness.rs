//! Per-family readiness markers derived from real checkpoint facts.
//!
//! One stable line per checkpoint: the accepted header, the subset key audit
//! and the real execution scope. A marker never claims whole-family
//! availability — SD 2 stays blocked until a family spec exists and SDXL
//! stays inspection-only, because that is the truth of this backend.
//!
//! The facts live here, next to the audits that produce them: the CLI only
//! prints the line, so no caller can pair a family label with another
//! family's audit.

use crate::checkpoint::CheckpointMap;
use crate::checkpoint_family::CheckpointFamily;

/// SD 1.5 marker when every audited subset key is present and usable.
const SD15_PASS: &str =
    "readiness: family=sd15 header=accepted keys=subset-audit-pass execution=reduced-sd15-path";
/// SD 1.5 marker when an audited subset key is missing or unusable.
const SD15_INCOMPLETE: &str = "readiness: family=sd15 header=accepted keys=subset-audit-incomplete execution=reduced-sd15-path";
/// SD 2 marker: no SD 2 key manifest exists yet, so nothing is audited.
const SD2: &str =
    "readiness: family=sd2 header=accepted keys=family-spec-required execution=blocked-spec-only";
/// SDXL marker when the inspection audit passes.
#[cfg(feature = "ash-sd")]
const SDXL_PASS: &str =
    "readiness: family=sdxl header=accepted keys=subset-audit-pass execution=inspection-only";
/// SDXL marker when the inspection audit is incomplete.
#[cfg(feature = "ash-sd")]
const SDXL_INCOMPLETE: &str =
    "readiness: family=sdxl header=accepted keys=subset-audit-incomplete execution=inspection-only";

/// SD 1.5 subset key audit and the marker derived from it.
#[derive(Debug, PartialEq, Eq)]
pub struct Sd15Readiness {
    /// Required UNet keys: missing or dtype-unconvertible.
    pub unet: crate::sd15_keys::KeyAudit,
    /// Required CLIP tower tensors: missing or wrongly shaped.
    pub clip: crate::clip_checkpoint::ClipAudit,
    /// Stable one-line marker.
    pub marker: &'static str,
}

/// Audit the SD 1.5 subset keys and derive the marker from that audit.
pub fn sd15_readiness(map: &CheckpointMap) -> Sd15Readiness {
    let unet = crate::sd15_keys::audit(map);
    let clip = crate::clip_checkpoint::audit(map, crate::clip_checkpoint::SD15_CLIP);
    let marker = if unet.is_ready() && clip.is_ready() {
        SD15_PASS
    } else {
        SD15_INCOMPLETE
    };
    Sd15Readiness { unet, clip, marker }
}

/// SD 2 marker: the family has no key manifest yet, so execution is blocked.
///
/// The SD 1.5 audits are deliberately not reused here — SD 2 has its own
/// spec (`FEAT-ash-sd2-spec`) and no key manifest until then.
pub fn sd2_marker() -> &'static str {
    SD2
}

/// SDXL marker from the real inspection readiness.
#[cfg(feature = "ash-sd")]
pub fn sdxl_marker(readiness: &crate::sdxl::SdxlReadiness) -> &'static str {
    if readiness.unet_ready && readiness.clip_ready {
        SDXL_PASS
    } else {
        SDXL_INCOMPLETE
    }
}

/// Named rejection for a family this backend does not support.
pub fn unsupported_family(family: CheckpointFamily) -> String {
    format!("unsupported checkpoint family: {}", family.label())
}

#[cfg(test)]
#[path = "readiness/tests.rs"]
mod tests;
