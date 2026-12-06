//! Probe-first sd.cpp backend/device specificity ladder.
//!
//! This is deliberately OUTSIDE the `ToolId` registry: no enum, `ALL` array,
//! probe path or capability flag changes here. It consumes already-probed
//! rows and chooses the most specific OK row; an unprobed or failed row is
//! never selected, and an exhausted ladder is an error rather than a silent
//! default. The server maps the error onto its existing admission error.

use std::fmt;

/// Probe truth for one environment row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SdCppProbeStatus {
    /// The probe proved this row usable.
    Ok,
    /// No probe result for this row: it must never be selected.
    Missing,
    /// The probe ran and failed; the reason is diagnostics only.
    Failed(String),
}

impl SdCppProbeStatus {
    /// Stable reason label for diagnostics (never a capability claim).
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Missing => "not_probed",
            Self::Failed(_) => "probe_failed",
        }
    }
}

/// One probed sd.cpp backend/device environment row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SdCppProbeRow {
    /// Backend id (for example `sd-cpp`).
    pub backend: String,
    /// Device label (for example `gpu:0`).
    pub device: String,
    /// Vendor label of the device.
    pub vendor: String,
    /// What the probe learned about this row.
    pub status: SdCppProbeStatus,
}

/// The four specificity steps, most specific first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SdCppLadderStep {
    /// Explicit `(backend, device)` pair.
    PipelineDevice,
    /// Device match with any backend.
    Device,
    /// Vendor match with any device.
    Vendor,
    /// Backend default (any probed-ok row for the backend).
    Backend,
}

impl SdCppLadderStep {
    /// Stable diagnostic label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::PipelineDevice => "pipeline_device",
            Self::Device => "device",
            Self::Vendor => "vendor",
            Self::Backend => "backend",
        }
    }
}

/// Why one candidate row was skipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SdCppSkipReason {
    /// No probe result exists for the row.
    NotProbed,
    /// The probe ran but reported a failure.
    ProbeFailed(String),
}

impl SdCppSkipReason {
    /// Stable diagnostic label.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::NotProbed => "not_probed",
            Self::ProbeFailed(_) => "probe_failed",
        }
    }
}

/// Additive diagnostic for one skipped candidate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SdCppSkip {
    /// Ladder step that considered the row.
    pub step: SdCppLadderStep,
    /// Backend of the skipped row.
    pub backend: String,
    /// Device of the skipped row.
    pub device: String,
    /// Named skip reason.
    pub reason: SdCppSkipReason,
}

/// The chosen row and the reasons every earlier candidate was skipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SdCppSelection {
    /// Specificity step that produced the choice.
    pub step: SdCppLadderStep,
    /// The probed-ok row selected for the job.
    pub row: SdCppProbeRow,
    /// Rows considered and rejected before the choice (additive only).
    pub skipped: Vec<SdCppSkip>,
}

/// One typed error for an exhausted ladder: the server maps it onto its
/// existing admission error; no capability is advertised for any row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SdCppLadderError {
    /// Stable named code.
    pub code: &'static str,
    /// Backend the ladder failed to resolve.
    pub backend: String,
    /// Every candidate the ladder skipped.
    pub skipped: Vec<SdCppSkip>,
}

impl fmt::Display for SdCppLadderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: no probed-ok row for backend '{}' ({} skipped)",
            self.code,
            self.backend,
            self.skipped.len()
        )
    }
}

impl std::error::Error for SdCppLadderError {}

/// Record one skipped row, but never the same row/reason twice: a row can
/// be considered by several steps and the diagnostics stay additive, not
/// duplicated.
fn note_skip(
    skipped: &mut Vec<SdCppSkip>,
    step: SdCppLadderStep,
    row: &SdCppProbeRow,
    reason: SdCppSkipReason,
) {
    if skipped.iter().any(|skip| {
        skip.backend == row.backend && skip.device == row.device && skip.reason == reason
    }) {
        return;
    }
    skipped.push(SdCppSkip {
        step,
        backend: row.backend.clone(),
        device: row.device.clone(),
        reason,
    });
}

/// First OK row matching `predicate`; every matching non-OK row is recorded
/// with a named reason and the ladder continues.
fn first_ok<'a>(
    rows: &'a [SdCppProbeRow],
    step: SdCppLadderStep,
    predicate: impl Fn(&SdCppProbeRow) -> bool,
    skipped: &mut Vec<SdCppSkip>,
) -> Option<&'a SdCppProbeRow> {
    for row in rows.iter().filter(|row| predicate(row)) {
        match &row.status {
            SdCppProbeStatus::Ok => return Some(row),
            SdCppProbeStatus::Missing => {
                note_skip(skipped, step, row, SdCppSkipReason::NotProbed);
            }
            SdCppProbeStatus::Failed(reason) => {
                note_skip(
                    skipped,
                    step,
                    row,
                    SdCppSkipReason::ProbeFailed(reason.clone()),
                );
            }
        }
    }
    None
}

/// Resolve the most specific probed-ok row: `(backend, device)`, then
/// `device`, then `vendor`, then the backend default. Each step is admitted
/// only through `first_ok`, so an unprobed or failed row is never chosen.
#[must_use]
pub fn select_sdcpp(
    rows: &[SdCppProbeRow],
    backend: &str,
    device: Option<&str>,
    vendor: Option<&str>,
) -> Result<SdCppSelection, SdCppLadderError> {
    let mut skipped = Vec::new();
    if let Some(row) = device.and_then(|device| {
        first_ok(
            rows,
            SdCppLadderStep::PipelineDevice,
            |row| row.backend == backend && row.device == device,
            &mut skipped,
        )
    }) {
        return Ok(SdCppSelection {
            step: SdCppLadderStep::PipelineDevice,
            row: row.clone(),
            skipped,
        });
    }
    if let Some(row) = device.and_then(|device| {
        first_ok(
            rows,
            SdCppLadderStep::Device,
            |row| row.device == device,
            &mut skipped,
        )
    }) {
        return Ok(SdCppSelection {
            step: SdCppLadderStep::Device,
            row: row.clone(),
            skipped,
        });
    }
    if let Some(row) = vendor.and_then(|vendor| {
        first_ok(
            rows,
            SdCppLadderStep::Vendor,
            |row| row.vendor == vendor,
            &mut skipped,
        )
    }) {
        return Ok(SdCppSelection {
            step: SdCppLadderStep::Vendor,
            row: row.clone(),
            skipped,
        });
    }
    if let Some(row) = first_ok(
        rows,
        SdCppLadderStep::Backend,
        |row| row.backend == backend,
        &mut skipped,
    ) {
        return Ok(SdCppSelection {
            step: SdCppLadderStep::Backend,
            row: row.clone(),
            skipped,
        });
    }
    Err(SdCppLadderError {
        code: "sd_cpp_backend_unavailable",
        backend: backend.to_owned(),
        skipped,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(backend: &str, device: &str, vendor: &str, status: SdCppProbeStatus) -> SdCppProbeRow {
        SdCppProbeRow {
            backend: backend.to_owned(),
            device: device.to_owned(),
            vendor: vendor.to_owned(),
            status,
        }
    }

    fn ok(backend: &str, device: &str, vendor: &str) -> SdCppProbeRow {
        row(backend, device, vendor, SdCppProbeStatus::Ok)
    }

    /// The most specific probed-ok row wins regardless of row order.
    #[test]
    fn explicit_pipeline_device_beats_every_broader_row() {
        let rows = [
            ok("sd-cpp", "cpu:0", "vendor-a"),
            ok("other", "cpu:1", "nvidia"),
            ok("other", "gpu:0", "vendor-b"),
            ok("sd-cpp", "gpu:0", "nvidia"),
        ];
        let selected = select_sdcpp(&rows, "sd-cpp", Some("gpu:0"), Some("nvidia")).unwrap();
        assert_eq!(selected.step, SdCppLadderStep::PipelineDevice);
        assert_eq!(selected.step.label(), "pipeline_device");
        assert_eq!(selected.row.backend, "sd-cpp");
        assert_eq!(selected.row.device, "gpu:0");
        assert!(selected.skipped.is_empty());
    }

    /// A failed explicit row is skipped with a named reason and the device
    /// step still gets a chance.
    #[test]
    fn failed_row_skips_with_named_reason_and_continues() {
        let rows = [
            row(
                "sd-cpp",
                "gpu:0",
                "nvidia",
                SdCppProbeStatus::Failed("probe timeout".to_owned()),
            ),
            ok("other", "gpu:0", "nvidia"),
        ];
        let selected = select_sdcpp(&rows, "sd-cpp", Some("gpu:0"), Some("nvidia")).unwrap();
        assert_eq!(selected.step, SdCppLadderStep::Device);
        assert_eq!(selected.row.backend, "other");
        assert_eq!(selected.skipped.len(), 1);
        assert_eq!(selected.skipped[0].step, SdCppLadderStep::PipelineDevice);
        assert_eq!(selected.skipped[0].reason.label(), "probe_failed");
        assert_eq!(
            selected.skipped[0].reason,
            SdCppSkipReason::ProbeFailed("probe timeout".to_owned())
        );
    }

    /// A row with no probe result is never selected; the vendor step may
    /// still choose a different probed-ok row.
    #[test]
    fn unprobed_row_is_never_selected() {
        let rows = [
            row("sd-cpp", "gpu:0", "nvidia", SdCppProbeStatus::Missing),
            ok("other", "gpu:0", "nvidia"),
        ];
        let selected = select_sdcpp(&rows, "sd-cpp", None, Some("nvidia")).unwrap();
        assert_eq!(selected.step, SdCppLadderStep::Vendor);
        assert_eq!(selected.row.backend, "other");
        assert!(
            selected
                .skipped
                .iter()
                .any(|skip| skip.reason == SdCppSkipReason::NotProbed)
        );
    }

    /// With no device or vendor request the backend default is the last
    /// admitted step.
    #[test]
    fn backend_default_is_the_last_step() {
        let rows = [ok("sd-cpp", "cpu:0", "vendor-a")];
        let selected = select_sdcpp(&rows, "sd-cpp", None, None).unwrap();
        assert_eq!(selected.step, SdCppLadderStep::Backend);
        assert_eq!(selected.step.label(), "backend");
        assert_eq!(selected.row.device, "cpu:0");
    }

    /// An exhausted ladder is a typed admission error, never a silent
    /// fallback to an unprobed row.
    #[test]
    fn exhausted_ladder_rejects_instead_of_defaulting() {
        let rows = [
            row(
                "sd-cpp",
                "gpu:0",
                "nvidia",
                SdCppProbeStatus::Failed("bad output".to_owned()),
            ),
            row("sd-cpp", "cpu:0", "vendor-a", SdCppProbeStatus::Missing),
        ];
        let err = select_sdcpp(&rows, "sd-cpp", Some("gpu:0"), Some("nvidia")).unwrap_err();
        assert_eq!(err.code, "sd_cpp_backend_unavailable");
        assert_eq!(err.backend, "sd-cpp");
        assert!(err.to_string().contains("sd_cpp_backend_unavailable"));
        assert!(
            err.skipped
                .iter()
                .any(|skip| skip.reason.label() == "probe_failed")
        );
        assert!(
            err.skipped
                .iter()
                .any(|skip| skip.reason.label() == "not_probed")
        );
        assert!(
            err.skipped
                .iter()
                .any(|skip| skip.step == SdCppLadderStep::Backend)
        );
    }
}
