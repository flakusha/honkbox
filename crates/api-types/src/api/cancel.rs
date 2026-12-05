//! Cancel checkpoint taxonomy DTOs (`GET /v1/capabilities`
//! `cancel_checkpoints`): where a cancel mark can actually stop each job
//! kind, and what a cancel therefore means.

use super::{Deserialize, Serialize, TS, ToSchema};

/// Where a cooperative cancel mark can stop a job kind. The vocabulary is
/// closed: `none` | `boundary` | `token_poll` | `engine_abort` |
/// `process_group_kill`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum CancelCheckpointClass {
    /// One blocking call: the mark is observed only after completion.
    None,
    /// Between named stages of a plan (command plans, `ComfyUI` workflow
    /// steps, Blender stage markers).
    Boundary,
    /// Between small work units (streamed tokens, image-ops inputs, OCR
    /// pages).
    TokenPoll,
    /// Bridged into the engine: sampling aborts mid-run (`sd_cancel_generation`).
    EngineAbort,
    /// The supervised process group is killed (`OpenSCAD`).
    ProcessGroupKill,
}

impl CancelCheckpointClass {
    /// Wire label.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Boundary => "boundary",
            Self::TokenPoll => "token_poll",
            Self::EngineAbort => "engine_abort",
            Self::ProcessGroupKill => "process_group_kill",
        }
    }
}

/// What a cancel mark leads to for a job kind. A mark is a REQUEST; only
/// an interruptible kind stops early.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum CancelDisposition {
    /// The kind honors the mark at its checkpoint; partial work is discarded.
    CancelledEarly,
    /// The kind cannot stop early: the mark is recorded and the work runs
    /// to completion.
    CompletedAfterCancel,
}

/// One row of the published cancel table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct CancelCheckpointRow {
    /// Job kind label (`GET /v1/jobs` `kind`).
    pub kind: String,
    /// Where the mark can stop this kind.
    pub checkpoint_class: CancelCheckpointClass,
    /// Whether the route reports `interruptible: true` for this kind.
    pub interruptible: bool,
    /// What a cancel mark leads to.
    pub disposition: CancelDisposition,
}

/// Cancel checkpoint taxonomy (`Capabilities::cancel_checkpoints`): one row
/// per job kind, derived from the same `JobKind` table `GET /v1/jobs` labels
/// come from. Additive optional field per the API version policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, TS, ToSchema)]
pub struct CancelCheckpointsCapability {
    /// One row per job kind, in registry declaration order.
    pub rows: Vec<CancelCheckpointRow>,
    /// The cooperative-cancel rule stated once: a cancel mark alone never
    /// implies an interruption.
    pub note: String,
}
