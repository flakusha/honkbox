//! Named lifecycle for honkbox-owned records of externally driven work.
//!
//! loop-lore executes `ComfyUI` workflows outside honkbox; honkbox still owns
//! the job record. The registry's built-in phases are derived from the cancel
//! token at snapshot time and have no transition-order validation. This
//! module adds the closed state vocabulary and rejects illegal pairs before
//! the record changes or any event/bundle side effect happens. Legal states
//! project onto the existing `JobPhase`/event names; no new wire vocabulary.

use std::fmt;

use crate::jobs::JobPhase;

/// Closed state vocabulary of one externally driven orchestration record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExternalJobState {
    /// The honkbox-owned record exists; external work is not admitted yet.
    Created,
    /// The external workflow is admitted and running.
    Running,
    /// Cancel was requested; the external worker has not acknowledged it.
    Cancelling,
    /// The external workflow reported success.
    Completed,
    /// The external workflow reported failure.
    Failed,
    /// The external worker acknowledged the cancel.
    Cancelled,
}

impl ExternalJobState {
    /// Every state, in a fixed order for exhaustive transition tables.
    #[allow(dead_code)] // exhaustiveness table lives in the integration test
    pub(crate) const ALL: [Self; 6] = [
        Self::Created,
        Self::Running,
        Self::Cancelling,
        Self::Completed,
        Self::Failed,
        Self::Cancelled,
    ];

    /// Stable diagnostic label, never user data.
    #[allow(dead_code)] // exercised by the exhaustive transition test
    #[must_use]
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Created => "created",
            Self::Running => "running",
            Self::Cancelling => "cancelling",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    /// Project onto the existing admission phase; no new wire field.
    #[allow(dead_code)] // exercised by the exhaustive transition test
    #[must_use]
    pub(crate) fn phase(self) -> JobPhase {
        match self {
            Self::Created => JobPhase::Queued,
            Self::Running => JobPhase::Running,
            Self::Cancelling => JobPhase::CancelRequested,
            Self::Completed | Self::Failed => JobPhase::Finished,
            Self::Cancelled => JobPhase::Cancelled,
        }
    }

    /// The existing job event name for this state, or `None` where today's
    /// surface emits no event.
    #[allow(dead_code)] // exercised by the exhaustive transition test
    #[must_use]
    pub(crate) fn event_name(self) -> Option<&'static str> {
        self.phase().event_name()
    }

    /// The one legal-transition table. Terminal states have no outgoing edge.
    fn admits(self, next: Self) -> bool {
        matches!(
            (self, next),
            (Self::Created, Self::Running | Self::Cancelled)
                | (
                    Self::Running,
                    Self::Cancelling | Self::Completed | Self::Failed
                )
                | (Self::Cancelling, Self::Cancelled | Self::Failed)
        )
    }
}

/// One typed error for every rejected external transition: unknown id or
/// illegal pair, with a stable named code for callers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExternalTransitionError {
    /// Owning job id (never a prompt, path or user name).
    pub(crate) id: String,
    /// `None` when the id is not live; otherwise the state the record had.
    pub(crate) from: Option<ExternalJobState>,
    /// State the caller attempted to enter.
    pub(crate) to: ExternalJobState,
}

impl ExternalTransitionError {
    /// Named error code served to callers; never changes with wording.
    #[must_use]
    #[allow(clippy::unused_self)] // callers use the method shape on a typed error
    pub(crate) fn code(&self) -> &'static str {
        "job_illegal_transition"
    }

    /// An unknown id uses the same typed error as an illegal pair.
    pub(crate) fn unknown(id: &str, to: ExternalJobState) -> Self {
        Self {
            id: id.to_owned(),
            from: None,
            to,
        }
    }
}

impl fmt::Display for ExternalTransitionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.from {
            Some(from) => write!(
                f,
                "{}: job {} cannot go from {} to {}",
                self.code(),
                self.id,
                from.label(),
                self.to.label()
            ),
            None => write!(f, "{}: no live job {}", self.code(), self.id),
        }
    }
}

impl std::error::Error for ExternalTransitionError {}

/// The honkbox-owned record of one workflow loop-lore drives externally.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExternalJobRecord {
    /// Owning job id; also used in the typed error.
    pub(crate) id: String,
    state: ExternalJobState,
}

impl ExternalJobRecord {
    /// Start a record in `Created`; no external work is admitted by this call.
    pub(crate) fn new(id: &str) -> Self {
        Self {
            id: id.to_owned(),
            state: ExternalJobState::Created,
        }
    }

    /// Current named state.
    #[allow(dead_code)] // exercised by the exhaustive transition test
    #[must_use]
    pub(crate) fn state(&self) -> ExternalJobState {
        self.state
    }

    /// Validate before mutation: an illegal pair leaves the record untouched
    /// and returns one typed error carrying id, source state and target.
    pub(crate) fn transition(
        &mut self,
        to: ExternalJobState,
    ) -> Result<ExternalJobState, ExternalTransitionError> {
        if !self.state.admits(to) {
            return Err(ExternalTransitionError {
                id: self.id.clone(),
                from: Some(self.state),
                to,
            });
        }
        self.state = to;
        Ok(to)
    }
}
