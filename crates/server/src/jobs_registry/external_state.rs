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

#[cfg(test)]
mod tests {
    use super::*;

    /// The seven legal edges, in grid order. The 6x6 exhaustive walk lives
    /// here; `tests/scheduler_lifecycle.rs` pins registry wiring separately
    /// (`registry_rejects_illegal_external_transition_before_mutation`).
    const LEGAL: [(ExternalJobState, ExternalJobState); 7] = [
        (ExternalJobState::Created, ExternalJobState::Running),
        (ExternalJobState::Created, ExternalJobState::Cancelled),
        (ExternalJobState::Running, ExternalJobState::Cancelling),
        (ExternalJobState::Running, ExternalJobState::Completed),
        (ExternalJobState::Running, ExternalJobState::Failed),
        (ExternalJobState::Cancelling, ExternalJobState::Cancelled),
        (ExternalJobState::Cancelling, ExternalJobState::Failed),
    ];

    /// Position of a state in `ALL`. No wildcard arm: a new variant is a
    /// compile error here, never a silently untested state.
    fn position(state: ExternalJobState) -> usize {
        match state {
            ExternalJobState::Created => 0,
            ExternalJobState::Running => 1,
            ExternalJobState::Cancelling => 2,
            ExternalJobState::Completed => 3,
            ExternalJobState::Failed => 4,
            ExternalJobState::Cancelled => 5,
        }
    }

    /// Reach `state` through legal steps only, so a table test never
    /// smuggles an illegal transition in through its own fixture.
    fn record_in(id: &str, state: ExternalJobState) -> ExternalJobRecord {
        let mut record = ExternalJobRecord::new(id);
        match state {
            ExternalJobState::Created => {}
            ExternalJobState::Cancelled => {
                record
                    .transition(ExternalJobState::Cancelled)
                    .expect("created work can be cancelled");
            }
            other => {
                record
                    .transition(ExternalJobState::Running)
                    .expect("created work can start");
                if other != ExternalJobState::Running {
                    record.transition(other).expect("running work can advance");
                }
            }
        }
        assert_eq!(record.state(), state, "fixture must reach {state:?}");
        record
    }

    /// What a rejected pair renders.
    fn illegal_message(id: &str, from: ExternalJobState, to: ExternalJobState) -> String {
        format!(
            "job_illegal_transition: job {id} cannot go from {} to {}",
            from.label(),
            to.label(),
        )
    }

    /// A record starts in `Created`: the honkbox-owned entry exists, no
    /// external work is admitted, and the phase snapshot reads `queued`.
    #[test]
    fn new_record_starts_in_created_owning_its_id() {
        let record = ExternalJobRecord::new("job_01ARZ3NDEKTSV4RRFFQ69G5FAZ");
        assert_eq!(record.id, "job_01ARZ3NDEKTSV4RRFFQ69G5FAZ");
        assert_eq!(record.state(), ExternalJobState::Created);
        assert_eq!(record.state().phase(), JobPhase::Queued);
    }

    /// `ALL` is the fixed-order iteration source of every table test: one
    /// slot per state, in declaration order.
    #[test]
    fn all_lists_every_state_once_in_declaration_order() {
        for (index, state) in ExternalJobState::ALL.iter().enumerate() {
            assert_eq!(position(*state), index, "{state:?}");
            assert_eq!(ExternalJobState::ALL[index], *state);
        }
        assert_eq!(ExternalJobState::ALL.len(), 6);
    }

    /// Every state projects onto an existing phase and event — no new wire
    /// vocabulary. A cancel request and its acknowledgement are different
    /// states with different phases; both outcomes of finished work share
    /// one phase and one event.
    #[test]
    fn states_project_onto_the_existing_phase_and_event_names() {
        let cases = [
            (ExternalJobState::Created, "created", JobPhase::Queued, None),
            (
                ExternalJobState::Running,
                "running",
                JobPhase::Running,
                Some("job_registered"),
            ),
            (
                ExternalJobState::Cancelling,
                "cancelling",
                JobPhase::CancelRequested,
                Some("job_cancelled"),
            ),
            (
                ExternalJobState::Completed,
                "completed",
                JobPhase::Finished,
                Some("job_finished"),
            ),
            (
                ExternalJobState::Failed,
                "failed",
                JobPhase::Finished,
                Some("job_finished"),
            ),
            (
                ExternalJobState::Cancelled,
                "cancelled",
                JobPhase::Cancelled,
                Some("job_finished"),
            ),
        ];
        for (state, label, phase, event) in cases {
            assert_eq!(state.label(), label, "{state:?}");
            assert_eq!(state.phase(), phase, "{state:?}");
            assert_eq!(state.event_name(), event, "{state:?}");
        }
    }

    /// No state is dead vocabulary: each is reachable from `Created`
    /// through legal edges only.
    #[test]
    fn every_state_is_reachable_from_created_through_legal_edges() {
        let mut reached = vec![ExternalJobState::Created];
        let mut frontier = 0;
        while let Some(&current) = reached.get(frontier) {
            frontier += 1;
            for next in ExternalJobState::ALL {
                let mut probe = record_in("job_reach", current);
                if probe.transition(next).is_ok() && !reached.contains(&next) {
                    reached.push(next);
                }
            }
        }
        assert_eq!(reached.len(), ExternalJobState::ALL.len(), "{reached:?}");
    }

    /// The whole six-by-six grid: exactly the seven edges above are
    /// accepted and return the entered state; every other pair is rejected
    /// with the one named error carrying id, source and target, its message
    /// names both states, and the record is left untouched.
    #[test]
    fn transition_table_accepts_exactly_the_seven_legal_edges() {
        let mut accepted = Vec::new();
        for from in ExternalJobState::ALL {
            for to in ExternalJobState::ALL {
                let mut record = record_in("job_table", from);
                let result = record.transition(to);
                assert_eq!(
                    result.is_ok(),
                    LEGAL.contains(&(from, to)),
                    "{from:?} -> {to:?}"
                );
                match result {
                    Ok(entered) => {
                        assert_eq!(entered, to);
                        accepted.push((from, to));
                    }
                    Err(err) => {
                        assert_eq!(
                            err,
                            ExternalTransitionError {
                                id: "job_table".to_owned(),
                                from: Some(from),
                                to,
                            }
                        );
                        assert_eq!(err.code(), "job_illegal_transition");
                        assert_eq!(err.to_string(), illegal_message("job_table", from, to));
                        assert_eq!(record.state(), from, "a rejected pair mutated the record");
                    }
                }
            }
        }
        assert_eq!(
            accepted, LEGAL,
            "the pinned edges, and only those, in grid order"
        );
    }

    /// A rejected pair yields the one typed error: the stable code, the
    /// owning id, the source state and the target. It is a plain error with
    /// no wrapped source, and the untouched record still accepts a legal
    /// step afterwards.
    #[test]
    fn illegal_pair_is_rejected_with_the_named_error_and_can_be_retried() {
        let mut record = ExternalJobRecord::new("job_01ARZ3NDEKTSV4RRFFQ69G5FAZ");
        let err = record
            .transition(ExternalJobState::Completed)
            .expect_err("created work cannot complete");
        assert_eq!(err.code(), "job_illegal_transition");
        assert_eq!(
            err,
            ExternalTransitionError {
                id: "job_01ARZ3NDEKTSV4RRFFQ69G5FAZ".to_owned(),
                from: Some(ExternalJobState::Created),
                to: ExternalJobState::Completed,
            }
        );
        assert_eq!(record.state(), ExternalJobState::Created);
        let boxed: Box<dyn std::error::Error> = Box::new(err);
        assert!(boxed.source().is_none());
        assert_eq!(
            boxed.to_string(),
            "job_illegal_transition: job job_01ARZ3NDEKTSV4RRFFQ69G5FAZ cannot go from created to completed"
        );
        assert_eq!(
            record.transition(ExternalJobState::Running),
            Ok(ExternalJobState::Running)
        );
    }

    /// A transition aimed at an id that is not live reports the same code
    /// with no source state, and its message says so instead of inventing
    /// one.
    #[test]
    fn unknown_id_error_has_no_source_state() {
        let err = ExternalTransitionError::unknown("job_gone", ExternalJobState::Running);
        assert_eq!(err.code(), "job_illegal_transition");
        assert_eq!(
            err,
            ExternalTransitionError {
                id: "job_gone".to_owned(),
                from: None,
                to: ExternalJobState::Running,
            }
        );
        assert_eq!(
            err.to_string(),
            "job_illegal_transition: no live job job_gone"
        );
    }
}
