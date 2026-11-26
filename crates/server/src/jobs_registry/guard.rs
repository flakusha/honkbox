use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use tokio_util::sync::CancellationToken;

use honkbox_api_types::JobEventType;

use crate::jobs::JobPhase;

use super::state::{EventBus, JobEntry};

/// Registry id + cancel token + a handle to the OWNING registry; dropping
/// it unregisters the job from that registry, so a guard must live exactly
/// as long as the request that owns the work. The drop emits `job_finished`
/// on the lifecycle channel (`cancelled` = the token had been marked — for
/// a non-interruptible job the work still ran to completion).
#[derive(Debug)]
pub(crate) struct JobGuard {
    pub(super) entries: Arc<Mutex<HashMap<String, JobEntry>>>,
    pub(super) bus: Arc<EventBus>,
    pub(super) id: String,
    pub(super) token: CancellationToken,
}

impl JobGuard {
    /// Registry id (stamped as the `X-Job-Id` response header).
    pub(crate) fn id(&self) -> &str {
        &self.id
    }

    /// Cooperative-stop token; the route checks this between work units.
    pub(crate) fn token(&self) -> &CancellationToken {
        &self.token
    }
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        let entry = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.id);
        if let Some(entry) = entry {
            // The guard's own token says whether a cancel had been marked;
            // what the work actually did with it is the `interruptible`
            // contract (documented on the event DTO).
            let cancelled = self.token.is_cancelled();
            // Nothing here observes an early stop: the token may be marked,
            // but the work ran to its own end. The finished event's
            // `cancelled` flag is the named token flag; phase stays Finished.
            debug_assert_eq!(JobPhase::terminal(false), JobPhase::Finished);
            self.bus
                .publish(entry.to_event(JobEventType::Finished, cancelled));
        }
    }
}
