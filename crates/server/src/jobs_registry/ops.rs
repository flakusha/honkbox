use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

use honkbox_api_types::{JobArtifactRef, JobEvent, JobEventType, JobInfo, NsfwAnnotation};

use crate::jobs::JobPhase;

use super::external_state::{ExternalJobRecord, ExternalJobState, ExternalTransitionError};
use super::guard::JobGuard;
use super::state::{
    ArtifactFrameMeta, CancelOutcome, JobEntry, JobKind, MAX_ARTIFACT_REFS, Registry,
};

impl Registry {
    /// Register one job; returns the guard whose drop unregisters it.
    /// `interruptible` must reflect what the route actually checks (see the
    /// module docs) — it is the honesty contract of the cancel endpoint.
    pub(crate) fn register(
        &self,
        kind: JobKind,
        model: Option<String>,
        interruptible: bool,
    ) -> JobGuard {
        self.register_on_device(kind, model, interruptible, None)
    }

    /// Register one job together with the GPU device label chosen by the
    /// residency ledger (e.g. `Some("gpu:0")`, or `None` for CPU-only jobs).
    pub(crate) fn register_on_device(
        &self,
        kind: JobKind,
        model: Option<String>,
        interruptible: bool,
        device: Option<String>,
    ) -> JobGuard {
        let id = format!("job_{}", ulid::Ulid::new());
        let token = CancellationToken::new();
        let started_at_ms = now_ms();
        // Central emit stamps `seq`; the entry keys its oldest-first order
        // on the registered event `seq` (timestamps tie at ms resolution).
        let assigned = self.bus.publish(JobEvent {
            seq: 0,
            event: JobEventType::Registered,
            id: id.clone(),
            kind: kind.label().to_owned(),
            model: model.clone(),
            started_at_ms,
            interruptible,
            cancelled: false,
            step: None,
            total_steps: None,
            pct: None,
            artifact_id: None,
            sha256: None,
            size_bytes: None,
            artifact_name: None,
            artifact_kind: None,
            artifact_index: None,
            artifact_primary: None,
            annotations: None,
            stage_index: None,
            stage_id: None,
        });
        let entry = JobEntry {
            id: id.clone(),
            token: token.clone(),
            kind,
            model,
            started_at_ms,
            seq: assigned,
            interruptible,
            artifacts: Vec::new(),
            device,
            external: ExternalJobRecord::new(&id),
        };
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(id.clone(), entry);
        // The bounded job-kind counter (no user data reaches the label).
        crate::metrics::note_job_started(kind.label());
        JobGuard {
            entries: Arc::clone(&self.entries),
            bus: Arc::clone(&self.bus),
            id,
            token,
        }
    }

    /// Mark a live job's token and return BOTH facts separately. `Some` =
    /// the id was found (freshly marked or already cancelled in flight):
    /// `cancelled` says the token was marked, `interruptible` says the route
    /// can actually stop early. `None` = unknown id (never registered, or
    /// its request already ended). Emits `job_cancelled` — a cancel was
    /// REQUESTED, not a completion — when the id was found.
    pub(crate) fn cancel(&self, id: &str) -> Option<CancelOutcome> {
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = entries.get_mut(id)?;
        entry.token.cancel();
        let cancelled = entry.token.is_cancelled();
        let interruptible = entry.interruptible;
        // Central emit (same contract as `register`); publish touches
        // only the bus, never the entries map, so holding the entries lock
        // here cannot invert any lock order.
        self.bus
            .publish(entry.to_event(JobEventType::Cancelled, cancelled));
        Some(CancelOutcome {
            cancelled,
            interruptible,
        })
    }

    /// Drive one externally driven job record through a named transition.
    ///
    /// loop-lore owns the external workflow; honkbox owns this record. The
    /// pair is validated BEFORE the entry is touched and before any event or
    /// bundle side effect, so an illegal transition is inert. Legal states
    /// project onto the existing job/event surface via `phase()`.
    #[allow(dead_code)] // driven by external orchestration, not by built-in routes
    pub(crate) fn transition_external(
        &self,
        id: &str,
        to: ExternalJobState,
    ) -> Result<ExternalJobState, ExternalTransitionError> {
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = entries
            .get_mut(id)
            .ok_or_else(|| ExternalTransitionError::unknown(id, to))?;
        entry.external.transition(to)
    }

    /// Live jobs, oldest first (registration order; deterministic even for
    /// same-millisecond registrations).
    pub(crate) fn list(&self) -> Vec<JobInfo> {
        let entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut rows: Vec<&JobEntry> = entries.values().collect();
        rows.sort_by_key(|entry| (entry.started_at_ms, entry.seq));
        rows.into_iter()
            .map(|entry| {
                // Read the token once, at snapshot time: a marked token is
                // a cancel request, never proof of an early stop.
                let cancelled_token = entry.token.is_cancelled();
                JobInfo {
                    id: entry.id.clone(),
                    kind: entry.kind.label().to_owned(),
                    model: entry.model.clone(),
                    started_at_ms: entry.started_at_ms,
                    interruptible: entry.interruptible,
                    artifacts: (!entry.artifacts.is_empty()).then(|| entry.artifacts.clone()),
                    phase: Some(JobPhase::snapshot(cancelled_token).label().to_owned()),
                    cancelled_token: Some(cancelled_token),
                    device: entry.device.clone(),
                }
            })
            .collect()
    }

    /// Subscribe to job lifecycle events (`GET /v1/events`). Only events
    /// emitted after the subscription are delivered live; pair with
    /// [`Registry::replay_since`] for cursor resume on reconnect.
    pub(crate) fn subscribe(&self) -> broadcast::Receiver<JobEvent> {
        self.bus.sender.subscribe()
    }

    /// Missed events after `cursor` from the retained window, oldest first
    /// (`GET /v1/events` reconnect replay). `Err(skipped)` when the cursor
    /// predates the window — the route owes one `events_dropped` frame.
    pub(crate) fn replay_since(&self, cursor: u64) -> Result<Vec<JobEvent>, u64> {
        self.bus.replay_since(cursor)
    }

    /// Emit an incremental `job_progress` event for a live job. Fire-and-forget
    /// like every other event; an unknown (already finished) id is a no-op.
    pub(crate) fn emit_progress(&self, id: &str, step: u32, total_steps: u32) {
        let mut event = {
            let entries = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(entry) = entries.get(id) else {
                return;
            };
            entry.to_event(JobEventType::Progress, false)
        };
        event.step = Some(step);
        event.total_steps = Some(total_steps);
        // Percentage of work done; no percentage exists without a total.
        event.pct = (total_steps > 0)
            .then(|| ((f64::from(step) / f64::from(total_steps)) * 100.0).clamp(0.0, 100.0));
        // The entries lock is already released; send only touches the channel.
        self.bus.publish(event);
    }

    /// Emit a `job_progress` event tagged with a command stage id and index.
    #[allow(dead_code)] // exercised by command executor and protocol tests
    pub(crate) fn emit_stage_progress(
        &self,
        id: &str,
        stage_id: &str,
        stage_index: u32,
        step: u32,
        total_steps: u32,
    ) {
        let mut event = {
            let entries = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(entry) = entries.get(id) else {
                return;
            };
            entry.to_event(JobEventType::Progress, false)
        };
        event.step = Some(step);
        event.total_steps = Some(total_steps);
        event.pct = (total_steps > 0)
            .then(|| ((f64::from(step) / f64::from(total_steps)) * 100.0).clamp(0.0, 100.0));
        event.stage_index = Some(stage_index);
        event.stage_id = Some(stage_id.to_owned());
        self.bus.publish(event);
    }

    /// Emit a `job_result` event for a live job: one produced artifact,
    /// identified by its content hash and its producer's own selection
    /// metadata. The bounded snapshot gets the same identity so a dropped
    /// frame can be reconciled. Fire-and-forget; unknown id is a no-op.
    pub(crate) fn emit_result(
        &self,
        id: &str,
        artifact_id: &str,
        sha256: &str,
        size_bytes: u64,
        meta: ArtifactFrameMeta<'_>,
    ) {
        let artifact = JobArtifactRef {
            artifact_id: artifact_id.to_owned(),
            name: meta.name.to_owned(),
            kind: meta.kind.to_owned(),
            index: meta.index,
            primary: meta.primary,
        };
        let mut event = {
            let mut entries = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(entry) = entries.get_mut(id) else {
                return;
            };
            if entry.artifacts.len() < MAX_ARTIFACT_REFS {
                entry.artifacts.push(artifact.clone());
            }
            entry.to_event(JobEventType::Result, false)
        };
        event.artifact_id = Some(artifact.artifact_id);
        event.sha256 = Some(sha256.to_owned());
        event.size_bytes = Some(size_bytes);
        event.artifact_name = Some(artifact.name);
        event.artifact_kind = Some(artifact.kind);
        event.artifact_index = Some(artifact.index);
        event.artifact_primary = Some(artifact.primary);
        self.bus.publish(event);
    }

    /// Emit a `job_result` event tagged with a command stage id and index.
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(crate) fn emit_stage_result(
        &self,
        id: &str,
        stage_id: &str,
        stage_index: u32,
        artifact_id: &str,
        sha256: &str,
        size_bytes: u64,
        meta: ArtifactFrameMeta<'_>,
    ) {
        let artifact = JobArtifactRef {
            artifact_id: artifact_id.to_owned(),
            name: meta.name.to_owned(),
            kind: meta.kind.to_owned(),
            index: meta.index,
            primary: meta.primary,
        };
        let mut event = {
            let mut entries = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(entry) = entries.get_mut(id) else {
                return;
            };
            if entry.artifacts.len() < MAX_ARTIFACT_REFS {
                entry.artifacts.push(artifact.clone());
            }
            entry.to_event(JobEventType::Result, false)
        };
        event.artifact_id = Some(artifact.artifact_id);
        event.sha256 = Some(sha256.to_owned());
        event.size_bytes = Some(size_bytes);
        event.artifact_name = Some(artifact.name);
        event.artifact_kind = Some(artifact.kind);
        event.artifact_index = Some(artifact.index);
        event.artifact_primary = Some(artifact.primary);
        event.stage_index = Some(stage_index);
        event.stage_id = Some(stage_id.to_owned());
        self.bus.publish(event);
    }

    /// Re-emit a live job's `job_result` frame carrying its NSFW
    /// annotations. Reuses the same event path as `emit_result` — fire and
    /// forget, unknown id is a no-op — so no other emitter changes.
    pub(crate) fn emit_annotations(&self, id: &str, annotations: Vec<NsfwAnnotation>) {
        let mut event = {
            let entries = self
                .entries
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(entry) = entries.get(id) else {
                return;
            };
            entry.to_event(JobEventType::Result, false)
        };
        event.annotations = Some(annotations);
        self.bus.publish(event);
    }
}
/// Current Unix time in milliseconds (0 if the clock is pre-epoch).
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}
