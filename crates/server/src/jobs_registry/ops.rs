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
        let entry = JobEntry {
            id: id.clone(),
            token: token.clone(),
            kind,
            model: model.clone(),
            started_at_ms,
            seq: 0,
            interruptible,
            artifacts: Vec::new(),
            device,
            external: ExternalJobRecord::new(&id),
        };
        // Insert BEFORE the event: anything that observes the
        // `job_registered` event (a racing `cancel` or `list`) must also
        // observe the entry — the reverse window made a cancel against the
        // announced id a spurious 404. Publishing touches only the bus, so
        // holding the entries lock across it inverts no lock order (`cancel`
        // does exactly the same). Central emit stamps `seq`; the entry keys
        // its oldest-first order on the registered event `seq` (timestamps
        // tie at ms resolution).
        let mut entries = self
            .entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        entries.insert(id.clone(), entry);
        let assigned = self.bus.publish(JobEvent {
            seq: 0,
            event: JobEventType::Registered,
            id: id.clone(),
            kind: kind.label().to_owned(),
            model,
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
        if let Some(stored) = entries.get_mut(&id) {
            stored.seq = assigned;
        }
        drop(entries);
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

    /// Whether a reconnect cursor points past the newest event head. `seq`
    /// restarts at 0 on every process boot, so such a cursor is from a
    /// previous process and replaying it would silently swallow every
    /// future event; the route refuses it (409 `job_events_cursor_stale`)
    /// so the client resyncs from `GET /v1/jobs` instead.
    pub(crate) fn cursor_is_stale(&self, cursor: u64) -> bool {
        self.bus.cursor_is_stale(cursor)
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

#[cfg(test)]
mod tests {
    use super::super::external_state::{
        ExternalJobRecord, ExternalJobState, ExternalTransitionError,
    };
    use super::super::state::{
        ArtifactFrameMeta, CancelOutcome, JobEntry, JobKind, MAX_ARTIFACT_REFS, Registry,
    };
    use super::super::video_jobs;
    use super::now_ms;

    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::time::{SystemTime, UNIX_EPOCH};

    use honkbox_api_types::{JobEvent, JobEventType};
    use serde_json::Value;
    use tokio::sync::broadcast;
    use tokio_util::sync::CancellationToken;

    /// Local registry instance (the global one is shared with other tests).
    fn fresh() -> Registry {
        Registry::default()
    }

    /// Everything the subscriber has not read yet, oldest first.
    fn drain(receiver: &mut broadcast::Receiver<JobEvent>) -> Vec<JobEvent> {
        let mut events = Vec::new();
        while let Ok(event) = receiver.try_recv() {
            events.push(event);
        }
        events
    }

    /// The wire form of one frame.
    fn json(event: &JobEvent) -> Value {
        serde_json::to_value(event).expect("serialize")
    }

    /// Producer-held selection metadata for one artifact.
    fn frame(name: &str, index: u32) -> ArtifactFrameMeta<'_> {
        ArtifactFrameMeta {
            name,
            kind: "model",
            index,
            primary: false,
        }
    }

    /// A live entry placed straight into the map with a controlled start
    /// time and registration order — ids minted by `register` cannot be
    /// made to sort against their own order.
    fn insert(registry: &Registry, id: &str, started_at_ms: u64, seq: u64) {
        let entry = JobEntry {
            id: id.to_owned(),
            token: CancellationToken::new(),
            kind: JobKind::Chat,
            model: None,
            started_at_ms,
            seq,
            interruptible: false,
            artifacts: Vec::new(),
            device: None,
            external: ExternalJobRecord::new(id),
        };
        registry
            .entries
            .lock()
            .expect("entries lock")
            .insert(id.to_owned(), entry);
    }

    /// Registration ids are `job_<ulid>` and unique across a registry even
    /// when minted back to back: a cancel can only ever name one job.
    #[test]
    fn registered_ids_are_unique_ulids_under_the_job_prefix() {
        let registry = fresh();
        let mut ids = Vec::new();
        for _ in 0..64 {
            ids.push(
                registry
                    .register(JobKind::Chat, None, false)
                    .id()
                    .to_owned(),
            );
        }
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 64, "ids are unique");
        for id in &ids {
            let suffix = id.strip_prefix("job_").expect("job_ prefix");
            assert_eq!(suffix.len(), 26, "{id}: one ULID, 26 characters");
            assert!(
                suffix.bytes().all(|byte| byte.is_ascii_alphanumeric()),
                "{id}"
            );
        }
    }

    /// `GET /v1/jobs` lists oldest first by registration order, and two jobs
    /// started in the same millisecond keep that order: an entry is keyed
    /// on its own `job_registered` `seq`, never on the id string — the
    /// random tail of a ULID does not order two ids minted in one
    /// millisecond.
    #[test]
    fn list_keeps_registration_order_when_ids_sort_against_it() {
        let registry = fresh();
        // One start millisecond, ids sorted against registration order.
        insert(&registry, "job_c", 10, 1);
        insert(&registry, "job_a", 10, 2);
        insert(&registry, "job_b", 10, 3);
        let mut receiver = registry.subscribe();
        let live = registry.register(JobKind::Chat, None, false);
        let registered = drain(&mut receiver).pop().expect("registered frame");
        let entry_seq = registry
            .entries
            .lock()
            .expect("entries lock")
            .get(live.id())
            .expect("live entry")
            .seq;
        assert_eq!(
            entry_seq, registered.seq,
            "the entry keys on its own registered frame"
        );
        let listed = registry.list();
        let ids: Vec<&str> = listed.iter().map(|row| row.id.as_str()).collect();
        assert_eq!(ids, ["job_c", "job_a", "job_b", live.id()]);
    }

    /// A cancel mark is per entry: it marks one token, flips only that row
    /// to `cancel_requested`, and leaves every other live job running and
    /// still cancellable.
    #[test]
    fn a_cancel_mark_touches_only_its_own_entry() {
        let registry = fresh();
        let mut receiver = registry.subscribe();
        let marked = registry.register(JobKind::Images, None, true);
        let untouched = registry.register(JobKind::Images, None, true);
        assert_eq!(
            registry.cancel(marked.id()),
            Some(CancelOutcome {
                cancelled: true,
                interruptible: true
            })
        );
        assert!(marked.token().is_cancelled());
        assert!(!untouched.token().is_cancelled());
        let listed = registry.list();
        assert_eq!(listed[0].cancelled_token, Some(true));
        assert_eq!(listed[0].phase.as_deref(), Some("cancel_requested"));
        assert_eq!(listed[1].cancelled_token, Some(false));
        assert_eq!(listed[1].phase.as_deref(), Some("running"));
        let frames = drain(&mut receiver);
        let cancelled: Vec<&str> = frames
            .iter()
            .filter(|event| event.event == JobEventType::Cancelled)
            .map(|event| event.id.as_str())
            .collect();
        assert_eq!(cancelled, [marked.id()]);
        assert_eq!(
            registry.cancel(untouched.id()),
            Some(CancelOutcome {
                cancelled: true,
                interruptible: true
            })
        );
    }

    /// `cancel` reports the registered `interruptible` flag verbatim — never
    /// the job kind's class. Video is the live case: one kind registers
    /// `true` between frames and `false` while a native call is in flight,
    /// and the answer must stay honest for both.
    #[test]
    fn cancel_reports_the_registered_interruptible_flag_not_the_kind_class() {
        assert!(
            JobKind::Video.interruptible(),
            "the kind's class promises a checkpoint"
        );
        let registry = fresh();
        let between_frames = registry.register(
            JobKind::Video,
            None,
            video_jobs::interruptible_between_frames(),
        );
        let in_flight =
            registry.register(JobKind::Video, None, video_jobs::interruptible_during_ffi());
        assert_eq!(
            registry.cancel(in_flight.id()),
            Some(CancelOutcome {
                cancelled: true,
                interruptible: false
            })
        );
        assert!(
            in_flight.token().is_cancelled(),
            "a false flag still marks the token"
        );
        assert_eq!(
            registry.cancel(between_frames.id()),
            Some(CancelOutcome {
                cancelled: true,
                interruptible: true
            })
        );
    }

    /// Once the guard drops, the id is dead for every operation: cancel
    /// answers `None`, a named transition reports no live job, and no
    /// emitter publishes anything — not even a `seq` number is consumed.
    #[test]
    fn an_evicted_id_is_inert_for_every_operation() {
        let registry = fresh();
        let mut receiver = registry.subscribe();
        let job = registry.register(JobKind::Images, Some("comfy:demo".to_owned()), true);
        let id = job.id().to_owned();
        drop(job);
        let seqs: Vec<u64> = drain(&mut receiver).iter().map(|event| event.seq).collect();
        assert_eq!(seqs, [0, 1], "registered, then finished");

        assert_eq!(registry.cancel(&id), None);
        let err = registry
            .transition_external(&id, ExternalJobState::Running)
            .expect_err("evicted");
        assert_eq!(err.code(), "job_illegal_transition");
        assert_eq!(err.from, None);
        assert_eq!(err.to, ExternalJobState::Running);
        registry.emit_progress(&id, 1, 1);
        registry.emit_stage_progress(&id, "stage", 0, 1, 1);
        registry.emit_result(&id, "art", "sha", 1, frame("out.png", 0));
        registry.emit_stage_result(&id, "stage", 0, "art", "sha", 1, frame("out.png", 0));
        registry.emit_annotations(&id, Vec::new());
        assert!(
            drain(&mut receiver).is_empty(),
            "nothing published for a dead id"
        );

        let next = registry.register(JobKind::Chat, None, false);
        let registered = drain(&mut receiver);
        assert_eq!(registered.len(), 1);
        assert_eq!(registered[0].id, next.id());
        assert_eq!(
            registered[0].seq, 2,
            "registered 0, finished 1, next 2: no gap"
        );
    }

    /// A rejected named transition is inert beyond the record: nothing is
    /// published, the token stays unmarked and the live rows read exactly
    /// as before. The named record is per entry — advancing one job never
    /// advances another.
    #[test]
    fn an_illegal_named_transition_is_inert_and_records_are_per_entry() {
        let registry = fresh();
        let mut receiver = registry.subscribe();
        let first = registry.register(JobKind::ComfyUiWorkflow, None, false);
        let second = registry.register(JobKind::ComfyUiWorkflow, None, false);
        let before = serde_json::to_value(registry.list()).expect("rows before");
        assert_eq!(drain(&mut receiver).len(), 2);

        let err = registry
            .transition_external(first.id(), ExternalJobState::Completed)
            .expect_err("created work cannot complete");
        assert_eq!(err.code(), "job_illegal_transition");
        assert_eq!(err.from, Some(ExternalJobState::Created));
        assert!(
            drain(&mut receiver).is_empty(),
            "a rejected pair publishes nothing"
        );
        assert!(!first.token().is_cancelled());
        assert_eq!(
            serde_json::to_value(registry.list()).expect("rows after"),
            before
        );

        assert_eq!(
            registry.transition_external(first.id(), ExternalJobState::Running),
            Ok(ExternalJobState::Running)
        );
        assert_eq!(
            registry.transition_external(second.id(), ExternalJobState::Cancelling),
            Err(ExternalTransitionError {
                id: second.id().to_owned(),
                from: Some(ExternalJobState::Created),
                to: ExternalJobState::Cancelling,
            })
        );
        assert_eq!(
            registry.transition_external(first.id(), ExternalJobState::Completed),
            Ok(ExternalJobState::Completed)
        );
        assert_eq!(
            registry.transition_external(first.id(), ExternalJobState::Failed),
            Err(ExternalTransitionError {
                id: first.id().to_owned(),
                from: Some(ExternalJobState::Completed),
                to: ExternalJobState::Failed,
            })
        );
    }

    /// Stage-tagged frames carry `stage_index` and `stage_id` next to the
    /// progress or result payload; plain frames carry neither key, so a
    /// consumer can tell the two apart by key presence alone.
    #[test]
    fn stage_frames_carry_their_tag_and_plain_frames_do_not() {
        let registry = fresh();
        let mut receiver = registry.subscribe();
        let job = registry.register(JobKind::Command, None, true);
        registry.emit_stage_progress(job.id(), "upscale", 2, 1, 4);
        registry.emit_progress(job.id(), 1, 4);
        registry.emit_stage_result(
            job.id(),
            "upscale",
            2,
            "art_1",
            "sha",
            7,
            frame("out.png", 0),
        );
        registry.emit_result(job.id(), "art_2", "sha", 8, frame("out.png", 1));
        let frames = drain(&mut receiver);
        assert_eq!(frames.len(), 5);

        let stage_progress = &frames[1];
        assert_eq!(stage_progress.event, JobEventType::Progress);
        assert_eq!(stage_progress.stage_index, Some(2));
        assert_eq!(stage_progress.stage_id.as_deref(), Some("upscale"));
        assert_eq!(stage_progress.step, Some(1));
        assert_eq!(stage_progress.total_steps, Some(4));
        assert_eq!(stage_progress.pct, Some(25.0));
        assert_eq!(json(stage_progress)["stage_id"], "upscale");

        let plain = json(&frames[2]);
        assert_eq!(plain["event"], "job_progress");
        assert!(plain.get("stage_id").is_none(), "{plain}");
        assert!(plain.get("stage_index").is_none(), "{plain}");

        let stage_result = &frames[3];
        assert_eq!(stage_result.event, JobEventType::Result);
        assert_eq!(stage_result.stage_index, Some(2));
        assert_eq!(stage_result.stage_id.as_deref(), Some("upscale"));
        assert_eq!(stage_result.artifact_id.as_deref(), Some("art_1"));
        assert_eq!(stage_result.size_bytes, Some(7));
        assert_eq!(stage_result.artifact_name.as_deref(), Some("out.png"));

        let plain_result = json(&frames[4]);
        assert_eq!(plain_result["artifact_id"], "art_2");
        assert!(plain_result.get("stage_id").is_none(), "{plain_result}");
        let listed = registry.list();
        let refs = listed[0].artifacts.as_ref().expect("artifacts");
        let ids: Vec<&str> = refs
            .iter()
            .map(|artifact| artifact.artifact_id.as_str())
            .collect();
        assert_eq!(
            ids,
            ["art_1", "art_2"],
            "the snapshot keeps every emitted result"
        );
    }

    /// A consumer written against the original event keys decodes every
    /// frame type the registry emits: the additive keys are extra JSON it
    /// never asked for, the identity keys read the same on every frame, and
    /// `seq` stays dense across the whole stream.
    #[test]
    fn every_frame_type_decodes_for_a_legacy_consumer() {
        #[derive(serde::Deserialize)]
        struct Legacy {
            seq: u64,
            event: String,
            id: String,
            kind: String,
            started_at_ms: u64,
            interruptible: bool,
            cancelled: bool,
        }

        let registry = fresh();
        let mut receiver = registry.subscribe();
        let job =
            registry.register_on_device(JobKind::Images, None, true, Some("gpu:0".to_owned()));
        let id = job.id().to_owned();
        registry.emit_progress(&id, 1, 4);
        registry.emit_stage_progress(&id, "upscale", 0, 1, 4);
        registry.emit_result(&id, "art_1", "sha", 3, frame("final_00.png", 0));
        registry.emit_stage_result(&id, "upscale", 0, "art_2", "sha", 4, frame("map.png", 1));
        registry.emit_annotations(&id, Vec::new());
        registry.cancel(&id);
        drop(job);
        let frames = drain(&mut receiver);
        assert_eq!(frames.len(), 8);
        for (index, event) in frames.iter().enumerate() {
            let legacy: Legacy = serde_json::from_value(json(event)).expect("legacy decode");
            assert_eq!(legacy.seq, event.seq);
            assert_eq!(legacy.event, event.event.label());
            assert_eq!(legacy.id, id);
            assert_eq!(legacy.kind, "images");
            assert_eq!(legacy.started_at_ms, frames[0].started_at_ms);
            assert!(legacy.interruptible);
            assert_eq!(legacy.cancelled, event.cancelled);
            assert_eq!(
                event.seq,
                u64::try_from(index).expect("fits"),
                "dense, gap-free seq"
            );
        }
        let labels: Vec<&str> = frames.iter().map(|event| event.event.label()).collect();
        assert_eq!(
            labels,
            [
                "job_registered",
                "job_progress",
                "job_progress",
                "job_result",
                "job_result",
                "job_result",
                "job_cancelled",
                "job_finished",
            ]
        );
        let cancelled: Vec<bool> = frames.iter().map(|event| event.cancelled).collect();
        assert_eq!(
            cancelled,
            [false, false, false, false, false, false, true, true]
        );
    }

    /// The live row keeps the original `GET /v1/jobs` keys and adds only
    /// keys that are present: a CPU job without a model serializes exactly
    /// `id`, `kind`, `started_at_ms`, `interruptible`, `phase` and
    /// `cancelled_token`, and a consumer built before the additive fields
    /// still decodes it.
    #[test]
    fn job_row_wire_shape_keeps_the_original_keys_and_adds_only_present_ones() {
        #[derive(serde::Deserialize)]
        struct Legacy {
            id: String,
            kind: String,
            started_at_ms: u64,
            interruptible: bool,
            model: Option<String>,
        }

        let registry = fresh();
        let plain = registry.register(JobKind::ImageOps, None, true);
        let row = serde_json::to_value(&registry.list()[0]).expect("serialize");
        let mut keys: Vec<&str> = row
            .as_object()
            .expect("object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "cancelled_token",
                "id",
                "interruptible",
                "kind",
                "phase",
                "started_at_ms",
            ]
        );
        let started_at_ms = row["started_at_ms"].as_u64().expect("started_at_ms");
        let legacy: Legacy = serde_json::from_value(row).expect("legacy decode");
        assert_eq!(legacy.started_at_ms, started_at_ms);
        assert_eq!(legacy.id, plain.id());
        assert_eq!(legacy.kind, "image_ops");
        assert_eq!(legacy.model, None);
        assert!(legacy.interruptible);

        let detailed = registry.register_on_device(
            JobKind::Images,
            Some("comfy:demo.safetensors".to_owned()),
            true,
            Some("gpu:0".to_owned()),
        );
        registry.emit_result(detailed.id(), "art_1", "sha", 3, frame("final_00.png", 0));
        let row = serde_json::to_value(&registry.list()[1]).expect("serialize");
        assert_eq!(row["model"], "comfy:demo.safetensors");
        assert_eq!(row["device"], "gpu:0");
        assert_eq!(row["phase"], "running");
        assert_eq!(row["cancelled_token"], false);
        assert_eq!(row["artifacts"][0]["artifact_id"], "art_1");
        assert_eq!(row["artifacts"][0]["name"], "final_00.png");
        assert_eq!(row["artifacts"][0]["kind"], "model");
        assert_eq!(row["artifacts"][0]["index"], 0);
        assert_eq!(row["artifacts"][0]["primary"], false);
        let legacy: Legacy = serde_json::from_value(row).expect("legacy decode");
        assert_eq!(legacy.model.as_deref(), Some("comfy:demo.safetensors"));
        assert_eq!(legacy.id, detailed.id());
    }

    /// Frames are never capped while the live snapshot is: after the
    /// snapshot stops growing at `MAX_ARTIFACT_REFS`, every further result
    /// — plain or stage-tagged — still publishes its own `job_result` frame
    /// in emission order.
    #[test]
    fn result_frames_keep_flowing_after_the_snapshot_is_capped() {
        let registry = fresh();
        let mut receiver = registry.subscribe();
        let job = registry.register(JobKind::Command, None, true);
        let half = MAX_ARTIFACT_REFS / 2;
        let extra = 6;
        for index in 0..(half + extra) {
            let artifact = format!("art_{index}");
            registry.emit_result(job.id(), &artifact, "sha", 1, frame("out.bin", 0));
        }
        for index in (half + extra)..(MAX_ARTIFACT_REFS + extra) {
            let artifact = format!("art_{index}");
            registry.emit_stage_result(
                job.id(),
                "stage",
                0,
                &artifact,
                "sha",
                1,
                frame("out.bin", 0),
            );
        }
        let frames = drain(&mut receiver);
        assert_eq!(
            frames.len(),
            MAX_ARTIFACT_REFS + extra + 1,
            "registered, then every result"
        );
        let last = frames.last().expect("frames");
        assert_eq!(last.event, JobEventType::Result);
        assert_eq!(last.artifact_id.as_deref(), Some("art_69"));
        assert_eq!(last.stage_id.as_deref(), Some("stage"));
        let listed = registry.list();
        let refs = listed[0].artifacts.as_ref().expect("artifacts");
        assert_eq!(refs.len(), MAX_ARTIFACT_REFS);
        assert_eq!(refs[0].artifact_id, "art_0");
        assert_eq!(refs[MAX_ARTIFACT_REFS - 1].artifact_id, "art_63");
    }

    /// A crash in a thread holding the entries lock must not wedge the
    /// registry: registering, listing, cancelling, emitting, named
    /// transitions and the guard drop all heal the poisoned lock.
    #[test]
    fn a_poisoned_entries_lock_does_not_wedge_the_registry() {
        let registry = fresh();
        let mut receiver = registry.subscribe();
        let entries = &registry.entries;
        let unwind = catch_unwind(AssertUnwindSafe(|| {
            let _entries = entries.lock().expect("entries lock");
            panic!("simulated crash while holding the entries lock");
        }));
        assert!(unwind.is_err(), "the simulated crash must unwind");
        assert!(registry.entries.lock().is_err(), "the lock is poisoned");

        let job = registry.register(JobKind::Images, None, true);
        registry.emit_progress(job.id(), 1, 2);
        assert_eq!(
            registry.transition_external(job.id(), ExternalJobState::Running),
            Ok(ExternalJobState::Running)
        );
        assert_eq!(
            registry.cancel(job.id()),
            Some(CancelOutcome {
                cancelled: true,
                interruptible: true
            })
        );
        let listed = registry.list();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].phase.as_deref(), Some("cancel_requested"));
        drop(job);
        assert!(
            registry.list().is_empty(),
            "the guard drop still unregisters"
        );
        let seqs: Vec<u64> = drain(&mut receiver).iter().map(|event| event.seq).collect();
        assert_eq!(
            seqs,
            [0, 1, 2, 3],
            "registered, progress, cancelled, finished"
        );
    }

    /// `started_at_ms` is Unix time in milliseconds — not seconds — so
    /// `GET /v1/jobs` can order and display it.
    #[test]
    fn now_ms_is_unix_milliseconds() {
        let unix_ms = |at: SystemTime| -> u64 {
            u64::try_from(
                at.duration_since(UNIX_EPOCH)
                    .expect("post-epoch")
                    .as_millis(),
            )
            .expect("fits")
        };
        let before = unix_ms(SystemTime::now());
        let got = now_ms();
        let after = unix_ms(SystemTime::now());
        assert!(
            (before.saturating_sub(1_000)..=after + 1_000).contains(&got),
            "{before} <= {got} <= {after}"
        );
        assert!(
            got > 1_000_000_000_000,
            "millisecond magnitude, not seconds"
        );
    }
}
