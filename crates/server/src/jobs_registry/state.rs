use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

use honkbox_api_types::{
    CancelCheckpointClass, CancelCheckpointRow, CancelDisposition, JobArtifactRef, JobEvent,
    JobEventType,
};

use super::external_state::ExternalJobRecord;
/// Broadcast capacity for lifecycle events, in events (not bytes). A
/// subscriber that falls further behind is `Lagged` — surfaced honestly by
/// the SSE route instead of silently skipped. Small by design: this is a
/// liveness stream, not a history log.
pub(super) const EVENT_CHANNEL_CAPACITY: usize = 256;

/// Cap on artifact refs kept per live job. Frames are never capped; the
/// snapshot only needs enough identity to reconcile a dropped frame.
pub(super) const MAX_ARTIFACT_REFS: usize = 64;

/// Borrowed selection metadata the producer already holds at emit time.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ArtifactFrameMeta<'a> {
    pub name: &'a str,
    pub kind: &'a str,
    pub index: u32,
    pub primary: bool,
}

/// The process-wide registry.
static REGISTRY: LazyLock<Registry> = LazyLock::new(Registry::default);

/// The shared in-flight job registry.
pub(crate) fn global() -> &'static Registry {
    &REGISTRY
}
/// Kind of work behind a job (the `kind` field of `JobInfo`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JobKind {
    /// Chat completion (sync `/v1/chat`, `/v1/chat/completions`, or either
    /// streaming variant — the stream variant is the interruptible one).
    Chat,
    /// Embedding batch (`POST /v1/embeddings`).
    Embeddings,
    /// Image generation (`POST /v1/images/generations`).
    Images,
    /// Speech-to-text (`/v1/transcribe`, `/v1/audio/transcriptions`).
    Transcribe,
    /// Text-to-speech (`/v1/synthesize`, `/v1/audio/speech`).
    Synthesize,
    /// Speech translation to English (`/v1/audio/translations`).
    Translations,
    /// CPU image ops (`POST /v1/image-ops`): decode/transform/encode work
    /// on the blocking pool — no GPU slot; cancel is honored between
    /// inputs (one op batch = many work units).
    ImageOps,
    /// Blender asset jobs (`POST /v1/jobs/blender`): an external Blender
    /// process; cancel kills the supervised process group and releases the
    /// lease immediately.
    Blender,
    /// `OpenSCAD` prop jobs (`POST /v1/jobs/openscad`): an external `OpenSCAD`
    /// process; cancel is honored at the process-group boundary through the
    /// supervisor's token.
    OpenScad,
    /// OCR document ingest (`POST /v1/ocr/ingest`): in-process CPU work;
    /// cancel is honored between pages of a document.
    Ocr,
    /// `ComfyUI` workflow jobs (`POST /v1/jobs/comfyui`): immutable
    /// operator-authored API-format templates driven by closed typed
    /// slots. The worker checks the token between upstream steps and
    /// sends targeted queue/interrupt requests, never a global clear.
    ComfyUiWorkflow,
    /// Linear command plans (`POST /v1/commands`): one job for the whole
    /// chain; cancel is checked between stages, never mid-unit.
    Command,
    /// Video generation (`TASK-video-job-class`): exclusive heavy-inference
    /// lease, never silently shared with chat/image work. Cancel stops the
    /// frame loop at frame boundaries; a native FFI call in flight runs to
    /// completion (see `video_jobs` for the exact policy).
    #[allow(dead_code)]
    // first constructor lands with the video routes (FEAT-video-i2v-frames)
    /// Location panorama (`POST /v1/jobs/location-panorama`): one SD frame
    /// plus a CPU projection; the registry token is bridged into the
    /// pipeline's cancel flag (engine abort mid-sampling on sd-cpp).
    Video,
    LocationPanorama,
}

impl JobKind {
    /// Every declared job kind, in wire order. `GET /v1/capabilities`
    /// iterates this slice so a new kind cannot land without a checkpoint
    /// class and interruptible pin.
    pub(crate) const ALL: &'static [Self] = &[
        Self::Chat,
        Self::Embeddings,
        Self::Images,
        Self::Transcribe,
        Self::Synthesize,
        Self::Translations,
        Self::ImageOps,
        Self::Blender,
        Self::OpenScad,
        Self::Ocr,
        Self::ComfyUiWorkflow,
        Self::Command,
        Self::Video,
        Self::LocationPanorama,
    ];

    /// Wire label served by `GET /v1/jobs`.
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Embeddings => "embeddings",
            Self::Images => "images",
            Self::Transcribe => "transcribe",
            Self::Synthesize => "synthesize",
            Self::Translations => "translations",
            Self::ImageOps => "image_ops",
            Self::Blender => "blender",
            Self::OpenScad => "openscad",
            Self::Ocr => "ocr",
            Self::ComfyUiWorkflow => "comfy_workflow",
            Self::Command => "command",
            Self::Video => "video",
            Self::LocationPanorama => "location_panorama",
        }
    }

    /// Where a cooperative cancel mark can stop this job kind.
    pub(crate) fn checkpoint_class(self) -> CancelCheckpointClass {
        match self {
            Self::Chat | Self::ImageOps | Self::Ocr => CancelCheckpointClass::TokenPoll,
            Self::Images | Self::LocationPanorama => CancelCheckpointClass::EngineAbort,
            Self::Blender | Self::ComfyUiWorkflow | Self::Command | Self::Video => {
                CancelCheckpointClass::Boundary
            }
            Self::OpenScad => CancelCheckpointClass::ProcessGroupKill,
            Self::Embeddings | Self::Transcribe | Self::Synthesize | Self::Translations => {
                CancelCheckpointClass::None
            }
        }
    }

    /// Whether the route exposes a cancel checkpoint (for kinds with sync
    /// and streaming arms, true reflects the interruptible streaming arm).
    pub(crate) fn interruptible(self) -> bool {
        !matches!(self.checkpoint_class(), CancelCheckpointClass::None)
    }

    /// What a cancel mark leads to for this kind.
    pub(crate) fn cancel_disposition(self) -> CancelDisposition {
        if self.interruptible() {
            CancelDisposition::CancelledEarly
        } else {
            CancelDisposition::CompletedAfterCancel
        }
    }

    /// One `GET /v1/capabilities` cancel-taxonomy row.
    pub(crate) fn checkpoint_row(self) -> CancelCheckpointRow {
        CancelCheckpointRow {
            kind: self.label().to_owned(),
            checkpoint_class: self.checkpoint_class(),
            interruptible: self.interruptible(),
            disposition: self.cancel_disposition(),
        }
    }
}

/// One registry entry: everything `GET /v1/jobs` reports plus the cancel
/// token the route's worker checks between work units.
#[derive(Debug)]
pub(super) struct JobEntry {
    pub(super) id: String,
    pub(super) token: CancellationToken,
    pub(super) kind: JobKind,
    pub(super) model: Option<String>,
    pub(super) started_at_ms: u64,
    /// Monotonic order key: the `seq` stamped on this job `job_registered`
    /// event (`started_at_ms` ties at millisecond resolution; `HashMap`
    /// iteration order would be nondeterministic).
    pub(super) seq: u64,
    /// Whether the route honors the token — between work units (multi-image
    /// generations, streaming chat) or by bridging it into an engine-level
    /// stop (image generations mid-sampling via `sd_cancel_generation`).
    /// Surfaced verbatim by `cancel` so the response never promises an
    /// interruption the route cannot deliver.
    pub(super) interruptible: bool,
    /// Artifact identities emitted so far (bounded, emission order).
    pub(super) artifacts: Vec<JobArtifactRef>,
    /// GPU device id selected by the residency ledger (e.g. `"gpu:0"`),
    /// `None` for CPU-only jobs.
    pub(super) device: Option<String>,
    /// Named state of the honkbox-owned record for externally driven work.
    pub(super) external: ExternalJobRecord,
}

impl JobEntry {
    /// The event-stream projection of this entry (with the lifecycle
    /// transition and the cancel-requested flag filled in).
    pub(super) fn to_event(&self, event: JobEventType, cancelled: bool) -> JobEvent {
        JobEvent {
            // Placeholder: `EventBus::publish` stamps the real `seq`.
            seq: 0,
            event,
            id: self.id.clone(),
            kind: self.kind.label().to_owned(),
            model: self.model.clone(),
            started_at_ms: self.started_at_ms,
            interruptible: self.interruptible,
            cancelled,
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
        }
    }
}

/// The two independent facts a cancel establishes, kept separate so no
/// caller mistakes "the token was marked" for "the work can stop".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CancelOutcome {
    /// The id was live and its cancel token was marked (`job_cancelled`
    /// emitted). Always `true` for a found id.
    pub cancelled: bool,
    /// The route honors the token and can stop before the work completes.
    pub interruptible: bool,
}

/// Registry of live jobs: id → entry. The map lives behind an `Arc` so
/// each [`JobGuard`](super::guard::JobGuard) unregisters from ITS OWN registry on drop (a locally
/// built registry in tests behaves exactly like the global one). The
/// lifecycle-event broadcaster rides alongside: `register`, `cancel`, and
/// [`JobGuard::drop`](super::guard::JobGuard::drop) are the only emitters, all keyed by the registry.
/// Central event emit: one `AtomicU64` stamps every event `seq`, appends
/// it to the bounded replay window, and broadcasts it. All emitters
/// (`register`, `cancel`, `JobGuard::drop`, progress/result/annotations)
/// route through [`EventBus::publish`] — no call site stamps its own `seq`.
#[derive(Debug)]
pub(super) struct EventBus {
    pub(super) sender: broadcast::Sender<JobEvent>,
    seq: AtomicU64,
    history: Mutex<VecDeque<JobEvent>>,
}

impl EventBus {
    /// Stamp `seq`, retain in the replay window, broadcast fire-and-forget.
    /// Returns the assigned `seq` so `register` can key entry order on it.
    pub(super) fn publish(&self, mut event: JobEvent) -> u64 {
        let seq = self.seq.fetch_add(1, Ordering::Relaxed);
        event.seq = seq;
        {
            let mut history = self
                .history
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            history.push_back(event.clone());
            while history.len() > EVENT_CHANNEL_CAPACITY {
                history.pop_front();
            }
        }
        // No live subscriber is a normal idle state, not an error
        // (observability never back-pressures job work).
        let _ = self.sender.send(event);
        seq
    }

    /// Whether `cursor` is ahead of the newest event head. `seq` is an
    /// in-process counter that restarts at 0 on every boot, so a cursor
    /// greater than the head can only come from a previous process (or a
    /// fabricated client): replaying it would silently drop every future
    /// event until the counter re-reaches the old cursor. An empty
    /// history has no head — any positive cursor is stale by the same
    /// argument (an idle fresh process has emitted nothing to miss).
    pub(super) fn cursor_is_stale(&self, cursor: u64) -> bool {
        let history = self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        history
            .back()
            .map_or(cursor > 0, |event| cursor > event.seq)
    }

    /// Events after `cursor`, oldest first. `Err(skipped)` when the cursor
    /// predates the retained window: the caller owes one `events_dropped`
    /// gap marker naming `skipped` instead of a replay.
    pub(super) fn replay_since(&self, cursor: u64) -> Result<Vec<JobEvent>, u64> {
        let history = self
            .history
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(oldest) = history.front().map(|event| event.seq) else {
            return Ok(Vec::new());
        };
        if cursor < oldest {
            let latest = history.back().map_or(oldest, |event| event.seq);
            return Err(latest - cursor);
        }
        Ok(history
            .iter()
            .filter(|event| event.seq > cursor)
            .cloned()
            .collect())
    }
}

#[derive(Debug)]
pub(crate) struct Registry {
    pub(super) entries: Arc<Mutex<HashMap<String, JobEntry>>>,
    pub(super) bus: Arc<EventBus>,
}

impl Default for Registry {
    fn default() -> Self {
        let (events, _) = broadcast::channel(EVENT_CHANNEL_CAPACITY);
        Self {
            entries: Arc::default(),
            bus: Arc::new(EventBus {
                sender: events,
                seq: AtomicU64::new(0),
                history: Mutex::new(VecDeque::new()),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::external_state::ExternalJobRecord;
    use super::*;

    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::time::Duration;

    use honkbox_api_types::{JobEvent, JobEventType};
    use tokio::sync::broadcast;
    use tokio_util::sync::CancellationToken;

    /// A live-shaped entry for projection and bus tests; no registry is
    /// touched. The video kind promises a checkpoint, so only the entry's
    /// own flag can tell the truth about this job.
    fn entry(interruptible: bool) -> JobEntry {
        JobEntry {
            id: "job_projection".to_owned(),
            token: CancellationToken::new(),
            kind: JobKind::Video,
            model: Some("video:clip".to_owned()),
            started_at_ms: 1_700_000_000_000,
            seq: 0,
            interruptible,
            artifacts: Vec::new(),
            device: Some("gpu:0".to_owned()),
            external: ExternalJobRecord::new("job_projection"),
        }
    }

    /// One event within a generous bound (a missed send fails with context
    /// at the timeout instead of hanging forever).
    async fn next_event(
        receiver: &mut broadcast::Receiver<JobEvent>,
    ) -> Result<JobEvent, broadcast::error::RecvError> {
        tokio::time::timeout(Duration::from_secs(5), receiver.recv())
            .await
            .expect("lifecycle event within 5s")
    }

    /// Wire labels are a job's identity on `GET /v1/jobs` and the join key
    /// of the cancel table: no two kinds may share one. The per-kind labels,
    /// classes and dispositions are pinned by `tests/cancel_checkpoints.rs`
    /// and the capabilities golden.
    #[test]
    fn kind_labels_are_pairwise_distinct() {
        let mut labels: Vec<&'static str> = JobKind::ALL.iter().map(|kind| kind.label()).collect();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), JobKind::ALL.len());
    }

    /// `to_event` is the payload-free projection of an entry: the cancel
    /// flag is passed through verbatim, `interruptible` is the entry's own
    /// registered flag — never the kind's class — and `seq` is a
    /// placeholder the bus stamps later.
    #[test]
    fn to_event_projects_the_entry_verbatim_without_payload() {
        let event = entry(false).to_event(JobEventType::Finished, true);
        assert_eq!(event.seq, 0, "placeholder until the bus stamps it");
        assert_eq!(event.event, JobEventType::Finished);
        assert_eq!(event.id, "job_projection");
        assert_eq!(event.kind, "video");
        assert_eq!(event.model.as_deref(), Some("video:clip"));
        assert_eq!(event.started_at_ms, 1_700_000_000_000);
        // The kind promises a checkpoint; the route registered that it
        // cannot honor one right now. The event reports the route.
        assert!(!event.interruptible);
        assert!(event.cancelled);
        assert!(event.step.is_none());
        assert!(event.total_steps.is_none());
        assert!(event.pct.is_none());
        assert!(event.artifact_id.is_none());
        assert!(event.sha256.is_none());
        assert!(event.size_bytes.is_none());
        assert!(event.artifact_name.is_none());
        assert!(event.artifact_kind.is_none());
        assert!(event.artifact_index.is_none());
        assert!(event.artifact_primary.is_none());
        assert!(event.annotations.is_none());
        assert!(event.stage_index.is_none());
        assert!(event.stage_id.is_none());

        let registered = entry(true).to_event(JobEventType::Registered, false);
        assert!(registered.interruptible);
        assert!(!registered.cancelled);
    }

    /// Every event is stamped by the bus: `publish` overwrites whatever
    /// `seq` the caller left, returns the assigned number, starts at 0 and
    /// advances by one per event; subscribers and the replay window only
    /// ever see the stamped copy.
    #[test]
    fn publish_stamps_a_dense_seq_over_the_placeholder_and_returns_it() {
        let registry = Registry::default();
        let mut receiver = registry.subscribe();
        let mut stale = entry(true).to_event(JobEventType::Progress, false);
        stale.seq = 9_999;
        assert_eq!(registry.bus.publish(stale), 0);
        assert_eq!(
            registry
                .bus
                .publish(entry(true).to_event(JobEventType::Result, false)),
            1
        );
        let first = receiver.try_recv().expect("first event");
        let second = receiver.try_recv().expect("second event");
        assert_eq!((first.seq, second.seq), (0, 1));
        // Replay resumes strictly after the cursor: a client that has seen
        // seq 0 is owed exactly the second stamped event.
        let replayed = registry.replay_since(0).expect("cursor inside window");
        let seqs: Vec<u64> = replayed.iter().map(|event| event.seq).collect();
        assert_eq!(seqs, [1]);
    }

    /// An idle registry has an empty replay window: any cursor replays to
    /// nothing instead of reporting a gap, so the first reconnect against
    /// a fresh process never draws an `events_dropped` frame.
    #[test]
    fn replay_since_on_an_idle_bus_is_empty_never_a_gap() {
        let registry = Registry::default();
        assert!(registry.replay_since(0).expect("idle").is_empty());
        assert!(registry.replay_since(u64::MAX).expect("idle").is_empty());
    }

    /// A live subscriber that falls more than the channel capacity behind
    /// gets one `Lagged` naming how many events it lost, then resumes from
    /// the oldest event of the replay window instead of the newest.
    #[tokio::test]
    async fn a_subscriber_farther_than_capacity_behind_lags_then_resumes() {
        const MISSED: u64 = 44;
        const SENT: usize = EVENT_CHANNEL_CAPACITY + 44;
        let registry = Registry::default();
        let mut receiver = registry.subscribe();
        for _ in 0..SENT {
            registry
                .bus
                .publish(entry(true).to_event(JobEventType::Progress, false));
        }
        assert!(matches!(
            next_event(&mut receiver).await,
            Err(broadcast::error::RecvError::Lagged(MISSED))
        ));
        let resumed = next_event(&mut receiver)
            .await
            .expect("resumes from the oldest retained event");
        assert_eq!(resumed.seq, MISSED);
        let replayed = registry
            .replay_since(MISSED)
            .expect("cursor on the oldest retained event");
        assert_eq!(
            replayed.len(),
            EVENT_CHANNEL_CAPACITY - 1,
            "the window holds that event and everything younger"
        );
        assert_eq!(replayed[0].seq, MISSED + 1);
    }

    /// A crash in a thread holding the history lock must not wedge the bus:
    /// publishing and replaying heal the poisoned lock, and the sequence
    /// carries on from where it stopped.
    #[test]
    fn a_poisoned_history_lock_does_not_wedge_the_bus() {
        let registry = Registry::default();
        assert_eq!(
            registry
                .bus
                .publish(entry(true).to_event(JobEventType::Registered, false)),
            0
        );
        let bus = &registry.bus;
        let unwind = catch_unwind(AssertUnwindSafe(|| {
            let _history = bus.history.lock().expect("history lock");
            panic!("simulated crash while holding the history lock");
        }));
        assert!(unwind.is_err(), "the simulated crash must unwind");
        assert!(registry.bus.history.lock().is_err(), "the lock is poisoned");
        assert_eq!(
            registry
                .bus
                .publish(entry(true).to_event(JobEventType::Finished, false)),
            1
        );
        let replayed = registry.replay_since(0).expect("healed");
        assert_eq!(replayed[0].seq, 1, "the event published after the crash");
    }
}
