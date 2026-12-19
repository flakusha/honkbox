use honkbox_api_types::{JobEvent, JobEventType};
use tokio::sync::broadcast;

use super::state::{
    ArtifactFrameMeta, CancelOutcome, EVENT_CHANNEL_CAPACITY, JobKind, MAX_ARTIFACT_REFS, Registry,
};
use super::video_jobs;

/// Local registry instance (the global one is shared with other tests).
fn fresh() -> Registry {
    Registry::default()
}

#[test]
fn register_list_remove_roundtrip() {
    let registry = fresh();
    let job = registry.register(JobKind::Chat, Some("llm:a".to_owned()), false);
    assert!(job.id().starts_with("job_"));
    let listed = registry.list();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].kind, "chat");
    assert_eq!(listed[0].model.as_deref(), Some("llm:a"));
    assert!(!listed[0].interruptible);
    assert!(listed[0].started_at_ms > 0);
    drop(job);
    assert_eq!(registry.list().len(), 0);
}
#[test]
fn video_kind_registers_with_frame_boundary_interruptibility() {
    let registry = fresh();
    let job = registry.register(
        JobKind::Video,
        None,
        video_jobs::interruptible_between_frames(),
    );
    let listed = registry.list();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].kind, "video");
    assert!(listed[0].interruptible);
    assert_eq!(
        registry.cancel(job.id()),
        Some(CancelOutcome {
            cancelled: true,
            interruptible: true
        })
    );
}

#[test]
fn cancel_marks_token_and_reports_both_facts() {
    let registry = fresh();
    let job = registry.register(JobKind::Images, None, true);
    let token = job.token().clone();
    let both = CancelOutcome {
        cancelled: true,
        interruptible: true,
    };
    assert_eq!(registry.cancel(job.id()), Some(both));
    assert!(token.is_cancelled());
    // Idempotent: a second cancel still finds the live job.
    assert_eq!(registry.cancel(job.id()), Some(both));
    drop(job);
    // After the request ends the id is gone → the 404 path.
    assert_eq!(registry.cancel("job_unknown"), None);
}

/// F6 regression: a non-interruptible job still answers `cancelled:
/// true` because its token WAS marked; `interruptible: false` is the
/// separate fact. The old `Some(false)` answer made routes report
/// `cancelled: false` for a job it had just cancelled.
#[tokio::test]
async fn non_interruptible_cancel_reports_token_marked_separately() {
    let registry = fresh();
    let mut events = registry.subscribe();
    let job = registry.register(JobKind::Transcribe, None, false);
    assert_eq!(
        next_event(&mut events).await.event,
        JobEventType::Registered
    );
    assert_eq!(
        registry.cancel(job.id()),
        Some(CancelOutcome {
            cancelled: true,
            interruptible: false,
        })
    );
    assert!(job.token().is_cancelled());
    let cancelled = next_event(&mut events).await;
    assert_eq!(cancelled.event, JobEventType::Cancelled);
    assert!(cancelled.cancelled, "job_cancelled marks the token");
    assert!(!cancelled.interruptible, "work cannot stop early");
    drop(job);
}

#[test]
fn list_orders_oldest_first() {
    let registry = fresh();
    let first = registry.register(JobKind::Chat, None, false);
    let second = registry.register(JobKind::Images, None, true);
    let listed = registry.list();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[0].kind, "chat");
    assert_eq!(listed[1].kind, "images");
    drop(first);
    drop(second);
}

#[tokio::test]
async fn progress_and_result_events_carry_their_payloads() {
    let registry = fresh();
    let mut receiver = registry.subscribe();
    let job = registry.register(JobKind::Images, None, true);
    let _ = next_event(&mut receiver).await; // job_registered

    registry.emit_progress(job.id(), 1, 4);
    let progress = next_event(&mut receiver).await;
    assert_eq!(progress.event, JobEventType::Progress);
    assert_eq!(progress.step, Some(1));
    assert_eq!(progress.total_steps, Some(4));
    assert_eq!(progress.pct, Some(25.0));
    assert!(progress.artifact_id.is_none());

    registry.emit_progress(job.id(), 9, 4);
    assert_eq!(next_event(&mut receiver).await.pct, Some(100.0));
    registry.emit_progress(job.id(), 1, 0);
    assert_eq!(next_event(&mut receiver).await.pct, None);

    registry.emit_result(
        job.id(),
        "art_1",
        "abc123",
        42,
        ArtifactFrameMeta {
            name: "final_00.png",
            kind: "image",
            index: 0,
            primary: true,
        },
    );
    let result = next_event(&mut receiver).await;
    assert_eq!(result.event, JobEventType::Result);
    assert_eq!(result.artifact_id.as_deref(), Some("art_1"));
    assert_eq!(result.sha256.as_deref(), Some("abc123"));
    assert_eq!(result.size_bytes, Some(42));
    assert_eq!(result.artifact_name.as_deref(), Some("final_00.png"));
    assert_eq!(result.artifact_kind.as_deref(), Some("image"));
    assert_eq!(result.artifact_index, Some(0));
    assert_eq!(result.artifact_primary, Some(true));
    assert!(result.step.is_none());

    // An id that is not live emits nothing.
    registry.emit_result(
        "job_unknown",
        "art_2",
        "def",
        1,
        ArtifactFrameMeta {
            name: "final_00.png",
            kind: "image",
            index: 1,
            primary: false,
        },
    );
    assert!(receiver.try_recv().is_err());
}

/// Result frames select one primary artifact; the live snapshot carries
/// the same identities and loses them when the guard evicts the entry.
#[tokio::test]
async fn result_refs_snapshot_primary_and_eviction() {
    let registry = fresh();
    let mut receiver = registry.subscribe();
    let job = registry.register(JobKind::Blender, None, false);
    let _ = next_event(&mut receiver).await; // job_registered

    registry.emit_result(
        job.id(),
        "art_preview",
        "prev",
        3,
        ArtifactFrameMeta {
            name: "preview.webp",
            kind: "preview",
            index: 0,
            primary: false,
        },
    );
    registry.emit_result(
        job.id(),
        "art_model",
        "model",
        9,
        ArtifactFrameMeta {
            name: "output.glb",
            kind: "model",
            index: 1,
            primary: true,
        },
    );
    let first = next_event(&mut receiver).await;
    let second = next_event(&mut receiver).await;
    assert_eq!(first.artifact_name.as_deref(), Some("preview.webp"));
    assert_eq!(first.artifact_kind.as_deref(), Some("preview"));
    assert_eq!(first.artifact_index, Some(0));
    assert_eq!(first.artifact_primary, Some(false));
    assert_eq!(second.artifact_name.as_deref(), Some("output.glb"));
    assert_eq!(second.artifact_kind.as_deref(), Some("model"));
    assert_eq!(second.artifact_index, Some(1));
    assert_eq!(second.artifact_primary, Some(true));

    let listed = registry.list();
    let refs = listed[0].artifacts.as_ref().expect("artifacts");
    assert_eq!(refs.len(), 2);
    assert_eq!(refs[0].artifact_id, "art_preview");
    assert_eq!(refs[1].artifact_id, "art_model");
    assert_eq!(refs.iter().filter(|row| row.primary).count(), 1);

    // The annotation re-emit is artifact-less: no second primary.
    registry.emit_annotations(job.id(), Vec::new());
    let annotations = next_event(&mut receiver).await;
    assert!(annotations.annotations.is_some());
    assert!(annotations.artifact_id.is_none());
    assert!(annotations.artifact_primary.is_none());
    assert_eq!(
        registry.list()[0]
            .artifacts
            .as_ref()
            .expect("artifacts")
            .len(),
        2
    );

    drop(job);
    assert!(registry.list().is_empty(), "eviction drops the snapshot");
}

/// A manifest with many outputs cannot grow a live entry without bound.
#[test]
fn result_refs_are_bounded() {
    let registry = fresh();
    let job = registry.register(JobKind::Blender, None, false);
    for index in 0..70 {
        registry.emit_result(
            job.id(),
            &format!("art_{index}"),
            "sha",
            1,
            ArtifactFrameMeta {
                name: "output.glb",
                kind: "model",
                index: u32::try_from(index).unwrap_or(u32::MAX),
                primary: index == 0,
            },
        );
    }
    let refs = registry.list()[0]
        .artifacts
        .as_ref()
        .expect("artifacts")
        .clone();
    assert_eq!(refs.len(), MAX_ARTIFACT_REFS);
    assert_eq!(refs[0].artifact_id, "art_0");
    assert_eq!(refs[MAX_ARTIFACT_REFS - 1].artifact_id, "art_63");
}

/// A consumer built for the original three result keys still decodes a
/// frame; the additive keys are simply absent on the wire.
#[test]
fn legacy_result_frame_decodes_without_new_keys() {
    #[derive(serde::Deserialize)]
    struct Legacy {
        event: String,
        artifact_id: Option<String>,
        sha256: Option<String>,
        size_bytes: Option<u64>,
    }

    let registry = fresh();
    let mut receiver = registry.subscribe();
    let job = registry.register(JobKind::Images, None, true);
    let registered = receiver.try_recv().expect("registered frame");
    let registered_json = serde_json::to_value(&registered).expect("serialize");
    for key in [
        "artifact_name",
        "artifact_kind",
        "artifact_index",
        "artifact_primary",
    ] {
        assert!(
            registered_json.get(key).is_none(),
            "{key} absent on non-result frames: {registered_json}"
        );
    }
    registry.emit_result(
        job.id(),
        "art_1",
        "abc",
        3,
        ArtifactFrameMeta {
            name: "final_00.png",
            kind: "image",
            index: 0,
            primary: true,
        },
    );
    let event = receiver.try_recv().expect("result frame");
    let json = serde_json::to_value(&event).expect("serialize");
    assert_eq!(json["artifact_name"], "final_00.png");
    let legacy: Legacy = serde_json::from_value(json).expect("legacy decode");
    assert_eq!(legacy.event, "job_result");
    assert_eq!(legacy.artifact_id.as_deref(), Some("art_1"));
    assert_eq!(legacy.sha256.as_deref(), Some("abc"));
    assert_eq!(legacy.size_bytes, Some(3));
}

/// Receive one event with a generous bound (a missed send fails with
/// context at the timeout instead of hanging forever).
async fn next_event(receiver: &mut broadcast::Receiver<JobEvent>) -> JobEvent {
    tokio::time::timeout(std::time::Duration::from_secs(5), receiver.recv())
        .await
        .expect("lifecycle event within 5s")
        .expect("channel open")
}

/// The full lifecycle for one job: registered → cancelled (request)
/// → finished (token was marked). Event fields mirror the live
/// `GET /v1/jobs` row.
#[tokio::test]
async fn events_report_the_full_lifecycle() {
    let registry = fresh();
    let mut receiver = registry.subscribe();
    let job = registry.register(
        JobKind::Images,
        Some("comfy:checkpoints/s.safetensors".to_owned()),
        true,
    );
    let registered = next_event(&mut receiver).await;
    assert_eq!(registered.event, JobEventType::Registered);
    assert_eq!(registered.event.label(), "job_registered");
    assert_eq!(registered.id, *job.id());
    assert_eq!(registered.kind, "images");
    assert_eq!(
        registered.model.as_deref(),
        Some("comfy:checkpoints/s.safetensors")
    );
    assert!(registered.interruptible);
    assert!(!registered.cancelled);
    assert!(registered.started_at_ms > 0);

    assert_eq!(
        registry.cancel(job.id()),
        Some(CancelOutcome {
            cancelled: true,
            interruptible: true,
        })
    );
    let cancelled = next_event(&mut receiver).await;
    assert_eq!(cancelled.event, JobEventType::Cancelled);
    assert_eq!(cancelled.event.label(), "job_cancelled");
    assert_eq!(cancelled.id, *job.id());
    assert!(cancelled.cancelled);
    assert!(cancelled.interruptible);

    drop(job);
    let finished = next_event(&mut receiver).await;
    assert_eq!(finished.event, JobEventType::Finished);
    assert_eq!(finished.event.label(), "job_finished");
    assert_eq!(finished.id, cancelled.id);
    // The token had been marked before the job ended.
    assert!(finished.cancelled);
    assert_eq!(finished.started_at_ms, registered.started_at_ms);
}

/// A job that ends without any cancel reports `cancelled: false` on
/// `job_finished` — the flag is "a cancel had been requested", never
/// an outcome claim.
#[tokio::test]
async fn finish_without_cancel_reports_cancelled_false() {
    let registry = fresh();
    let mut receiver = registry.subscribe();
    let job = registry.register(JobKind::Synthesize, None, false);
    let registered = next_event(&mut receiver).await;
    assert!(!registered.cancelled);
    drop(job);
    let finished = next_event(&mut receiver).await;
    assert_eq!(finished.event, JobEventType::Finished);
    assert!(!finished.cancelled);
    assert!(!finished.interruptible);
    assert!(finished.model.is_none());
}

/// Events are broadcast: every subscriber sees the same sequence, and
/// emitting with NO subscriber is a quiet no-op — observability stays
/// fire-and-forget, never a panic, never back-pressure.
#[tokio::test]
async fn events_fan_out_and_send_without_receivers_is_quiet() {
    let registry = fresh();
    // No subscriber yet: this emit is silently dropped.
    let job = registry.register(JobKind::Chat, None, false);
    let mut first = registry.subscribe();
    let mut second = registry.subscribe();
    drop(job);
    let from_first = next_event(&mut first).await;
    let from_second = next_event(&mut second).await;
    assert_eq!(from_first.event, JobEventType::Finished);
    assert_eq!(from_second.event, JobEventType::Finished);
    assert_eq!(from_first.id, from_second.id);
}

/// The serialized wire shape: the SSE `event:` label mirrors the JSON
/// `event` field (explicit per-variant renames), and `model` is omitted
/// when unknown (`skip_serializing_if`).
#[tokio::test]
async fn event_wire_shape() {
    let registry = fresh();
    let mut receiver = registry.subscribe();
    let job = registry.register(JobKind::Embeddings, None, false);
    let event = next_event(&mut receiver).await;
    let json = serde_json::to_value(&event).expect("serialize");
    assert_eq!(json["event"], "job_registered");
    assert_eq!(json["kind"], "embeddings");
    assert_eq!(json["interruptible"], false);
    assert_eq!(json["cancelled"], false);
    assert!(json.get("model").is_none(), "model omitted: {json}");
    assert!(json["id"].as_str().is_some());
    assert!(json["started_at_ms"].as_u64().is_some());
    drop(job);
}
/// Reconnect replay: `replay_since` returns exactly the missed tail,
/// oldest-first with monotonic `seq`. Five registrations stamp seq
/// 0..=4 on the fresh registry, so a cursor of 1 selects seq 2, 3, 4.
#[test]
fn replay_since_returns_missed_tail_oldest_first() {
    let registry = fresh();
    // Hold the guards: dropping a job emits `job_finished` and would
    // pollute the replay window under test.
    let _held = (0..5)
        .map(|_| registry.register(JobKind::Chat, None, false))
        .collect::<Vec<_>>();
    let tail = registry.replay_since(1).expect("cursor inside window");
    assert_eq!(tail.len(), 3, "seq 2,3,4 follow cursor 1");
    let seqs = tail.iter().map(|event| event.seq).collect::<Vec<_>>();
    assert_eq!(seqs, [2, 3, 4], "oldest-first, no gaps");
    assert!(
        tail.iter()
            .all(|event| event.event == JobEventType::Registered),
        "only registrations were emitted"
    );
}

#[test]
fn replay_since_at_head_is_empty_ok() {
    let registry = fresh();
    let _held = registry.register(JobKind::Chat, None, false);
    // Cursor == head: caught up, nothing to replay.
    assert_eq!(registry.replay_since(0).expect("cursor at head").len(), 0);
    assert!(!registry.cursor_is_stale(0));
    // Cursor < head: inside the window, plain replay (old behavior).
    // Three registrations stamp seq 0,1,2, so a cursor of 1 selects seq 2.
    let registry_full = fresh();
    let _held = (0..3)
        .map(|_| registry_full.register(JobKind::Chat, None, false))
        .collect::<Vec<_>>();
    let tail = registry_full.replay_since(1).expect("cursor < head");
    assert_eq!(tail.iter().map(|event| event.seq).collect::<Vec<_>>(), [2]);
    assert!(!registry_full.cursor_is_stale(1));
    // Cursor > head: a previous process's counter — stale, never a silent
    // "caught up" (the route answers 409 `job_events_cursor_stale`).
    assert!(registry_full.cursor_is_stale(10_000));
    let registry_idle = fresh();
    assert!(
        !registry_idle.cursor_is_stale(0),
        "no events, cursor 0 caught up"
    );
    assert!(
        registry_idle.cursor_is_stale(1),
        "positive cursor on an idle fresh process is stale"
    );
}

/// A cursor predating the retained window is an `Err(skipped)` naming
/// the dropped count — the route owes a gap marker, not a replay.
/// `EVENT_CHANNEL_CAPACITY + 10` registrations evict seq 0..=9, so
/// cursor 0 reports `latest - cursor` (265) as skipped.
#[test]
fn replay_since_predating_window_reports_skipped() {
    let registry = fresh();
    let _held = (0..EVENT_CHANNEL_CAPACITY + 10)
        .map(|_| registry.register(JobKind::Chat, None, false))
        .collect::<Vec<_>>();
    match registry.replay_since(0) {
        Err(skipped) => assert_eq!(skipped, 265),
        Ok(_) => panic!("cursor 0 predates the window"),
    }
    // The window edge itself still replays: cursor 10 selects seq 11
    // oldest-first.
    let edge = registry.replay_since(10).expect("window edge replays");
    assert_eq!(edge.len(), EVENT_CHANNEL_CAPACITY - 1);
    assert_eq!(edge[0].seq, 11);
    assert!(
        edge.windows(2).all(|pair| pair[0].seq + 1 == pair[1].seq),
        "monotonic, no gaps"
    );
}
