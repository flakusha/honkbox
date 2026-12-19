//! Job registry routes (`/v1/jobs`, cancel verbs, `/v1/events` SSE),
//! extracted from `routes.rs`.
//!
//! The router registrations stay in `routes.rs`: the `OpenAPI` coverage gate
//! scans that file for `.route()` calls. Only handlers and their helpers live
//! here.

use std::collections::HashMap;
use std::convert::Infallible;
use std::time::Duration;

use bytes::Bytes;
use honkbox_api_types::{JobCancelResult, JobEvent, JobList};
use salvo::http::{HeaderValue, ResBody, StatusCode, header};
use salvo::prelude::{Response, Text};
use tokio_stream::{
    StreamExt as _,
    wrappers::{BroadcastStream, IntervalStream, errors::BroadcastStreamRecvError},
};

use super::openai_constraints::{json_response, openai_error_response};

/// `GET /v1/jobs` (NEW-3): the in-flight registry — admitted GPU requests
/// (running, or waiting in the admission queue), oldest first. Entries
/// appear when a route admits a request and vanish when it ends; this is a
/// liveness view, not history (see `jobs_registry`).
#[utoipa::path(
    get,
    path = "/v1/jobs",
    responses(
        (status = 200, description = "In-flight jobs", body = JobList),
    )
)]
pub(crate) async fn get_jobs() -> Response {
    json_response(
        StatusCode::OK,
        JobList {
            object: "list".to_owned(),
            data: crate::jobs_registry::global().list(),
        },
    )
}

/// Shared cancel machinery for `POST /v1/jobs/{id}/cancel` and
/// `DELETE /v1/jobs/{id}` (same semantics, two spellings — the REST-shaped
/// verb and the explicit action): mark the job's cooperative-stop token
/// and answer honestly. 200 `{cancelled: bool}` — `true` for EVERY found
/// id, because the token was marked; whether the work actually stops early
/// is the separate `interruptible` contract reported by `GET /v1/jobs`
/// and the job lifecycle events (image generations check between images
/// AND mid-sampling via `sd_cancel_generation`; streaming chat checks at
/// the next token boundary; a single blocking FFI call runs to completion).
/// 404: unknown id (never registered, or the request already ended — the
/// registry holds live work only).
pub(super) fn cancel_job_response(id: &str) -> Response {
    if let Some(outcome) = crate::jobs_registry::global().cancel(id) {
        json_response(
            StatusCode::OK,
            JobCancelResult {
                cancelled: outcome.cancelled,
            },
        )
    } else {
        let mut response = Response::new();
        response.status_code(StatusCode::NOT_FOUND);
        response.render(Text::Plain(format!("unknown job id {id:?}")));
        response
    }
}

/// `POST /v1/jobs/{id}/cancel` (NEW-3): mark the job's cooperative-stop
/// token. See [`cancel_job_response`] for the honest response contract.
#[utoipa::path(
    post,
    path = "/v1/jobs/{id}/cancel",
    responses(
        (status = 200, description = "Token marked", body = JobCancelResult),
        (status = 404, description = "Unknown job id"),
    )
)]
pub(crate) async fn post_job_cancel(id: String) -> Response {
    cancel_job_response(&id)
}

/// `DELETE /v1/jobs/{id}`: the REST-shaped spelling of
/// `POST /v1/jobs/{id}/cancel` — deleting an in-flight job means requesting
/// its cooperative cancel, nothing more. Same token machinery, same honest
/// 200 `{cancelled}` / 404 contract (see [`cancel_job_response`]); the
/// DELETE does not wait for the job to end and never removes finished-work
/// records (job bundles under `<data_dir>/jobs/` are a separate concern).
#[utoipa::path(
    delete,
    path = "/v1/jobs/{id}",
    responses(
        (status = 200, description = "Cancel requested (same contract as POST /v1/jobs/{id}/cancel)", body = JobCancelResult),
        (status = 404, description = "Unknown job id"),
    )
)]
pub(crate) async fn delete_job(id: String) -> Response {
    cancel_job_response(&id)
}

/// `GET /v1/events`: the registry-wide job lifecycle feed as a
/// Server-Sent-Events stream (observability only — it registers no job and
/// touches no GPU slot). Every in-flight GPU job of every kind emits:
///
/// - `event: job_registered` — the job entered the registry (route
///   admitted the request; it may still be waiting in the admission
///   queue);
/// - `event: job_cancelled` — a cancel was REQUESTED for the job (POST
///   `.../cancel` or DELETE `/v1/jobs/{id}`); not a completion event;
/// - `event: job_finished` — the job left the registry (its request ended,
///   any outcome);
/// - `event: job_progress` — a work update: `step`, `total_steps`, and
///   `pct` (percent, 0..=100; omitted when the total is 0);
/// - `event: job_result` — an artifact was produced: `artifact_id`,
///   `sha256`, `size_bytes`. A job may emit several; not a completion
///   signal.
///
/// Each frame's JSON `data` mirrors the SSE `event` line in its `event`
/// field (`JobEvent`): `id`, `kind`, `model` (when known),
/// `started_at_ms`, `interruptible`, and `cancelled` (= a cancel had been
/// requested at that point; on `job_finished` it is `true` for a
/// token-marked job, which for a non-interruptible job still ran to
/// completion), plus the progress/result fields above when applicable.
/// Every frame also carries `id:` with the event monotonic `seq`, so an
/// `EventSource` client resumes automatically via `Last-Event-ID`.
/// Connections without a cursor are live-only. A reconnect cursor —
/// `?since=<seq>` (wins when both are present) or the `Last-Event-ID`
/// header — replays only the events after it, oldest first, ahead of the
/// live stream. A cursor older than the retained 256-event window, or a
/// live subscriber that falls more than 256 events behind, gets one
/// `events_dropped` frame naming the skipped count (honest gap marker,
/// never silent skipping) instead of the missed events. `GET /v1/jobs`
/// stays the current-state snapshot for clients with no cursor.
#[utoipa::path(
    get,
    path = "/v1/events",
    responses(
        (status = 200, description = "SSE stream of job events (job_registered / job_cancelled / job_finished / job_progress / job_result; catalogue above)", content_type = "text/event-stream"),
    )
)]
pub(crate) async fn get_events(
    query: HashMap<String, String>,
    last_event_id: Option<String>,
) -> Response {
    let registry = crate::jobs_registry::global();
    // Reconnect cursor: explicit ?since= wins, else the SSE-standard
    // Last-Event-ID (auto-sent by EventSource when frames carry id:).
    // An unparseable cursor resumes live-only - a stale client never 400s.
    let cursor: Option<u64> = query
        .get("since")
        .and_then(|s| s.parse().ok())
        .or_else(|| last_event_id.as_deref().and_then(|s| s.parse().ok()));
    // The event `seq` is an in-process counter that restarts at 0 on every
    // boot, so a cursor PAST the current head can only come from a previous
    // process: replaying it would silently drop every future event until
    // the counter re-reaches the old cursor. Refuse it (409,
    // `job_events_cursor_stale`) so the client knows to resync from
    // `GET /v1/jobs` and reconnect without a cursor — never a silent
    // "caught up".
    if let Some(cursor) = cursor
        && registry.cursor_is_stale(cursor)
    {
        return openai_error_response(
            StatusCode::CONFLICT,
            format!(
                "event cursor {cursor} is ahead of this process's event sequence; \
                 the event counter restarted (server restart?) — resync \
                 from GET /v1/jobs and reconnect without a cursor",
            ),
            Some("job_events_cursor_stale"),
        );
    }
    // Subscribe BEFORE replaying so events admitted between the replay
    // snapshot and the subscription are not lost; de-duplicate by seq.
    let receiver = registry.subscribe();
    let mut replayed_through: Option<u64> = None;
    let mut prefix: Vec<Bytes> = Vec::new();
    if let Some(cursor) = cursor {
        match registry.replay_since(cursor) {
            Ok(missed) => {
                replayed_through = missed.last().map(|event| event.seq).or(Some(cursor));
                prefix.extend(missed.iter().map(job_event_frame));
            }
            Err(skipped) => {
                replayed_through = Some(cursor);
                prefix.push(events_dropped_frame(skipped));
            }
        }
    }
    // Replay first, then live: only the events after the cursor. A cursor
    // older than the retained window collapses to one gap marker.
    let live = BroadcastStream::new(receiver).filter_map(move |item| match item {
        Ok(event) => {
            if replayed_through.is_some_and(|max| event.seq <= max) {
                return None;
            }
            Some(Ok::<_, Infallible>(job_event_frame(&event)))
        }
        // Lagging consumers get a named gap instead of silently skipped events.
        Err(BroadcastStreamRecvError::Lagged(skipped)) => Some(Ok(events_dropped_frame(skipped))),
    });
    // An idle stream still needs a comment every 15s so proxies and clients
    // do not treat it as dead.
    let keep_alive = IntervalStream::new(tokio::time::interval(Duration::from_secs(15)))
        .skip(1)
        .map(|_| Ok::<_, Infallible>(Bytes::from_static(b":\n\n")));
    let stream = tokio_stream::iter(prefix.into_iter().map(Ok::<_, Infallible>))
        .chain(live)
        .merge(keep_alive);
    let mut response = Response::new();
    response.status_code(StatusCode::OK);
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response.body = ResBody::stream(stream);
    response
}

/// One SSE frame for a registry lifecycle event: the `event:` line mirrors
/// the JSON `event` field, so JSON-only consumers can ignore the envelope;
/// the `id:` line carries the monotonic `seq`, so `EventSource` clients
/// resume with `Last-Event-ID` on reconnect.
pub(super) fn job_event_frame(event: &JobEvent) -> Bytes {
    Bytes::from(format!(
        "event: {}\nid: {}\ndata: {}\n\n",
        event.event.label(),
        event.seq,
        serde_json::to_string(&event).unwrap_or_default(),
    ))
}

/// Honest gap marker: the cursor predates the retained window (or the live
/// subscriber fell behind), so the missed events are named by count instead
/// of silently skipped.
fn events_dropped_frame(skipped: u64) -> Bytes {
    Bytes::from(format!(
        "event: events_dropped\ndata: {{\"event\":\"events_dropped\",\"skipped\":{skipped}}}\n\n"
    ))
}

#[cfg(test)]
#[path = "jobs/tests.rs"]
mod tests;
