//! In-flight job registry (NEW-3, Feature-Survey §4): every GPU route
//! registers its job (id, kind, model, started-at, cancel token) for the
//! lifetime of the request; `GET /v1/jobs` lists the registry and
//! `POST /v1/jobs/{id}/cancel` marks a job's token.
//!
//! Cancellation semantics are **cooperative** by design. GPU inference runs
//! on the blocking pool across one synchronous C FFI call (llama.cpp /
//! sd.cpp / whisper.cpp). Marking the token cannot itself reach into a
//! call — but backends can expose an engine-level stop the route bridges
//! the token into:
//!
//! - `/v1/images/generations` checks the token between images and stops
//!   before generating the remaining ones, and — since the sd.cpp backend
//!   gained `sd_cancel_generation` — aborts the RUNNING single-image
//!   generation mid-sampling too (a queued job aborts before its first
//!   image; a cancelled image answers 409 `job_cancelled` naming the
//!   interrupted image, never a partial render);
//! - the streaming chat routes check the token at every token boundary and
//!   abort the pipeline at the next one (the same path an SSE disconnect
//!   takes);
//! - single-shot calls that have no engine stop (sync chat/completions,
//!   embeddings, transcribe, synthesize, translations) run to completion.
//!   `cancel` reports both facts separately: `cancelled` (the token was
//!   marked — true for every found id) and `interruptible` (whether the
//!   work can actually stop early). They are never conflated.
//!
//! The registry is process-global like the residency ledger. Entries are
//! removed when the route handler's [`JobGuard`] drops, so the registry
//! only ever holds live work — this is a liveness view, not history.
//!
//! Ids reach callers as the `X-Job-Id` response header. On SSE routes the
//! header precedes the stream body, so a client can cancel the very stream
//! it is reading. On sync routes the header arrives with the completed
//! response (too late to cancel that same request) — clients that need to
//! cancel discover ids from `GET /v1/jobs` instead.
//!
//! # Lifecycle events (`GET /v1/events`)
//!
//! Every transition emits a [`JobEvent`](honkbox_api_types::JobEvent) on a process-wide
//! [`tokio::sync::broadcast`] channel (`subscribe`): `job_registered` when
//! a job enters the registry, `job_cancelled` the moment a cancel is
//! REQUESTED, and `job_finished` when the job leaves the registry (the
//! event's `cancelled` flag says whether the token had been marked — for a
//! non-interruptible job that still means the FFI call ran to completion).
//! Progress-reporting backends also emit `job_progress` (step / total / pct)
//! and artifact-producing routes emit `job_result` (artifact id / sha256 /
//! size); neither is a lifecycle transition.
//! Emission is fire-and-forget: with no live subscribers the send fails and
//! the event is dropped; a subscriber that falls more than
//! [`EVENT_CHANNEL_CAPACITY`](state::EVENT_CHANNEL_CAPACITY) events behind gets a `Lagged` error (the SSE
//! route surfaces that as an `events_dropped` frame, never a lie by
//! omission). Every emission is also kept in a bounded replay window keyed
//! by its monotonic `seq`, so a reconnect with `?since=` / `Last-Event-ID`
//! replays only what it missed; a cursor older than the window collapses to
//! `events_dropped`. `GET /v1/jobs` stays the snapshot for cursor-less
//! clients.

#[path = "jobs_registry/external_state.rs"]
mod external_state;
#[path = "jobs_registry/guard.rs"]
mod guard;
#[path = "jobs_registry/ops.rs"]
mod ops;
#[path = "jobs_registry/state.rs"]
mod state;
#[path = "jobs_registry/video_jobs.rs"]
pub(crate) mod video_jobs;

// Integration tests path-include this module and use only part of the surface.
#[allow(unused_imports)]
pub(crate) use external_state::{ExternalJobRecord, ExternalJobState, ExternalTransitionError};
#[allow(unused_imports)]
pub(crate) use guard::JobGuard;
#[allow(unused_imports)]
pub(crate) use state::{ArtifactFrameMeta, JobKind, Registry, global};

#[cfg(test)]
#[path = "jobs_registry/tests.rs"]
mod tests;
