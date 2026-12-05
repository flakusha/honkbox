//! Transport-agnostic realtime envelope DTOs
//! (`TASK-realtime-envelope-contract`, spec in
//! `docs/guide/realtime-envelopes.md`).
//!
//! One JSON envelope set shared by SSE (`GET /v1/events`,
//! `POST /v1/chat/stream`), WebSocket (`GET /v1/chat/websocket`, which
//! forwards SSE payloads byte-for-byte as text frames), and later
//! WebTransport. The wire shapes here are pinned byte-identical to what the
//! routes emit: field order matters (`events_dropped` especially), and the
//! parity test fails on any drift.

use super::{Deserialize, Serialize, TS, ToSchema};

/// One chat token delta (`POST /v1/chat/stream` `data:` payload, forwarded
/// verbatim as a WS text frame). Single field, so declaration order is the
/// wire order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ChatTokenDelta {
    /// Token text for this step (a word piece, not a whole reply).
    pub token: String,
}

/// Terminal error frame of a chat stream (`data:` payload, forwarded
/// verbatim as a WS text frame). A stream carrying this frame never emits
/// `[DONE]` after it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct ChatStreamError {
    /// `chat failed: …` cause (or `cancelled` on the cancel path).
    pub error: String,
}

/// Marker for the backpressure frame: the only envelope whose `event` is
/// `events_dropped` (not a [`super::JobEventType`] transition).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub enum DroppedFrameType {
    /// The frame reports skipped events, never the events themselves.
    #[serde(rename = "events_dropped")]
    EventsDropped,
}

/// Honest gap marker (`GET /v1/events`): the cursor predates the retained
/// window, or a live subscriber fell behind. Serializes byte-identical to
/// the route frame: `{"event":"events_dropped","skipped":N}` (field order
/// is the wire order — declaration order must not change).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
pub struct EventsDropped {
    /// Always [`DroppedFrameType::EventsDropped`].
    pub event: DroppedFrameType,
    /// Skipped event count (replay gap or lagged-behind count).
    pub skipped: u64,
}

/// Transport capability flags: what this server's realtime surface can do.
/// Text JSON only in v1 (no binary/audio payload design); WebTransport
/// falls out of the same envelopes later.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, TS, ToSchema)]
#[allow(clippy::struct_excessive_bools)]
pub struct RealtimeTransport {
    /// `true`: SSE streams (`GET /v1/events`, `POST /v1/chat/stream`).
    pub sse: bool,
    /// `true`: WebSocket chat (`GET /v1/chat/websocket`).
    pub websocket: bool,
    /// `true` when a WebTransport endpoint serves these envelopes (always
    /// `false` in v1 — no WT route exists yet).
    pub webtransport: bool,
    /// `true` when frames may carry binary payloads (always `false` in
    /// v1 — text JSON only, a non-goal of this contract).
    pub binary_frames: bool,
    /// `true` when datagrams may carry envelopes (always `false` in v1).
    pub datagrams: bool,
}
