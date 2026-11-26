//! WebSocket chat stream adapter, mounted at `GET /v1/chat/websocket`.
//!
//! Mirrors the native SSE stream contract without rebuilding the generation
//! pipeline: the Salvo handler reads the first WS text message as a
//! `ChatRequest`, calls `post_chat_stream`, and forwards the resulting SSE
//! body frames as WS text payloads. The job/lease lifecycle, `RequestCancel`
//! and terminal-frame handling stay in the chat route; this module provides
//! the payload mapping helpers and stream-end contract. No manifest or DTO is
//! touched here.

use std::future::Future;
use std::io;

/// SSE terminal sentinel: WS forwards it as text, not as a close frame.
pub(crate) const DONE_MARKER: &str = "[DONE]";

/// JSON key of the SSE error envelope; its value is forwarded verbatim.
pub(crate) const ERROR_MARKER: &str = "\"error\"";

/// Named value the registry/pipeline cancellation path writes into that key.
#[allow(
    dead_code,
    reason = "harness-only WS adapter surface; tested in tests/ws_chat.rs"
)]
pub(crate) const CANCEL_MARKER: &str = "cancelled";

/// How the stream stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "harness-only WS adapter surface; tested in tests/ws_chat.rs"
)]
pub(crate) enum StreamEnd {
    /// The SSE `[DONE]` frame was forwarded; no cancel is due.
    Done,
    /// The client closed the socket or a send failed.
    Disconnected,
    /// A terminal error frame was forwarded, with its payload intact.
    Error(String),
    /// The upstream ended before `[DONE]`, so the job is cancelled.
    Exhausted,
}

/// The only transport surface this adapter needs from a Salvo WebSocket.
#[allow(
    dead_code,
    reason = "harness-only WS adapter surface; tested in tests/ws_chat.rs"
)]
pub(crate) trait WsTextSink {
    /// False once the client sent a close frame or the socket failed.
    fn is_open(&self) -> bool;

    /// Send one text frame; `Err` means the client is gone.
    fn send_text(&mut self, frame: &str) -> impl Future<Output = Result<(), ()>> + Send;
}

/// Strip one SSE `data:` frame to the payload the WS text frame carries.
/// Non-data lines (keep-alives, comments, blank lines) carry no payload.
pub(crate) fn ws_payload(frame: &str) -> Option<&str> {
    let payload = frame.strip_prefix("data: ")?;
    let payload = payload.trim_end_matches(['\r', '\n']);
    (!payload.is_empty()).then_some(payload)
}

/// Cancel on every exit except the terminal `[DONE]` frame, mirroring
/// `CancelOnDrop`'s done flag: any other end leaves work in flight.
#[allow(
    dead_code,
    reason = "harness-only WS adapter surface; tested in tests/ws_chat.rs"
)]
struct CancelUnlessDone<C: FnOnce()> {
    cancel: Option<C>,
}

impl<C: FnOnce()> CancelUnlessDone<C> {
    #[allow(
        dead_code,
        reason = "harness-only WS adapter surface; tested in tests/ws_chat.rs"
    )]
    fn disarm(&mut self) {
        drop(self.cancel.take());
    }
}

impl<C: FnOnce()> Drop for CancelUnlessDone<C> {
    fn drop(&mut self) {
        if let Some(cancel) = self.cancel.take() {
            cancel();
        }
    }
}

/// Forward SSE-framed items as WebSocket text frames until `[DONE]`, an
/// error payload, a closed socket, or upstream exhaustion. `on_cancel` runs
/// exactly once on every non-`Done` exit; the mounted caller uses it to
/// cancel the job token (the `CancelOnDrop` body wrapper handles the
/// `RequestCancel` flag and the pipeline `abort` hook when it drops).
///
/// Error payloads are passed through byte-for-byte, so the named
/// `"error": "cancelled"` / `"error": "chat failed: …"` markers survive.
#[allow(
    dead_code,
    reason = "harness-only WS adapter surface; tested in tests/ws_chat.rs"
)]
pub(crate) async fn stream_sse_frames<S, N, Fut, C>(
    sink: &mut S,
    mut next_frame: N,
    on_cancel: C,
) -> StreamEnd
where
    S: WsTextSink,
    N: FnMut() -> Fut,
    Fut: Future<Output = Option<Result<String, io::Error>>>,
    C: FnOnce(),
{
    let mut cancel = CancelUnlessDone {
        cancel: Some(on_cancel),
    };
    loop {
        if !sink.is_open() {
            return StreamEnd::Disconnected;
        }
        let Some(frame) = next_frame().await else {
            return StreamEnd::Exhausted;
        };
        let Ok(frame) = frame else {
            return StreamEnd::Exhausted;
        };
        let Some(payload) = ws_payload(&frame) else {
            continue;
        };
        let is_done = payload == DONE_MARKER;
        let is_error = payload.contains(ERROR_MARKER);
        if sink.send_text(payload).await.is_err() {
            return StreamEnd::Disconnected;
        }
        if is_done {
            cancel.disarm();
            return StreamEnd::Done;
        }
        if is_error {
            return StreamEnd::Error(payload.to_owned());
        }
    }
}
