//! Deterministic WS chat adapter tests: hand-driven SSE frames and a recording
//! text sink, plus a real-transport Salvo WS round-trip on a port-0 listener.
//!
//! The `#[path]` include compiles the adapter in isolation for the unit tests;
//! the real-transport test exercises the same adapter over an actual Salvo
//! WebSocket.

#[path = "../src/routes/ws_chat.rs"]
mod ws_chat;

use std::cell::Cell;
use std::future::Future;
use std::rc::Rc;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread;

use ws_chat::{
    CANCEL_MARKER, DONE_MARKER, ERROR_MARKER, StreamEnd, WsTextSink, stream_sse_frames, ws_payload,
};

/// Serializes GPU-slot-reserving tests within this binary (see `models`).
static SLOT_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Byte-identical to `super::chat::sse_data`'s framing.
fn sse(payload: &str) -> String {
    format!("data: {payload}\n\n")
}

struct Unpark(thread::Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Tiny executor: the adapter awaits only immediately-ready local futures.
fn block_on<F: Future>(future: F) -> F::Output {
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let mut future = Box::pin(future);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(output) => return output,
            Poll::Pending => thread::park(),
        }
    }
}

#[derive(Default)]
struct RecordingSink {
    frames: Vec<String>,
    open: bool,
    close_after: Option<usize>,
}

impl RecordingSink {
    fn open() -> Self {
        Self {
            open: true,
            ..Self::default()
        }
    }
}

impl WsTextSink for RecordingSink {
    fn is_open(&self) -> bool {
        self.open
    }

    // The trait requires async; this recording stub has no await.
    #[allow(clippy::unused_async_trait_impl)]
    async fn send_text(&mut self, frame: &str) -> Result<(), ()> {
        if !self.open {
            return Err(());
        }
        self.frames.push(frame.to_owned());
        if self.close_after.is_some_and(|n| self.frames.len() >= n) {
            self.open = false;
        }
        Ok(())
    }
}

#[test]
fn upgraded_socket_receives_the_sse_payload_sequence() {
    let mut sink = RecordingSink::open();
    let cancels = Rc::new(Cell::new(0));
    let count = Rc::clone(&cancels);
    let mut frames = vec![
        sse(r#"{"token":"one"}"#),
        sse(r#"{"token":"two"}"#),
        sse(DONE_MARKER),
    ]
    .into_iter();

    let end = block_on(stream_sse_frames(
        &mut sink,
        || {
            let frame = frames.next();
            async move { frame.map(Ok) }
        },
        move || count.set(count.get() + 1),
    ));

    assert_eq!(end, StreamEnd::Done);
    assert_eq!(
        sink.frames,
        vec![r#"{"token":"one"}"#, r#"{"token":"two"}"#, DONE_MARKER]
    );
    assert_eq!(cancels.get(), 0, "a normal [DONE] must not cancel the job");
}

#[test]
fn client_disconnect_cancels_the_in_flight_job() {
    let mut sink = RecordingSink::open();
    sink.close_after = Some(1); // client drops the socket after the first token
    let cancels = Rc::new(Cell::new(0));
    let count = Rc::clone(&cancels);
    let mut frames = vec![
        sse(r#"{"token":"first"}"#),
        sse(r#"{"token":"second"}"#),
        sse(DONE_MARKER),
    ]
    .into_iter();

    let end = block_on(stream_sse_frames(
        &mut sink,
        || {
            let frame = frames.next();
            async move { frame.map(Ok) }
        },
        move || count.set(count.get() + 1),
    ));

    assert_eq!(end, StreamEnd::Disconnected);
    assert_eq!(cancels.get(), 1, "disconnect must cancel once");
    assert_eq!(sink.frames, vec![r#"{"token":"first"}"#]);
    assert!(
        frames.next().is_some(),
        "the job still had work in flight when the client left"
    );
}

#[test]
fn error_frame_preserves_the_named_markers_without_a_done() {
    let mut sink = RecordingSink::open();
    let cancels = Rc::new(Cell::new(0));
    let count = Rc::clone(&cancels);
    let error = format!(r#"{{"error":"chat failed: {CANCEL_MARKER}"}}"#);
    let mut frames = vec![sse(r#"{"token":"partial"}"#), sse(&error), sse(DONE_MARKER)].into_iter();

    let end = block_on(stream_sse_frames(
        &mut sink,
        || {
            let frame = frames.next();
            async move { frame.map(Ok) }
        },
        move || count.set(count.get() + 1),
    ));

    assert!(
        matches!(&end, StreamEnd::Error(payload) if payload == &error),
        "error payload was altered: {end:?}"
    );
    let last = sink.frames.last().expect("error frame was sent");
    assert!(last.contains(ERROR_MARKER), "lost the error marker: {last}");
    assert!(
        last.contains(CANCEL_MARKER),
        "lost the cancellation marker: {last}"
    );
    assert!(
        !sink.frames.iter().any(|frame| frame == DONE_MARKER),
        "an error stream must not emit [DONE]"
    );
    assert_eq!(cancels.get(), 1, "a failed stream cancels the job");
}

#[test]
fn ws_payload_skips_non_data_lines_and_keeps_bytes() {
    assert_eq!(ws_payload("data: hello\n\n"), Some("hello"));
    assert_eq!(ws_payload("data: [DONE]\n\n"), Some(DONE_MARKER));
    assert_eq!(ws_payload(": keep-alive\n\n"), None);
    assert_eq!(ws_payload("\n"), None);
    assert_eq!(ws_payload("event: nope\n"), None);
}

// ---------------------------------------------------------------------------
// Real-transport: Salvo WebSocket over a port-0 listener.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn real_transport_ws_forwards_sse_envelope() {
    use futures_util::StreamExt;
    use salvo::conn::Listener;
    use salvo::prelude::*;
    use salvo::websocket::{Message, WebSocketUpgrade};

    struct SalvoSink {
        ws: salvo::websocket::WebSocket,
        open: bool,
    }
    impl WsTextSink for SalvoSink {
        fn is_open(&self) -> bool {
            self.open
        }
        async fn send_text(&mut self, frame: &str) -> Result<(), ()> {
            if !self.open {
                return Err(());
            }
            self.ws.send(Message::text(frame)).await.map_err(|_| {
                self.open = false;
            })
        }
    }

    #[handler]
    async fn ws_echo(req: &mut Request, res: &mut Response) {
        let frames = vec![
            sse(r#"{"token":"one"}"#),
            sse(r#"{"token":"two"}"#),
            sse(DONE_MARKER),
        ];
        WebSocketUpgrade::new()
            .upgrade(req, res, move |ws| async move {
                let mut sink = SalvoSink { ws, open: true };
                let mut iter = frames.into_iter();
                let _ = stream_sse_frames(
                    &mut sink,
                    || {
                        let f = iter.next();
                        async move { f.map(Ok) }
                    },
                    || {},
                )
                .await;
            })
            .await
            .expect("upgrade");
    }

    let _slot = SLOT_LOCK.lock().await;
    let router = Router::with_path("v1/chat/websocket").get(ws_echo);
    let acceptor = salvo::conn::tcp::TcpListener::new("127.0.0.1:0")
        .bind()
        .await;
    let addr = acceptor.local_addr().expect("local addr");
    let server = salvo::Server::new(acceptor);
    let handle = server.handle();
    let task = tokio::spawn(server.try_serve(router));

    let url = format!("ws://{addr}/v1/chat/websocket");
    let (mut ws, _resp) = tokio_tungstenite::connect_async(&url)
        .await
        .expect("ws connect");

    let mut received = Vec::new();
    while let Some(msg) = ws.next().await {
        let msg = msg.expect("ws msg");
        if msg.is_text() {
            let text = msg.into_text().expect("utf8").to_string();
            let is_done = text == DONE_MARKER;
            received.push(text);
            if is_done {
                break;
            }
        } else if msg.is_close() {
            break;
        }
    }

    assert_eq!(
        received,
        vec![r#"{"token":"one"}"#, r#"{"token":"two"}"#, DONE_MARKER],
        "real WS transport must preserve SSE payload envelope"
    );

    let _ = ws.close(None).await;
    handle.stop_graceful(None);
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), task).await;
}
