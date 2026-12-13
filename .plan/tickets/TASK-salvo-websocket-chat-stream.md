# TASK: Salvo WebSocket chat-stream route (mirror of SSE)

> **SUPERSEDED (2026-12-02):** Axum was retired in `debba50` / `5a3d8f8`;
> Salvo serves all traffic, and WS chat is already mounted in
> `salvo_routes/specials.rs`. Text below is retained as history.

Status: In Progress
**Scope:** Closeout: run named gates for landed WS chat stream, update ticket honestly
Priority: P2
Epic: epic-full-ai-cycle
Owner: ws-chat-closeout (epic-full-ai-cycle)
Acceptance: one WS route served through salvo emitting the same token stream
as `POST /v1/chat/stream` SSE — same chunk envelope, same bearer/JWT/scopes
contract enforced before the upgrade, same cooperative-cancel semantics; SSE
stays the baseline fallback.
Verification: `cargo test --locked -p honkbox-server --test websocket_chat_stream`
(port-0 listener, `Drop` teardown, per-test owned DB), `bun run check`,
`bun run codegen:check`
Links: loop-lore `.tmp/research/ws-wt-realtime-honkbox-2026-11-24.md` §§1-5;
loop-lore `.tmp/research/ws-wt-realtime-honkbox-salvo-addendum-2026-11-24.md`;
`TASK-salvo-migration-decision.md` (revisit trigger 2)
Resources: per-test port 0, owned in-memory DB, deterministic teardown in
`finally`/`Drop`; no shared ports.

## Gates owed

- `bun run check` — not run by this lane: workspace-wide (clippy all targets + tsc + codegen:check); no product code changed in this commit.
- `bun run codegen:check` — not run by this lane: builds `honkbox-server` against the contended shared target dir; no DTO or OpenAPI surface touched.

## Precondition

Starts only after the salvo cutover serves traffic. Current state (2026-12-02):
`main.rs::serve()` serves `salvo_app::router()`, and WS chat is already mounted
in `salvo_routes/specials.rs`. Axum has no native WS story worth keeping —
this route lands on salvo only.

## Scope

1. Enable salvo `websocket` feature (currently `oapi server server-handle
   socket2 http1 compression affix-state` — no `websocket`, no `quinn`).
2. One route, e.g. `GET /v1/chat/stream/ws`, mounted **inside** the hooped API
   router so the existing `RequireBearer` hoop runs before
   `WebSocketUpgrade::new().upgrade` — no new auth code, same 401
   OpenAI-shaped rejections, same probe exemptions.
3. Emit the byte-identical chunk envelope the SSE route emits (OpenAI-chunk
   shape the ecosystem already consumes); close frame on job terminal state;
   client close == cooperative cancel, same as SSE disconnect.
4. One integration test through a real port-0 listener (not oneshot): connect,
   authenticate, stream one stub completion, assert envelope parity with the
   SSE route output for the same prompt.

## Non-goals

Job-progress WS (separate ticket if wanted), binary/audio frames over WS,
WebTransport (`TASK-salvo-webtransport-spike.md`), removing SSE.


git issue: 6b4b8e1

## Remaining
Close-out (2026-12-11, ws-chat-closeout lane, branch `feat/salvo-websocket-chat-stream-2026-12-11` off master `6b799990`): the earlier "no test file" note was stale. The parity test landed on master under a different name than this tickets Verification line:

- `crates/server/tests/realtime_envelopes.rs::ws_route_emits_identical_payloads_to_sse` — real port-0 listener (`tests/support/listener.rs` binds `127.0.0.1:0`; graceful `shutdown` plus `Drop` abort fallback; per-instance, no shared ports), same stub run over `POST /v1/chat/stream` SSE and `GET /v1/chat/websocket` WS through `salvo_app::router()`, asserting byte-for-byte payload parity including the `[DONE]` sentinel.
- `crates/server/tests/ws_chat.rs` — adapter contract (cancel on client disconnect, error markers preserved, non-`data:` lines skipped) plus a real-transport Salvo WS round-trip on a port-0 listener.
- Mount + auth: route inside the hooped router (`salvo_routes/specials.rs:345`), bearer enforced upstream of the upgrade; capabilities advertise `features.realtime.websocket: true` (asserted by `realtime_envelopes.rs::capabilities_advertises_realtime_carriers`).

Gate mapping: Verification names `cargo test --locked -p honkbox-server --test websocket_chat_stream`; that binary does not exist — the landed equivalents are `--test realtime_envelopes` and `--test ws_chat`, which the close-out lane ran green (see Fixed).

Status stays `in-progress` only because `bun run check` and `bun run codegen:check` were not re-run by this lane (see Gates owed). The acceptance criteria themselves are met by existing code and green tests.

