# TASK: Salvo WebSocket chat-stream route (mirror of SSE)

> **SUPERSEDED (2026-12-02):** Axum was retired in `debba50` / `5a3d8f8`;
> Salvo serves all traffic, and WS chat is already mounted in
> `salvo_routes/specials.rs`. Text below is retained as history.

Status: proposed
Priority: P2
Epic: epic-full-ai-cycle
Owner: unassigned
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

Verified against master e542a176 in the docs/plan-header-reconcile-2026-12-09 worktree (header above already notes the salvo supersession). Met by code: the WS route is mounted at `GET /v1/chat/websocket` in `crates/server/src/salvo_routes/specials.rs:345` with the hooped router (bearer enforced upstream), the adapter lives in `crates/server/src/routes/ws_chat.rs` (`#[path]`-included at `specials.rs:19-20`), salvo `websocket` is in the feature set, and capabilities report `websocket: true` (`crates/server/src/routes/capabilities.rs:422`). Unmet / unverifiable:

- Acceptance criterion 4 (integration test through a real port-0 listener asserting envelope parity with the SSE route) has no test file: `crates/server/tests/websocket_chat_stream.rs` does not exist on master, and no cargo test was run in this cargo-free lane. The parity/close-frame contract is therefore unproven by the ticket's own gate.

Status stays `proposed` until that test lands and runs.
