# TASK: Transport-agnostic realtime envelope contract

Status: done (2026-12-18)

- Verified 2026-12-18 (lane plan-scout-impl): `cargo test --locked -p
  honkbox-server --test realtime_envelopes` EXIT 0 — the invocation also
  builds and runs the server bin unittest set (685 passed / 0 failed /
  1 ignored); the `realtime_envelopes` suite itself passed, including
  `sse_stream_emits_documented_envelopes`,
  `ws_route_emits_identical_payloads_to_sse` and
  `capabilities_advertises_realtime_carriers` (per-suite counts not
  recorded); `bun run codegen:check` EXIT 0 (openapi covers all 98 mounted
  routes, zero `packages/web-ui/src/gen/` drift — the stale-until-run risk
  did not materialize); `bunx markdownlint-cli2
  docs/guide/realtime-envelopes.md` EXIT 0 after wrapping the one
  over-length line.
- Not implemented: presence/seen-state envelopes — narrowed out on
  2026-12-18 because `crates/api-types/src/api/realtime.rs` defines no
  presence/seen DTO and no server route emits one; the shipped set covers
  token deltas, progress, `events_dropped` and capability flags. Carried
  by `epic-full-ai-cycle` for a future envelope addition.

Priority: P2
Epic: epic-full-ai-cycle
Owner: decision-lane
Acceptance: one documented JSON envelope set shared by SSE, WS and (later)
WT: message/token deltas, generation progress, presence/seen-state, plus
transport capability flags (binary/datagram); `GET /v1/jobs` stays the
snapshot, `/v1/events` transition-only semantics (incl. `events_dropped`
with skip count) are preserved verbatim in the contract.
Verification: contract test asserting the WS route and the SSE route emit
identical envelopes for the same stub run; `bun run codegen:check` green
(DTOs flow through `crates/api-types` → `packages/web-ui/src/gen/`, never
hand-edited)
Links: loop-lore `.tmp/research/ws-wt-realtime-honkbox-2026-11-24.md` §§2-5;
loop-lore `src/transport/` (`TransportProtocol.WebTransport` enum,
`ws → wt` upgrade path already declared client-side);
`FEAT-artifact-delivery-and-job-result-events.md`
Resources: none (doc + contract test only).

## Scope

1. Write the envelope spec: event names, required/optional fields, cancel and
   terminal states, `events_dropped` backpressure frame, capability flags.
2. Express every envelope as a DTO in `crates/api-types` so TS types generate
   into `packages/web-ui/src/gen/` via the existing pipeline.
3. Add the parity contract test (SSE output == WS output for the same stub
   run). Mount WS after `TASK-salvo-websocket-chat-stream.md`; WT falls out
   of the same envelopes later.

## Non-goals

New endpoints, queue-semantics changes, binary/audio payload design (text
JSON only in v1; OpenAI-Realtime-style event lifecycle if voice ever needs it).

## Outcome

Written and VERIFIED (2026-12-18, lane plan-scout-impl). `POST
/v1/chat/stream` token-delta / `[DONE]` / error frames, `GET /v1/events`
transition + `events_dropped` frames, and `features.realtime` are pinned
as DTOs (`crates/api-types/src/api/realtime.rs`), spec
(`docs/guide/realtime-envelopes.md`), and parity test
(`crates/server/tests/realtime_envelopes.rs`: wire-shape pins, SSE
envelope test, SSE==WS payload-equality test, capability-flag test).
Finalization gates all green 2026-12-18: `cargo test --locked -p
honkbox-server --test realtime_envelopes` (EXIT 0, shared
`/tmp/cargo-honkbox` target), `bun run codegen:check` (EXIT 0; checked-in
bindings already matched the `export_ts` decls, worktree clean after the
run), `bunx markdownlint-cli2` on the doc (EXIT 0 after wrapping one
over-length line). Residual note: WS==SSE equality rests on the adapter
forwarding payloads verbatim (no separate WS framing logic exists to
drift).

git issue: 2475645
