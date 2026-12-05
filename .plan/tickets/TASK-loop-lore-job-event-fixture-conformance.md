# TASK: loop-lore job-event fixture conformance

Status: proposed
Priority: P2
Epic: epic-cross-app-integration
Owner: unassigned
Acceptance: one honkbox-owned fixture pins the exact SSE bytes for `job_progress`, `job_result`, `events_dropped`, a `?since=`-resumed `id:` sequence, and one unknown event name; the loop-lore handoff test asserts the shipped `src/integrations/honkbox/result-ingest.ts` parser tolerates unknown events, keeps artifact refs, surfaces the last seq cursor, and takes the gap path on `events_dropped`. Doc/fixture only: no honkbox route, DTO field, event name, or `crates/` code changes.
Verification: honkbox side `bun run audit:plan-refs` and `bun run plan:index:check` (doc-only; no markdownlint dependency in this repo); loop-lore side (cross-repo handoff, not run in this repo) `bun test src/integrations/honkbox/result-ingest.test.ts` with the fixture copied verbatim, then `bun run check`. No `cargo` build, server smoke, GPU, or network in this ticket.
Links: `.tmp/research/next-research-areas-proposal-2026-12-05.md:11-16,98-106`; `.tmp/research/loop-lore-integration-gaps-for-honkbox-2026-12-05.md:34,84-86`; `crates/server/src/routes/jobs.rs:103-135,143-183,205-225`; `crates/api-types/src/api/jobs.rs:134-155,171-185,206-238`; loop-lore `src/integrations/honkbox/result-ingest.ts:187-224,226-252,311-319,479-531`.
Resources: the fenced fixture below, inline in this ticket; no model, GPU, port, DB, or download.

## Wire truth to pin

Honkbox emits one SSE frame per lifecycle event: `event:` mirrors the JSON `event` field and `id:` carries the monotonic `seq` (`jobs.rs:205-215`); `JobEvent` is a flat DTO with `seq` plus optional progress/artifact fields (`api-types/src/api/jobs.rs:171-185,206-238`). The gap frame has no `id:` line and carries only `skipped` (`jobs.rs:218-225`; byte-exact assertion in `crates/server/src/routes/jobs/tests.rs:18-26`). An unparseable or stale `?since=`/`Last-Event-ID` cursor is live-only or collapses to one gap frame, never a 400 (`jobs.rs:148-171`). Replayed events are emitted before live ones, and the live stream filters `seq <= replayed_through`; a lagged subscriber gets `events_dropped` instead of silently skipped bytes (`jobs.rs:172-183`).

Fixture bytes (verified against the anchors above; copy verbatim into the loop-lore test):

```text
event: job_progress
id: 17
data: {"seq":17,"event":"job_progress","id":"job_01JQH8Z5T4V2W3X6Y7A9B0C1D2","kind":"images","started_at_ms":1764900000000,"interruptible":true,"cancelled":false,"step":2,"total_steps":4,"pct":50.0}

event: job_result
id: 18
data: {"seq":18,"event":"job_result","id":"job_01JQH8Z5T4V2W3X6Y7A9B0C1D2","kind":"images","started_at_ms":1764900000000,"interruptible":true,"cancelled":false,"artifact_id":"2222222222222222222222222222222222222222222222222222222222222222","sha256":"1111111111111111111111111111111111111111111111111111111111111111","size_bytes":4096,"artifact_name":"final_00.png","artifact_kind":"image","artifact_index":0,"artifact_primary":true}

event: job_stage_started
id: 19
data: {"seq":19,"event":"job_stage_started","id":"job_01JQH8Z5T4V2W3X6Y7A9B0C1D2","detail":"forward-compatible unknown name"}

event: events_dropped
data: {"event":"events_dropped","skipped":7}

```

Resume framing for the same connection: request `GET /v1/events?since=16` (or `Last-Event-ID: 16`), replay seq 17 then 18 from the retained window, then the live seq 19 frame; a live repeat of seq 18 is filtered by `replayed_through` (`jobs.rs:160-183`). The parser sees each `id:` in order through `onEventId` (`result-ingest.ts:318-319,488`); honkbox-side dedupe lives in the replay/live filter, not in the parser.

## Change

- Keep the fixture above in this ticket as the wire-truth spec; no new fixture file, route, or DTO is added in honkbox.
- Hand the fixture and the assertions below to loop-lore, where `src/integrations/honkbox/result-ingest.test.ts` executes them against `parseHonkboxJobEvent`, `parseSseEnvelope`, and `ingestHonkboxJobResult`. This repo neither edits nor tests loop-lore code.
- If an assertion fails, the fix belongs in loop-lore (a separate consumer ticket) unless the fixture disagrees with honkbox's emitted bytes, in which case correct this fixture with a code anchor.

## Acceptance criteria

- [ ] The fixture pins the four frame kinds plus one unknown event name and the resume/id sequence with current code anchors; `events_dropped` has no `id:` line and no invented field.
- [ ] `parseHonkboxJobEvent` returns an event for the unknown name without throwing and preserves `artifactId`, `sha256`, `sizeBytes`, and the `artifactName`/`artifactKind`/`artifactIndex`/`artifactPrimary` refs from the `job_result` payload (`result-ingest.ts:187-224`).
- [ ] `parseSseEnvelope` returns the last `id:` line of a frame (`result-ingest.ts:237-252`) and `ingestHonkboxJobResult` forwards ids to `onEventId` in `17,18,19` order (`result-ingest.ts:311-319,479-492`), which is the cursor a reconnect sends back as `?since=`/`Last-Event-ID` (`jobs.rs:143-171`).
- [ ] A repeated `seq` in the replay/live overlap yields no second artifact candidate: honkbox filters `seq <= replayed_through` (`jobs.rs:172-183`); the parser itself has no seq cache, so a consumer-side gap is filed in loop-lore rather than "fixed" by changing the honkbox wire.
- [ ] The `events_dropped` frame yields no artifact candidate and drives the snapshot reconcile path (`result-ingest.ts:489-492,526-531`), never a successful ingest from the gap frame alone.
- [ ] No honkbox endpoint, event type, DTO field, replay-window/retention rule, or `crates/` code is changed; the assertions execute in loop-lore.

## Dedupe (verified 2026-12-05)

- `FEAT-artifact-delivery-and-job-result-events.md` freezes the frame shapes and live smoke; `TASK-job-result-artifact-selection-metadata.md` ships additive artifact metadata; `TASK-realtime-envelope-contract.md` covers SSE/WS DTO parity; `TASK-loop-lore-provider-smoke.md` is a one-run live chat/image smoke. None owns a parser fixture or schema-evolution assertions.
- loop-lore `TASK-honkbox-job-frame-artifact-metadata-and-jobs-replay.md` owns multiframe selection/reconcile work; `TASK-sse-resume-cursor-for-honkbox-events.md` owns client cursor/reconnect implementation. Neither pins the honkbox-shaped fixture or the unknown-event/dropped-frame/artifact-ref parser assertions.
- The eight tickets on `feat-honkbox-gap-tickets-consolidated-2026-12-05` are error envelopes, audio translations, federation auth/capacity, legacy completions, OpenAI compat, shim boundary, and runtime-fact audit — no job-event fixture.

## Non-goals

- No wire change, no new event name or field, no replay-window/retention change, no code under `crates/`.
- No consumer code in this repo: the test and any parser fix live in loop-lore.
- No capability, catalog, auth/scope, metrics, secret-flow, outbound-policy, release, or admin-bridge work; the proposal's research-only and needs-decision areas stay unfiled.