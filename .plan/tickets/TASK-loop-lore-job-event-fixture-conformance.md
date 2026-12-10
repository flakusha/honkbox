# TASK: loop-lore job-event fixture conformance

Status: in-progress
Priority: P2
Epic: epic-cross-app-integration
Owner: docs-contracts-lane
Acceptance: one honkbox-owned fixture pins the exact SSE bytes for `job_progress`, `job_result`, `events_dropped`, a `?since=`-resumed `id:` sequence, and one unknown event name; the loop-lore handoff test asserts the shipped `src/integrations/honkbox/result-ingest.ts` parser tolerates unknown events, keeps artifact refs, surfaces the last seq cursor, and takes the gap path on `events_dropped`. Doc/fixture only: no honkbox route, DTO field, event name, or `crates/` code changes.
Verification: honkbox side `bun run audit:plan-refs` and `bun run plan:index:check` (doc-only; no markdownlint dependency in this repo); loop-lore side (cross-repo handoff, not run in this repo) `bun test src/integrations/honkbox/result-ingest.test.ts` with the fixture copied verbatim, then `bun run check`. No `cargo` build, server smoke, GPU, or network in this ticket.
Links: `.tmp/research/next-research-areas-proposal-2026-12-05.md:11-16,98-106`; `.tmp/research/loop-lore-integration-gaps-for-honkbox-2026-12-05.md:34,84-86`; `crates/server/src/routes/jobs.rs:143-203,209-216,221-225`; `crates/api-types/src/api/jobs.rs:138-159,181-253`; loop-lore `src/integrations/honkbox/result-ingest.ts:187-224,226-252,311-319,479-531`.
Resources: the fenced fixture below, inline in this ticket; no model, GPU, port, DB, or download.

## Wire truth to pin

Honkbox emits one SSE frame per lifecycle event: `event:` mirrors the JSON `event` field and `id:` carries the monotonic `seq` (`jobs.rs:209-216`); `JobEvent` is a flat DTO with `seq` plus optional progress/artifact fields (`api-types/src/api/jobs.rs:171-185,206-238`). The gap frame has no `id:` line and carries only `skipped` (`jobs.rs:221-225`; byte-exact assertion in `crates/server/src/routes/jobs/tests.rs:22-24`). An unparseable or stale `?since=`/`Last-Event-ID` cursor is live-only or collapses to one gap frame, never a 400 (`jobs.rs:143-203`). Replayed events are emitted before live ones, and the live stream filters `seq <= replayed_through`; a lagged subscriber gets `events_dropped` instead of silently skipped bytes (`jobs.rs:143-203`).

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

Resume framing for the same connection: request `GET /v1/events?since=16` (or `Last-Event-ID: 16`), replay seq 17 then 18 from the retained window, then the live seq 19 frame; a live repeat of seq 18 is filtered by `replayed_through` (`jobs.rs:143-203`). The parser sees each `id:` in order through `onEventId` (`result-ingest.ts:318-319,488`); honkbox-side dedupe lives in the replay/live filter, not in the parser.

## Change

- Keep the fixture above in this ticket as the wire-truth spec; no new fixture file, route, or DTO is added in honkbox.
- Hand the fixture and the assertions below to loop-lore, where `src/integrations/honkbox/result-ingest.test.ts` executes them against `parseHonkboxJobEvent`, `parseSseEnvelope`, and `ingestHonkboxJobResult`. This repo neither edits nor tests loop-lore code.
- If an assertion fails, the fix belongs in loop-lore (a separate consumer ticket) unless the fixture disagrees with honkbox's emitted bytes, in which case correct this fixture with a code anchor.

## Acceptance criteria

- [x] The fixture pins the four frame kinds plus one unknown event name and the resume/id sequence with current code anchors; `events_dropped` has no `id:` line and no invented field.
- [ ] `parseHonkboxJobEvent` returns an event for the unknown name without throwing and preserves `artifactId`, `sha256`, `sizeBytes`, and the `artifactName`/`artifactKind`/`artifactIndex`/`artifactPrimary` refs from the `job_result` payload (`result-ingest.ts:187-224`) — cross-repo (loop-lore), open here.
- [ ] `parseSseEnvelope` returns the last `id:` line of a frame (`result-ingest.ts:237-252`) and `ingestHonkboxJobResult` forwards ids to `onEventId` in `17,18,19` order (`result-ingest.ts:311-319,479-492`), which is the cursor a reconnect sends back as `?since=`/`Last-Event-ID` (`jobs.rs:143-203`) — cross-repo (loop-lore), open here.
- [x] A repeated `seq` in the replay/live overlap yields no second artifact candidate: honkbox filters `seq <= replayed_through` (`jobs.rs:143-203`); the parser itself has no seq cache, so a consumer-side gap is filed in loop-lore rather than "fixed" by changing the honkbox wire.
- [ ] The `events_dropped` frame yields no artifact candidate and drives the snapshot reconcile path (`result-ingest.ts:489-492,526-531`), never a successful ingest from the gap frame alone — cross-repo (loop-lore), open here.
- [x] No honkbox endpoint, event type, DTO field, replay-window/retention rule, or `crates/` code is changed; the assertions execute in loop-lore.

## Dedupe (verified 2026-12-05)

- `FEAT-artifact-delivery-and-job-result-events.md` freezes the frame shapes and live smoke; `TASK-job-result-artifact-selection-metadata.md` ships additive artifact metadata; `TASK-realtime-envelope-contract.md` covers SSE/WS DTO parity; `TASK-loop-lore-provider-smoke.md` is a one-run live chat/image smoke. None owns a parser fixture or schema-evolution assertions.
- loop-lore `TASK-honkbox-job-frame-artifact-metadata-and-jobs-replay.md` owns multiframe selection/reconcile work; `TASK-sse-resume-cursor-for-honkbox-events.md` owns client cursor/reconnect implementation. Neither pins the honkbox-shaped fixture or the unknown-event/dropped-frame/artifact-ref parser assertions.
- The eight tickets on `feat-honkbox-gap-tickets-consolidated-2026-12-05` are error envelopes, audio translations, federation auth/capacity, legacy completions, OpenAI compat, shim boundary, and runtime-fact audit — no job-event fixture.

## Non-goals

- No wire change, no new event name or field, no replay-window/retention change, no code under `crates/`.
- No consumer code in this repo: the test and any parser fix live in loop-lore.
- No capability, catalog, auth/scope, metrics, secret-flow, outbound-policy, release, or admin-bridge work; the proposal's research-only and needs-decision areas stay unfiled.


## Outcome (docs-contracts-lane, 2026-12-06, honkbox side)

Fixture verified against the emission code in `tree/docs-contracts-2026-12-06`
(base of this branch): the four frames' field order and values match the
`JobEvent` declaration order (`crates/api-types/src/api/jobs.rs:181-253`,
serde skips absent option fields), the envelope is
`event: <label>\nid: <seq>\ndata: <json>\n\n`
(`crates/server/src/routes/jobs.rs:209-216`), and the `events_dropped` frame
is byte-exact with `crates/server/src/routes/jobs/tests.rs:22-24`
(`event: events_dropped\ndata: {"event":"events_dropped","skipped":7}\n\n`,
no `id:` line, no invented field). Resume framing matches
`jobs.rs:143-203` (`?since=` wins over `Last-Event-ID`; unparseable cursor is
live-only, never 400; replay precedes live; live filters
`seq <= replayed_through`; lag > 256 events yields one gap frame). The
`job_stage_started` frame is the deliberate forward-compatible unknown-name
row: no such variant exists in `JobEventType` today
(`api/jobs.rs:138-159` declares exactly five labels, pinned by
`jobs/tests.rs:22-24`), which is the point of the parser-tolerance assertion.
No honkbox route, DTO, event name, or `crates/` code was changed — the only
committed change is this ticket file.

Handoff: the fenced fixture plus the parser assertions are ready for
loop-lore's `src/integrations/honkbox/result-ingest.test.ts`; that execution
is a cross-repo step and is UNVERIFIED here by design (this repo neither edits
nor tests loop-lore code). Acceptance boxes 2, 3, 5 stay open until the
loop-lore consumer ticket runs them.

Gates (honkbox side, as the ticket scopes):
- PASS `bun run audit:plan-refs` — 511 plan files, 1677 refs, all intra-repo
  plan references resolve (~0.2 s; pre-existing advisories unrelated).
- PASS `bun run plan:index:check` — 7 plan artifacts fresh, 33 epics / 474
  tickets (~0.2 s).
- SKIPPED loop-lore `bun test src/integrations/honkbox/result-ingest.test.ts`
  — different repository, out of lane.

Risks: if loop-lore's parser asserts unknown events carry a `detail` field as
REQUIRED, note honkbox makes no such promise (the DTO has no `detail` field
today; the fixture's `detail` is illustrative only).


## Honkbox-side anchor (2026-12-11)

Append-only note. Status stays `in-progress` and every unchecked box above
stays unchecked: this section records what honkbox has landed and what is
owed elsewhere; it closes nothing.


### Landed on honkbox master

- Wire types: `crates/api-types/src/api/jobs.rs:138-159` (`JobEventType`,
  exactly five labels: `job_registered`, `job_cancelled`, `job_finished`,
  `job_progress`, `job_result`) and `:181-253` (`JobEvent`, a flat DTO with
  `seq` plus optional progress/artifact fields; serde skips absent options,
  so declaration order is the wire order).
- Gap marker type: `crates/api-types/src/api/realtime.rs:32-51`
  (`DroppedFrameType::EventsDropped`, `EventsDropped { event, skipped }`).
- SSE emission: `crates/server/src/routes/jobs.rs:209-216`
  (`event: <label>\nid: <seq>\ndata: <json>\n\n`) and `:221-225`
  (`event: events_dropped\ndata: {"event":"events_dropped","skipped":N}\n\n`
  — no `id:` line, no other field).
- Cursor/replay: `crates/server/src/routes/jobs.rs:143-203` (`?since=` wins
  over `Last-Event-ID`; an unparseable cursor resumes live-only, never 400;
  replay precedes live; live filters `seq <= replayed_through`; retained
  window 256, so an older cursor or a lagged subscriber gets one gap frame).
- Byte-exact tests: `crates/server/src/routes/jobs/tests.rs:5-27` (every
  label; gap-frame bytes) and `crates/server/tests/realtime_envelopes.rs:153-179`
  (DTOs serialize byte-identical to the route frames).
- Conformance fixture: inline in this ticket, lines 18-34 (four frames plus
  the resume/id sequence) and line 36 (resume framing). There is no fixture
  file on the honkbox side by design (`## Change`: "no new fixture file").
- Named 403 (for the artifact-403 naming item):
  `crates/server/src/routes/middleware.rs:162-169` returns the OpenAI
  envelope with message `Missing required scope: <scope>` and code
  `insufficient_scope`; no key value is echoed.


### Handoff contract for loop-lore

- Endpoint: `GET /v1/events` (SSE). Resume with `?since=<last-seq>` or the
  `Last-Event-ID: <last-seq>` header; `?since=` wins when both are present.
- Frame shape: `event: <label>\nid: <seq>\ndata: <JobEvent JSON>\n\n`; the
  gap frame is `event: events_dropped\ndata: {"event":"events_dropped","skipped":N}\n\n`
  with no `id:` (so it contributes no cursor).
- Fixture path: copy this ticket's lines 18-34 verbatim into loop-lore
  `src/integrations/honkbox/result-ingest.test.ts`; expected id order is
  `17,18,19`, and the gap frame drives the reconcile path only.
- Run there: `bun test src/integrations/honkbox/result-ingest.test.ts`, then
  `bun run check`.


### Remains external (not honkbox work)

- Boxes 2, 3 and 5: loop-lore parser/fixture assertions (unknown event
  tolerated, artifact refs preserved, last `id:` surfaced as cursor, gap path
  on `events_dropped`).
- 403 naming: whether loop-lore maps the named `insufficient_scope` 403 to
  `HonkboxScopeError` (artifacts still throw a generic error today) is a
  loop-lore consumer decision; honkbox's envelope shape above is stable.
## Outcome note (r11-r12 lane, 2026-12-10, honkbox side)

Honkbox-side anchor published/refreshed at `.tmp/intercom/HONKBOX-SIDE-loop-lore-job-event-anchor-2026-12-10.md` (fixture bytes, emission anchors, and the loop-lore assertions to execute). No loop-lore repo edit, no honkbox route/DTO/code change, and acceptance boxes 2, 3, 5 stay unchecked until loop-lore runs them. Ticket Status stays in-progress.
