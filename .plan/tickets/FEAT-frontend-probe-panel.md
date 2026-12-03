# FEAT: Generic Probe panel for backend route validation

Status: done
Priority: P0
Epic: none
Owner: unassigned
Acceptance: a Probe tab in `packages/web-ui` lists every route the running
server documents in `GET /v1/openapi.json` (one row per `METHOD path`, paths
verbatim including `{param}` segments), shows the selected route's documented
required body field names, and submits the chosen body as `application/json`
while printing the request line, the request body byte count, the response
status, the response content type and the response body as the server sent it
(JSON pretty-printed on success, raw on 4xx/5xx, content type plus byte count
for binary). A picked image is inserted as a `data:` URI under the
route's documented image field so the image routes are reachable, streaming
routes (SSE by content type or by a documented SSE response) are marked as
not probeable via `fetch`, a JSON-or-SSE route that accepts `{"stream": true}`
is flagged as ending in the deadline instead of a result (in the route list
as well as in the selected-route hint), and the websocket
route is named in the panel note. A failed document fetch is reported with its
status instead of a hard-coded route list. No probe request can hang the
panel: the document fetch and every probe request run under a bounded
deadline, and a timeout is reported honestly as "aborted after N s — the
client stopped waiting; the server may still be working, and a stream never
ends". The deadline is operator-configurable: a "timeout (s)" number input
next to the Send button, default 5 minutes (300 s), clamped to 5 s ... 3600 s,
kept in `localStorage` under `honkbox.probe.timeoutSeconds`. One knob covers
both the document fetch and every probe request, and the standing note names
the deadline in force rather than a fixed number, states the clamp when the
operator's value is outside the allowed range ("requests are aborted after
3600 s (99999 s requested — clamped)") and says that the wait can be
stopped. A value that was only rounded is no clamp and is not announced as
one. A running request can be cancelled: a "Cancel" button stops the
wait, aborts the request underneath, and the panel says "GET /v1/capabilities
cancelled by the operator" without guessing a cause. While a request runs,
Send and "Refresh routes" are disabled and Cancel is enabled; Cancel is
disabled when nothing runs. One duration format names every deadline in the
panel ("300 s", "30 s", "0.04 s").
Verification: `bun test --isolate packages/web-ui`,
`bun run typecheck`, `bun run lint`, `bun run lint:padding`, `bun run format`,
`bun run size`.
Links: `crates/server/src/routes/health.rs` (`GET /v1/openapi.json`),
`crates/server/src/routes/openapi.rs` (utoipa document),
`crates/server/src/salvo_app.rs` (router layout),
`packages/web-ui/src/gen/openapi.json` (generated document shape). The panel's
design note ("Frontend playground for backend feature validation - design",
2026-12-01) was a local scratch document and was never committed, so it is
not a repo artifact.
Resources: none (browser-only surface; no server state, no ports, no
databases).

## Change

- `packages/web-ui/src/probe-core.ts` - the pure leaf: the shared values
  (`DEFAULT_PROBE_TIMEOUT_MS`, `MIN_TIMEOUT_SECONDS`, `MAX_TIMEOUT_SECONDS`,
  `parseTimeoutMs`, `formatDuration`, `isBinaryContentType`), the operator
  range (`clampSeconds`), the honest failure texts (`timeoutMessage`,
  `docTimeoutMessage`, `deadlineNoteText`,
  `cancelledMessage`, `failureText`), the error classes the transport raises
  (`ProbeTimeoutError`, `ProbeCancelledError`), the response evidence
  (`prettyBody`, `byteLength`, `formatEvidence`), the `data:` URI conversion
  (`fileToDataUri`, `insertDataUri`, `insertAt`) and the panel-level note. It
  imports nothing.
- `packages/web-ui/src/probe-doc.ts` - reading the served document: route
  extraction, required-field extraction through `components.schemas` (any
  documented request content type), the documented body prose, the
  probeability and stream notes, the documented image field and the
  document parse. It depends on `probe-core.ts` only.
- `packages/web-ui/src/probe-http.ts` - the transport: bounded fetches
  (`probeRequest`, `fetchDocument`), each optionally bounded by an external
  `AbortSignal` (the operator's Cancel). It depends on `probe-core.ts` only.
- `packages/web-ui/src/probe.ts` - the panel: fetches the document at runtime,
  renders the route list, the request body textarea, the file picker, the
  operator deadline input (`honkbox.probe.timeoutSeconds`), the Cancel button
  and the response evidence block. One request runs at a time: the panel owns
  its `AbortController`.
- `packages/web-ui/src/probe.test.ts` - colocated `bun:test` coverage of the
  pure helpers and of the transport (deadline, cancellation).
- `packages/web-ui/src/probe-dom.test.ts` - the DOM double: the panel is
  mounted, the operator's deadline knob is read and the Cancel button is
  clicked, so the knob reaching both request paths and the cancellation are
  covered end to end.
- `packages/web-ui/src/main.ts` - the Probe tab button and its
  `show("probe", mountProbe)` entry.

## Non-goals

- Bearer-token injection (the browser sends no `Authorization` header; on a
  bearer-mode server every route answers `401`).
- SSE (`GET /v1/events`) and websocket (`/v1/chat/websocket`) transports.
- Schema-driven form generation, binary previews, `httpJson` semantics
  changes, server changes, new dependencies.

## Verification Notes

- Completed 2026-12-02 by fe-impl.
- **[FACT]** the served document is the utoipa document
  (`crates/server/src/routes/health.rs` serves `ApiDoc::openapi()` at
  `GET /v1/openapi.json`), shaped as OpenAPI 3.1 with `paths` -> per-path
  `post`/`get` -> `requestBody`/`parameters` and `components.schemas` ->
  `required[]`; the same shape is visible in the generated
  `packages/web-ui/src/gen/openapi.json`.
- **[FACT]** `crates/server/src/salvo_app.rs` mounts the openapi route inside
  the API router, which carries the metrics/compression/bearer-auth hoops; the
  UI fallback branch is outside them. The hop only rejects in bearer mode, so
  the document is reachable in the default auth mode and answers `401` on a
  bearer-mode server.
- **[FACT]** the served utoipa document does not list the websocket route (it
  is salvo-only), so the websocket marker is a panel-level note rather than a
  document row; `GET /v1/events` is documented and is marked per row.
- **[UNKNOWN]** the served document's exact path count - needs one running
  server (`curl /v1/openapi.json | jq '.paths | keys | length'`).
- **Fix note (2026-12-01, follow-up commit)**: an adversarial review found
  that `POST /v1/chat/stream` was offered as probeable and could hang the
  panel forever - utoipa documents that route with a response description
  only, so the content-type signal missed it. The probe request now runs
  under a 30 s deadline (`PROBE_TIMEOUT_MS` - the constant's name at that
  time, renamed to `DEFAULT_PROBE_TIMEOUT_MS` later - plus `probeRequest`),
  a timeout is reported as "aborted after 30 s - the client stopped waiting;
  the server may still be working, and a stream never ends", and a documented
  SSE response description also marks a route as not probeable. A multipart
  body is no longer reported as "no required fields": the panel reads the
  required names from any documented request content schema and otherwise
  shows the documented body description.
- **Fix note (2026-12-02, follow-up commit)**: a second adversarial review
  found four remaining problems, all fixed here. (1) The panel never said
  that requests are bounded: the deadline now appears in the panel itself and
  the timeout text no longer guesses a cause. (2) The document fetch was
  unbounded - a hung document left the panel on "loading…"; it now runs under
  the same deadline and reports the abort. (3) `POST /v1/chat/completions`
  answers JSON or SSE: the panel now flags it, because `{"stream": true}`
  reaches the deadline instead of a result. (4) The file picker claimed "this
  route documents no image field" for routes whose body is documented as
  prose (a multipart upload); the note now quotes that prose. The served
  document types a multipart body as `text/plain`, so the test fixture was
  corrected to the served shape.
- **[FACT]** `chat.ts` has a file→data-URI reader (`FileReader`, ≈271-286) but it
  is a local closure inside `mountChat`, is not exported, and reads through
  `FileReader` - not testable outside a browser. The probe therefore keeps
  its own `fileToDataUri` (`Blob.arrayBuffer` + `btoa`) in `probe-core.ts`,
  which `bun test` exercises directly; `chat.ts` is untouched.
- **Fix note (2026-12-02, third commit)**: a third adversarial review found
  four remaining problems, all fixed here. (1) The document-reading helpers
  had pushed `probe-core.ts` to the budget edge, so the module was split:
  `probe-core.ts` is now the pure leaf (shared values, failure texts,
  evidence, `data:` URI conversion), `probe-doc.ts` reads the served document,
  `probe-http.ts` is the transport. The dependency points one way only:
  `probe-core.ts` imports nothing. (The split is required, not cosmetic:
  merged, the two modules measure 251 effective lines - one over the
  budget.) (2) The deadline had no single format -
  the timeout text said "30s" while the panel said "30 s"; `formatDuration`
  now names every deadline in the panel ("30 s", "5 s", "0.04 s"). (3) A
  route that answers with a stream when asked (`{"stream": true}`) was
  flagged only in the selected-route hint, so it looked like an ordinary
  probeable route in the list; the route row now carries the short
  "SSE with stream:true" marker too. (4) `fetchDocument` had no test, so a
  removed deadline would not have failed anything; it now has one (a fetch
  that never settles must end in `ProbeTimeoutError`).
- **Fix note (2026-12-02, fifth commit)**: the fixed 30 s deadline was too
  strict for a weak or busy local box - even a streamed answer may not arrive
  within 30 s. The deadline is now operator-configurable: a "timeout (s)"
  number input next to the Send button, default 5 minutes (300 s), clamped to
  5 s ... 3600 s, kept in `localStorage` under `honkbox.probe.timeoutSeconds`
  (read on mount, junk falls back to the default). One knob covers both the
  OpenAPI document fetch and every probe request. The standing note names the
  deadline in force instead of a fixed number, the timeout text uses the
  effective deadline, and `streamHint` takes the caller deadline instead of
  hard-coding one. The pure helper `parseTimeoutMs` reads the operator
  seconds and returns milliseconds; the constant was renamed
  `PROBE_TIMEOUT_MS` -> `DEFAULT_PROBE_TIMEOUT_MS`.
- **[FACT]** gates green on 2026-12-02: `bun test --isolate packages/web-ui`
  (48 pass), `bun run typecheck`, `bun run lint`, `bun run lint:padding`,
  `bun run format`, `bun run size` (no probe file over budget);
  effective lines: `probe.ts` 194, `probe-core.ts` 97, `probe-doc.ts` 155,
  `probe-http.ts` 60 (budget 250).
- **[FACT]** gates green again after the fifth commit: `bun test --isolate
  packages/web-ui` (52 pass), `bun run typecheck`, `bun run lint`,
  `bun run lint:padding`, `bun run format`, `bun run size` (no probe file over
  budget), `bunx markdownlint-cli2 .plan/tickets/FEAT-frontend-probe-panel.md`,
  `giwt plan check-links`; effective lines: `probe.ts` 221,
  `probe-core.ts` 111, `probe-doc.ts` 155, `probe-http.ts` 60 (budget 250).
- **Fix note (2026-12-02, sixth commit)**: a fourth adversarial review found
  three remaining problems, all fixed here. (1) The operator could not stop a
  running request: the panel now owns the request's `AbortController` and a
  "Cancel" button aborts it; the panel says "GET /v1/capabilities cancelled by
  the operator" and never guesses a cause. Send and "Refresh routes" are
  disabled while a request runs, Cancel is enabled only then. (2) The
  standing note hid the clamp: it now states it ("requests are aborted after
  3600 s (99999 s requested — clamped)") and says that the wait can be
  stopped. (3) Nothing proved that the operator's knob reaches the requests:
  a DOM-double test mounts the panel and asserts that the deadline in the
  knob is the one both request paths run under — dropping the knob at either
  call site fails the test.
- **[FACT]** gates green on 2026-12-02 after the sixth commit: `bun test
  --isolate packages/web-ui` (60 pass), `bun run typecheck`, `bun run lint`,
  `bun run lint:padding`, `bun run format`, `bun run size` (no probe file over
  budget), `bunx markdownlint-cli2 .plan/tickets/FEAT-frontend-probe-panel.md`,
  `giwt plan check-links`; effective lines: `probe.ts` 238,
  `probe-core.ts` 142, `probe-doc.ts` 155, `probe-http.ts` 71 (budget 250).
- **Fix note (2026-12-02, seventh commit)**: a fifth adversarial review
  found one real defect and three fidelity gaps. (1) The clamp was announced
  when the clamp did not bite: the predicate compared the requested
  milliseconds with the rounded deadline, so a fractional value ("12.3456")
  was reported as "clamped" although it was only rounded. The predicate now
  compares the requested seconds with the clamped seconds, so "clamped" is
  announced only when the range changed the value. (2) The DOM double never
  rejected on abort, so the cancel-vs-abort-error race was never exercised:
  the fake fetch now rejects with an AbortError when the signal aborts, and
  the panel must still name the cancellation. (3) The external signal was
  proven only for the probe call site: the document fetch has to take it too,
  so a Cancel during startup must end in "openapi document fetch cancelled by
  the operator". (4) Four panel behaviours were unproven and are now pinned:
  the Cancel button is enabled exactly while a request is in flight (the
  startup document fetch included) and disabled when nothing runs,
  "Refresh routes" is disabled while a request runs and enabled again
  afterwards, the committed timeout is stored as typed under
  `honkbox.probe.timeoutSeconds`, the standing note follows the input live,
  and the deadline is read from the input, not from the stored value. (The
  panel's initial `cancel.disabled = true` line was dead code - `run()`
  overwrote it in the same mount call - and was removed on 2026-12-03; see
  `TASK-probe-panel-residual-gaps.md`.)
- **[FACT]** gates green on 2026-12-02 after the seventh commit: `bun test
  --isolate packages/web-ui` (65 pass), `bun run typecheck`, `bun run lint`,
  `bun run lint:padding`, `bun run format`, `bun run size` (no probe file over
  budget), `bunx markdownlint-cli2 .plan/tickets/FEAT-frontend-probe-panel.md`,
  `giwt plan check-links`; effective lines: `probe.ts` 238,
  `probe-core.ts` 145, `probe-doc.ts` 155, `probe-http.ts` 71 (budget 250).
- **[FACT]** 2026-12-03: the residual gaps of an adversarial review were
  closed (the dead `cancel.disabled = true` init removed; the cancel and the
  evidence contracts pinned by tests); see `TASK-probe-panel-residual-gaps.md`.
  Gates green: `bun test --isolate packages/web-ui` (72 pass), `bun run
  typecheck`, `bun run lint`, `bun run lint:padding`, `bun run format`,
  `bun run size`; effective lines: `probe.ts` 237, `probe-core.ts` 145,
  `probe-doc.ts` 155, `probe-http.ts` 71 (budget 250).
