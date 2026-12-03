# TASK: Probe panel residual gaps

Status: done
Priority: P2
Epic: none
Owner: unassigned
Acceptance: the Probe panel's Cancel button is enabled exactly while a
request is in flight (the startup document fetch included) and disabled when
nothing runs, and the dead `cancel.disabled = true` init is gone from
`packages/web-ui/src/probe.ts`; the DOM double's fetch rejects with an
`AbortError` when its signal aborts, asserted on the double itself; the
transport double's fetch rejects with an `AbortError` when its signal
aborts, asserted on the double itself; the panel's `<pre>` evidence equals
exactly `formatEvidence({method, path, requestBody, status, contentType,
body, bodyBytes}).join("\n")` for the canned 200 JSON answer, with no
client-side sentence in front of it; a `change` event without an `input`
event updates the standing note and stores the value under
`honkbox.probe.timeoutSeconds`; the FEAT ticket states the real Cancel
contract instead of claiming the button "starts disabled" is pinned, its
`PROBE_TIMEOUT_MS` mention is annotated as the constant's name at that
time, its `Links:` line no longer presents the gitignored design note as a
repo artifact, and its `Status:` field is exactly `done` with the date and
the owner in the body; no ticket text cites a removed branch name or SHA.
Verification: `bun test --isolate packages/web-ui`, `bun run typecheck`,
`bun run lint`, `bun run lint:padding`, `bun run format`, `bun run size`,
`bunx markdownlint-cli2 .plan/tickets/TASK-probe-panel-residual-gaps.md
.plan/tickets/FEAT-frontend-probe-panel.md`, `giwt plan check-links`,
`bun scripts/check-plan-doc-refs.ts`.
Links: `packages/web-ui/src/probe.ts`, `packages/web-ui/src/probe-core.ts`,
`packages/web-ui/src/probe-dom.test.ts`, `packages/web-ui/src/probe.test.ts`,
`.plan/tickets/FEAT-frontend-probe-panel.md`.
Resources: none

## Change

- `packages/web-ui/src/probe.ts` - the dead `cancel.disabled = true` init is
  gone: `run()` alone owns the button (enabled at `probe.ts:115` while a
  request runs, disabled at `probe.ts:123` when none runs), and a one-line
  comment says so. No other line of the panel changed.
- `packages/web-ui/src/probe-dom.test.ts` - the abort-rejecting fake fetch is
  extracted into `abortingFetch()` and pinned on its own; the double answers
  a probe route with a canned 200 JSON answer, so the `<pre>` evidence block
  is exercised end to end; three tests are new (the double rejects with an
  `AbortError`; the evidence text is exactly `formatEvidence(...)`; a
  `change` without an `input` updates the note and stores the value), and
  the Cancel assertions spell out the contract.
- `packages/web-ui/src/probe.test.ts` - the abort-rejecting fake fetch is
  extracted into `abortingFetch()` and pinned on its own.
- `.plan/tickets/FEAT-frontend-probe-panel.md` - the round-7 note states the
  real Cancel contract (and that the dead init was removed), the
  `PROBE_TIMEOUT_MS` mention is annotated as the constant's name at that
  time, the `Links:` line no longer presents the gitignored design note as a
  repo artifact, and `Status:` is exactly `done` with the date and the owner
  in the body.

## Non-goals

- No panel behaviour beyond the dead init removal: no text, no deadline, no
  storage key, no button order.
- No server change, no new dependency, no generated-file edit.
- The FEAT ticket's history is annotated, not rewritten.

## Verification Notes

- **[FACT]** implemented 2026-12-03 on `feat/probe-panel-residual-gaps`, not
  yet finalized into master.
- **[FACT]** the Cancel contract was asserted in both halves before this
  ticket (disabled when nothing runs, enabled while the startup document
  fetch is in flight), so the existing assertions were made explicit
  instead of duplicated.
- **[FACT]** gates green on 2026-12-03: `bun test --isolate packages/web-ui`
  (72 pass, 0 fail), `bun run typecheck`, `bun run lint`, `bun run
  lint:padding`, `bun run format`, `bun run size` (no probe file over
  budget), `bunx markdownlint-cli2 .plan/tickets/TASK-probe-panel-residual-gaps.md
  .plan/tickets/FEAT-frontend-probe-panel.md` (0 issues), `giwt plan
  check-links` (no dangling link). Effective lines: `probe.ts` 237,
  `probe-core.ts` 145, `probe-doc.ts` 155, `probe-http.ts` 71 (budget 250).
- **[FACT]** every new assertion has teeth: on a scratch copy of the panel
  sources (a gitignored scratch dir, never the tracked files; deleted
  afterwards) each mutation turns the suite RED - the DOM
  double never settles, the transport double never settles, a client sentence
  prepended to `output.textContent`, `showDeadline()` removed from the
  change handler, `cancel.disabled = false` removed from `run()`, and
  `cancel.disabled = true` removed from `run()`'s `finally`.
- **[FACT]** `bun run audit:plan-refs` is not a script of this base; the gate
  is `bun scripts/check-plan-doc-refs.ts`. It fails at base with 23
  pre-existing dangling references to gitignored generated artifacts (the
  epics index, the ticket index, the code map, the feature matrix and the
  interconnect document); the same 23 remain after this ticket, which adds
  no new dangling reference.
- **[UNKNOWN]** the panel was not driven in a real browser here; the DOM
  double is the only harness, so the browser's own event order (an `input`
  before a `change`) was not observed here.
