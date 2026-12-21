# EPIC: Cross-app heavy-lifting contract

Status: in progress
Priority: P2
Owner: unassigned
Research: `.tmp/research/llama-swap-loop-lore-gaps-2026-11-22.md`,
`.tmp/research/loop-lore-godot-actionables.md`,
`.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md` (honkbox half; loop-lore half in
`../loop-lore/.tmp/research/honkbox-dcc-additional-processing-2026-11-25.md`), dormant loop-lore gap `TASK-honkbox-media-editing-offload` (deferred P3); MCP HOLD verdict `.tmp/research/mcp-pipeline-engine-2026-11-25.md` (evidence for the no-MCP non-goal; pipeline half only); own-vs-delegate boundary `.tmp/research/heavy-engine-honkbox-2026-11-25.md`

## Scope

honkbox remains the local compute side for `loop-lore`: OpenAI-compatible chat,
images, jobs/events, downloads, and deterministic bundles. loop-lore keeps UX,
provider routing, engine projects, and MCP calls. No MCP surface in honkbox.

## Tickets

- `TASK-loop-lore-provider-smoke.md` — done: one end-to-end provider/job smoke path.

Remaining open children (2026-12-10 R13 sweep): `TASK-loop-lore-job-event-fixture-conformance.md` (honkbox side done; boxes 2/3/5 are cross-repo loop-lore parser/fixture work — epic stays in-progress, not done, until loop-lore confirms).

## Acceptance

A loop-lore Custom provider pointed at honkbox completes one chat turn and one
image job with observable `/v1/jobs` + `/v1/events` state; no double GPU admission.
Closed-loop runs additionally require manifest-last publication on the honkbox side
and the loop-lore DevelopmentRun/version/approval spine; SSE remains a hint, never
publication proof.

## Verification

Run both apps locally; `curl /health`, `/v1/models`; inspect `/v1/jobs`, `/v1/events`,
`/metrics` with bounded `kind` labels.

## Non-goals

Adding MCP to honkbox; owning loop-lore's story/runtime state.

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 1 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
