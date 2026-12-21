# EPIC: Vector and material assets

Status: in progress
Child evidence (2026-12-19): 6 child tickets - 2 done, 4 in progress.
Priority: P2
Owner: unassigned
Research: `.tmp/research/texture-creation-workflows.md`,
`.tmp/research/shaders-materials-uiux-asset-pipeline-2026-11-20.md`

## Scope

Validate SVG and PBR texture-map artifacts, probe operator-installed material
tools, and keep generators external until a spike proves value. Substance
`.sbs`/`.sbsar` stays an operator-licensed external process, never a Rust parser.

## Tickets

- `TASK-svg-artifact-validation.md` — done: safe SVG validation + `resvg` preview (P2).
- `TASK-svg-generator-spike.md` — in progress: external vector generator spike (P3).
- `TASK-material-map-validation.md` — done: PBR map set + dimensions + hashes (P2).
- `TASK-material-tool-capability-probe.md` — in progress: Material Maker / sbsrender probe (P2).
- `TASK-material-generator-spike.md` — in progress: local PBR generation spike (P3).

## Acceptance

SVG has no scripts/external refs before rasterization; PBR sets are complete
and versioned; missing licensed tools yield named 501s, not silent fallbacks.

## Verification

`bun run test:server`, `bun run lint:rs`, `bun run deny`; local fixtures only.

## Non-goals

Embedding Substance/Python/GEGL in Rust, bundling third-party material weights,
and generating SVG natively in the server.

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 5 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
