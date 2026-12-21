# EPIC: 3D capture and splat viewing

Status: in progress
Priority: P2
Owner: unassigned
Research: `.tmp/research/splat-generation-rendering-idol-vkgs-2026-11-20.md`,
`.tmp/research/loop-lore-godot-actionables.md`

## Scope

Viewer-first: serve a pre-trained Gaussian-splat scene from job artifacts in
the web UI. Training (nerfstudio/gsplat) is explicitly deferred and needs a
separate long-running GPU reservation class.

## Tickets

- `TASK-splat-viewer-spike.md` — in progress: WebGL viewer, no training (first slice).
- `TASK-splat-render-vkgs-probe.md` — in progress: prebuilt vkgs headless render +
  capability probe (P2, in progress: real binary unverified).
- `TASK-splat-turntable-job.md` — sequencefile-driven turntable job (P2,
  in progress: server job kind/route not wired).
- `FEAT-image-to-3d-idol-spike.md` — in progress: image-to-3DGS fixture spike (P2, license decision open).
- `FEAT-3d-training-jobs.md` — postponed pending validated demand.

## Acceptance

A viewer spike loads a local pre-trained scene with orbit/zoom, records viewer
license and scene format (PLY/SPZ), and makes no byte-equality claim.

## Verification

Browser check against a static fixture; `bun run typecheck`; no GPU training in v1.

## Non-goals

Byte-identical cross-backend rendering; auto-starting training alongside chat/image.

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 3 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
