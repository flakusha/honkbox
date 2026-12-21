# EPIC: Media timeline interchange

Status: in progress
Child evidence (2026-12-19): 2 child tickets - 1 done, 1 in progress.
Priority: P2
Owner: unassigned
Research: `.tmp/research/media-video-normalization-and-repair-2026-11-24.md`,
`.tmp/research/media-audio-normalization-and-cleanup-2026-11-24.md`

## Scope

honkbox emits deterministic editorial *interchange* metadata for generated
media; it does not become an NLE. Job bundles remain the source of truth, with
a relative-path OTIO sidecar describing clip order, frame rate, and duration.
Headless rendering stays an external operator-chosen process.

## Tickets

- `TASK-otio-sidecar.md` — in progress: deterministic `timeline.otio` in frame bundles (P2).
- `TASK-external-edit-process-spike.md` — done: one FFmpeg concat render via the
  process supervisor (P3).

## Acceptance

Sidecar JSON is byte-stable for identical bundles, uses only relative paths,
and contains no wall-clock metadata. No GPL/LGPL code is linked into Rust.

## Verification

`bun run test:server`, `cargo test --locked -p honkbox-server`, `bun run deny`;
external FFmpeg fixture only with recorded binary version and exact args.

## Non-goals

Timeline UI, track model in the DTOs, embedding MLT/FFmpeg as crates, and any
render job class until the spike is green (FEAT-timeline-render-job, ticket not yet filed, remains
research-only).

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 2 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
