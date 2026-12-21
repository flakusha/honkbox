# EPIC: GIMP/Krita editor integration

Status: in progress
Priority: P1
Owner: unassigned
Research: `.tmp/research/media-image-intermediates-and-enhancement-2026-11-24.md`,
`.tmp/research/content-experience-gaps-2026-11-20.md`,
`.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md` (honkbox-owned DCC items;
consumer spine in `../loop-lore/.tmp/research/honkbox-dcc-additional-processing-2026-11-25.md`),
`.tmp/research/creative-provenance-fields-2026-11-25.md`,
`.tmp/research/api-provisioning-extended-fields-2026-11-25.md`.
Historical `ReviewedImageEdit-Clients.md` links in member tickets are superseded by the above.

## Scope

Editor plugins in GIMP/Krita send bounded commands to honkbox and insert
returned pixels or OpenRaster layers. honkbox provides high-performance ops as
jobs; it never embeds GTK/Qt/libgimp or automates the editor GUI.

## Tickets

- `TASK-image-ops-command-dto.md` — done: bounded op/input/output DTO (P1).
- `TASK-image-ops-job-route.md` — done: `POST /v1/image-ops` + events (P1).
- `TASK-cheap-ops-spike.md` — done: resize/crop/color/format batch ops (P1).
- `TASK-ora-output.md` — done: layered ORA result bundle (P2).
- `TASK-gimp-plugin-fixture.md` — in progress: GIMP 3 Python PDB client fixture (P2).
- `TASK-krita-plugin-fixture.md` — in progress: Krita pykrita client fixture (P2).
- `TASK-external-upscale-probe.md` — done: Real-ESRGAN/waifu2x external process (P2).
- `TASK-image-ops-idempotency-isolation.md` — done: image ops idempotency isolation wave-1 follow-up.

## Acceptance

Commands are idempotent, bounded, and cancelable; sidecars record command hash,
input/output hashes, tool version, and outcome; plugins never probe by trial.

## Verification

`bun run test:server`, `cargo test --locked -p honkbox-server`, `bun run codegen:check`;
small local PNG/ORA fixtures.

## Non-goals

Native `.xcf`/`.kra` parsing, linking LGPL libvips/GEGL, and GUI automation.

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 9 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
