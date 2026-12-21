# EPIC: Voice identity (consent-gated)

Status: in progress
Child evidence (2026-12-19): 3 child tickets - 3 in progress.
Priority: P2
Owner: unassigned
Research: `.tmp/research/model-identity-license-download-2026-11-25.md`,
`.tmp/research/media-audio-normalization-and-cleanup-2026-11-24.md`

## Scope

Speaker diarization and voice cloning are external adapter jobs only. No voice
cloning route may exist before a recorded consent/license policy; diarization
annotations go into transcript sidecars, not OpenAI-compatible DTO fields.
Keep `onnxruntime` and Python out of the Rust workspace.

## Tickets

- `TASK-diarization-spike.md` — in progress: local sherpa-onnx fixture + speaker/time JSON
  (P2; depends on `FEAT-streaming-stt.md`).
- `TASK-voice-clone-policy.md` — in progress: consent/license policy + named error (P3).

## Acceptance

A reference voice without consent is rejected with a named error; diarization
output is local, versioned, and replayable from the job bundle.

## Verification

`bun run test:server`, `bun run lint:rs`, `bun run deny`; local audio fixtures
and locally supplied adapter models only, no CI downloads.

## Non-goals

Impersonation, cloud voice services, speaker identity database, voice cloning
from arbitrary URLs/STT input, and realtime WebSocket parity.

## Verified (ompwave-d epic-rows, 2026-12-20 — base master f138a773dab54b47065c571e2f35a2e1df316bb0)

- docs reconciliation from ticket-header reads; no gates run.
- 2 child rows/lines updated to state each named ticket's actual `Status:` header (e.g. `— done:`, `— in progress:`, `— blocked:`, `— not started:`); row text otherwise verbatim.
- Every status taken from the ticket file's `Status:` header read in this worktree (`.plan/tickets/`); no ticket file, epic Status line, box, or priority was changed.
- No index regeneration (`plan:index`/`giwt sync`/`git issue` not run); generated `.plan` artifacts untouched.
