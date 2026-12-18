# TASK: Caption/alt-text output for generated images

Status: in-progress
Priority: P2
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: an image-ops-style caption operation can describe an image through
the existing VLM route, writes a bounded `description` into the job bundle and
is exposed as an additive status/bundle field for consumers to store as
accessible alt text.
Verification: `bun run test:server`, `bun run codegen:check`, `bun run lint:rs`.
Links: `.tmp/research/content-experience-gaps-2026-11-20.md` §2 G4,
`TASK-recognition-vlm-ocr-profile.md`, `FEAT-ocr-ingest.md`.
Resources: per-test temp dir; no fixed port.

## Change

- Reuse the VLM/ocr seam; no new captioner dependency or model download.
- Keep caption generation separate from image tagging so either can run alone,
  but allow one model load when both are requested.
- Add the sidecar field without changing existing bundle consumers.

## Non-goals

Perceptual hashing, consumer asset DB schema, model-assisted caption training.

## Outcome

- Still unmet: the captioner is the offline stub only - no VLM-backed implementation exists behind the `Captioner` seam (read-verified 2026-12-18: the handler instantiates `StubCaptioner` at `crates/server/src/routes/image_caption.rs:85`), so "describe an image through the existing VLM route" is not satisfied by a real model. `caption.json` is a standalone sidecar in the job dir, not a field of the generation bundle record/status DTO (the `description` field lives only in `ImageCaptionResponse`, `crates/api-types/src/api/images.rs:689-704`; `crates/server/src/jobs.rs` has no description field). CORRECTED 2026-12-18: the route path IS in the `metrics.rs` route table (`/v1/images/caption`, `crates/server/src/metrics.rs:110`), so route-label attribution is not open anymore — the open remainder is the VLM-backed model path and the bundle/status field projection (the latter spans api-types DTO + gen regen, out of this lane).

written, UNVERIFIED (no build/test by operator order).

- Added `crates/server/src/caption_sidecar.rs` (`Captioner` trait, offline `StubCaptioner`, `bound_description` capping at 512 chars, atomic `write_caption_sidecar`, additive `read_caption_sidecar`) and declared it in `crates/server/src/main.rs`.
- Added `crates/server/tests/caption_alt_text.rs` covering atomic sidecar write/read, truncation bounds, and empty-input rejections.
- Finalization commands: `cargo test --locked -p honkbox-server --test caption_alt_text`, `bun run test:server`, `bun run codegen:check`, `bun run lint:rs`.
- Wired end-to-end HTTP `POST /v1/images/caption` (`ImageCaptionRequest` / `ImageCaptionResponse` in `crates/api-types/src/api/images.rs`, handler in `crates/server/src/routes/image_caption.rs`, OpenAPI registration in `crates/server/src/routes/openapi.rs`, Salvo mount in `crates/server/src/salvo_routes/generation.rs`, and `TestServer` HTTP contract test in `crates/server/tests/caption_alt_text.rs`).
- Known risks: uncompiled/unrun under no-cargo operator order; TS codegen (`packages/web-ui/src/gen/`) owed at finalization.

## Read-verified 2026-12-18 (no gates run)

- HTTP seam present on branch `fix/verify-grid-replay-2026-12-18`: handler `crates/server/src/routes/image_caption.rs` (`StubCaptioner` at :85), OpenAPI registration (`crates/server/src/routes/openapi.rs:103, 360-361`), Salvo mount (`crates/server/src/salvo_routes/generation.rs:35`), metrics route label (`crates/server/src/metrics.rs:110`).
- Sidecar module present: `crates/server/src/caption_sidecar.rs`; integration test file `crates/server/tests/caption_alt_text.rs` present.
- Still absent on branch: any VLM-backed `Captioner` impl and any bundle-record/status DTO field carrying the caption (open remainder, requires DTO + gen regen).

Box status: ticket has no checkbox list; Status stays `in-progress` (VLM path + bundle-field projection unmet).

Owed gates (exact commands):

    cargo test --locked -p honkbox-server --test caption_alt_text
    cargo clippy --locked -p honkbox-server --all-targets -- -D warnings
    bun run codegen:check