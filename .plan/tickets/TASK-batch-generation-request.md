# TASK: Batch generation with contact sheet

Status: done
Priority: P2
Epic: epic-full-ai-cycle
Owner: batch-generation-nonllm
Acceptance: one generation request can request N seeds/frames under one job
record and lease; the bundle contains every result plus a bounded contact-sheet
artifact, and partial failure reports which variants failed.
Verification: PASS `cargo fmt --all -- --check`; PASS
`cargo test --locked -p honkbox-server --test images` (318 tests); PASS
`cargo test --locked -p honkbox-api-types` (29 tests); PASS
`bun run codegen:check`; PASS `bun run audit:gpu-slot`. Tests assert N results,
one job/bundle, 512x128 sheet cap and a named failed variant.
Links: `.tmp/research/content-experience-gaps-2026-11-20.md` §5 G14,
`.tmp/research/batch-grid-preset-contract-2026-11-26.md` §§2–4,
`FEAT-blender-job-route.md` (turntable strip precedent).
Resources: per-test temp dir; no fixed port.

## Change

- Extend the generation DTO with a bounded count (additive field, codegen).
- Reuse the existing per-job bundle and supervisor; cap N and sheet dimensions
  so one request cannot fill the data dir.

## Non-goals

Cross-request batching or scheduler changes; one request, one lease.
