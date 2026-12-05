# TASK: Video job class and admission

Status: in-progress
Priority: P2
Epic: epic-video-support
Owner: video-lane
Acceptance: `JobKind::video` has bounded frames/fps/edge caps, a VRAM estimate, TTL, preemption, and a bounded `kind` metric label.
Verification: `bun run test:server`, `cargo test --locked -p honkbox-server`, `bun run lint:rs`
Links: `.tmp/research/ReviewedSupport-Video.md` rollout step 3
Resources: per-test job IDs and temp bundle dirs; no shared GPU slot

## Change

- Depends on a green `TASK-video-ffi-spike.md`.
- Register the kind with the residency ledger and queue; never silently share
  the interactive slot with chat/image work.
- Cancel responses state interruptibility honestly until `TASK-sd-ffi-cancel.md`
  is available for video too.

## Acceptance detail

A video job cannot exceed configured budgets; one client cannot starve other
modalities; metrics carry only kind labels, never slug labels.
## Outcome (2026-12-05, video-lane)

JobKind::Video with video label, jobs_registry::video_jobs class module (caps from sd-core contract, VRAM estimate with provisional x4 working set, 24h TTL plus expiry helper, yields-to-interactive preemption, frame-boundary cancel honesty, bounded frame-sequence layout), kind metric label 13 of 13 with pinning test updated. Staged-contract allows on the module and variant per repo precedent (licenses.rs, model_formats); first constructor lands with the video routes. Gates: cargo check -p honkbox-server --tests PASS (8m51s), cargo test --bin honkbox -- jobs_registry metrics PASS 29/29 (7 new), cargo clippy --bin honkbox --tests -D warnings PASS, rustfmt clean. Depends on green TASK-video-ffi-spike (6535aac1d). Acceptance boxes unticked: no route constructs the kind yet, so admission starvation/TTL eviction are unverified end to end.
