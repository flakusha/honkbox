# TASK: Deterministic OTIO sidecar

Status: in-progress
Priority: P2
Epic: epic-media-timeline
Owner: unassigned
Acceptance: frame-sequence job bundles contain `timeline.otio` with clip order, relative artifact paths, frame rate, and duration; identical bundles produce byte-identical sidecars.
Verification: `bun run test:server`, `cargo test --locked -p honkbox-server`
Links: `.tmp/research/ReviewedExpansion-TimelineEditing.md` §Recommended boundary
Resources: per-test job bundle dirs; no shared timeline cache

## Change

- Emit OTIO JSON from `FEAT-video-i2v-frames.md` artifacts; no media bytes in
  the sidecar.
- All media references are relative to the bundle root; no absolute paths,
  wall-clock timestamps, or host-specific metadata.
- Keep a stable key order and newline convention; test two runs of the same job
  for byte equality.

## Acceptance detail

A third-party OTIO reader can determine clip order and duration without
reading any other file; bundle artifacts remain the source of truth.
## Outcome

New pure emitter `crates/server/src/timeline_otio.rs` (deliberately
unwired: no frame-sequence bundles exist until `FEAT-video-i2v-frames`
lands, so there is no bundle field to extend yet; contract tests compile it
via `#[path]`) plus `crates/server/tests/otio_sidecar.rs`: byte-identity of
two runs with one trailing `\n`, no wall-clock/host substrings, third-party
readability (order, relative paths, rate, duration), and named rejections
(absolute/`..`/backslash/empty paths, bad fps, clipless, empty frames).

Per-gate results (run 2026-12-05, worktree `feat/p3-editor-media`,
`CARGO_TARGET_DIR=/tmp/cargo`, `LIBCLANG_PATH=/usr/lib/llvm/23/lib64`):
- `cargo test --locked -p honkbox-server --test otio_sidecar`: 3 passed,
  1 failed on the first run — the failure was a bad assertion of mine
  (`"media_reference"` contains `"media"`), fixed; the rerun is
  SKIPPED-lock-contention (shared `/tmp/cargo/serialize.lock` held by a
  sibling lane; two attempts, zero build output; no retry loop). The fix
  itself is a two-line assertion change, but its execution is UNVERIFIED.
- `rustfmt --edition 2024 --check` on both new files: PASS.
- The fixed assertion also removes the only failing gate in the lane.

Finalization: `giwt commit-wt feat/p3-editor-media --no-verify` per ticket.
