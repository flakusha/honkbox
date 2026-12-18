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

WIRED 2026-12-18 (`lane/codegen2-2026-12-18`): frame-sequence job bundles now
carry `timeline.otio` alongside frames and `timeline.json`.

- `crates/server/src/jobs.rs`: declares `#[path = "timeline_otio.rs"] pub mod
  timeline_otio;` so the emitter is in production, not test-only.
- `crates/server/src/jobs/video_frames.rs`: `OTIO_SIDECAR_NAME`; in
  `write_video_bundle_into` (public signatures unchanged) the FPS is read from
  the existing `sidecar_bytes` `FrameSidecar` JSON and one OTIO clip is emitted
  per committed frame in bundle order (`name` `frame_NN`, relative `media_path`
  `frame_NN.png`, `start_frame` index, `frame_count` 1) via `timeline_otio_json`.
  The OTIO bytes are added to the `MAX_BUNDLE_BYTES` total before anything is
  written (over-cap rejected, never truncated), and commit order is frames ->
  `timeline.otio` -> `timeline.json` (sidecars after frames, `timeline.json`
  last), with cancel checks before each sidecar write.
- `crates/server/src/timeline_otio.rs`: doc comments updated; emitter logic and
  contract unchanged (single trailing `\n`, stable construction key order, only
  caller-supplied `fps` as float).
- `crates/server/tests/otio_sidecar.rs`: flat real-bundle fixture
  (`frame_00.png` / `frame_01.png`) kept; added
  `nested_paths_and_multi_frame_durations_are_preserved` proving the emitter
  accepts nested relative media paths (`shots/a/frame_00001.png`) and preserves
  multi-frame clip durations (48/24 frames, start 0/48) with rate 24. The
  emitter already expresses multi-frame durations via `OtioClip.frame_count`, so
  no emitter change was needed. Byte-identity, no-host-metadata,
  reader-recovery and named-rejection assertions kept.
- `crates/server/src/jobs/video_frames.rs` unit test
  `otio_sidecar_matches_bundle_and_is_deterministic` pins real bundle clips,
  relative paths, rate 24, per-clip duration 1 and byte-identical OTIO across
  two identical bundle writes. `preset_cancel_aborts_render_and_commit` now uses
  a real sidecar and asserts the exact cancel error plus an empty bundle dir, so
  cancellation is proven independently of sidecar parsing.

Determinism: layout frame names (`frame_{i:02}.png`) and the sidecar FPS are
both deterministic inputs; the OTIO document contains no timestamps, host
paths or absolute paths, and serializes with fixed key/construction order.

Gates run 2026-12-18 in worktree `tree/lane-codegen2-2026-12-18` with
`CARGO_TARGET_DIR=/tmp/cargo-honkbox` and explicit `--manifest-path`:
- `cargo test --locked --manifest-path /home/flak/git-ai/honkbox/tree/lane-codegen2-2026-12-18/Cargo.toml -p honkbox-server --test otio_sidecar --test video_frames`
  -> EXIT 0, 327 passed / 0 failed across the 2 test binaries.
- `cargo fmt --all --manifest-path /home/flak/git-ai/honkbox/tree/lane-codegen2-2026-12-18/Cargo.toml -- --check` -> EXIT 0.

Still owed (not run in this slice): `bun run test:server`, full `cargo test
--locked -p honkbox-server`, clippy/workspace gates (`bun run check`/`ci`),
and the `#[ignore]` live `video` feature bundle test. Status stays in-progress
until the ticket Verification gates run.
## Outcome (2026-12-18, wiring slice)

Wired the existing pure emitter into the server crate: `timeline_otio` is
declared under `jobs` (`#[path]`, same pattern as `determinism`), and the
frame-sequence bundle writer in `jobs/video_frames.rs` now commits
`timeline.otio` after `timeline.json` (one ordered clip per frame,
bundle-relative paths, frame rate, per-clip duration). The writer takes the
`FrameSidecar`, so the OTIO rate and the recorded fps cannot diverge. No new
emitter logic, no new dependency, no DTO change.

Gates (worktree `feat/dev-items-6-2026-12-18`, `CARGO_TARGET_DIR=/tmp/cargo-honkbox`):
- `rustfmt --edition 2024 --check` on the five touched Rust files: EXIT 0.
- `cargo test --locked -p honkbox-server --test otio_sidecar`: EXIT 0, 5 passed
  (the previously UNVERIFIED assertion fix now passes; new frame-sequence
  determinism test).
- `cargo test --locked -p honkbox-server --test video_frames`: EXIT 0, 321
  passed, 0 failed (bundle carries `timeline.otio`; identical bundles emit
  byte-identical OTIO sidecars).
- `cargo test --locked -p honkbox-server --bin honkbox otio`: EXIT 0 (bin
  compiles with the new module; 0 matching unit tests).
- `cargo test --locked -p honkbox-server otio` (all targets): EXIT 101,
  ENVIRONMENT, not code: concurrent `/tmp/cargo-honkbox` target-dir cleanup
  made rustc fail to create object files ("No such file or directory"); the
  narrower targets above pass.
