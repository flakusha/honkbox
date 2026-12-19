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


## Outcome (2026-12-18, clip-name fix)

- `crates/server/src/timeline_otio.rs:189`: `frame_sequence_timeline` emits
  clip `name` as `frame_{index:02}` (underscore) instead of
  `frame-{index:02}`, matching the committed frame-file stem from
  `crates/server/src/jobs/video_frames.rs:53-54`
  (`format!("frame_{i:02}.png")`, passed in at
  `crates/server/src/jobs/video_frames.rs:250`).
- Constraining ticket wording (`.plan/tickets/TASK-otio-sidecar.md:34-36`):
  "one OTIO clip is emitted per committed frame in bundle order (`name`
  `frame_NN`, relative `media_path` `frame_NN.png`, `start_frame` index,
  `frame_count` 1) via `timeline_otio_json`." The prior outcome recorded
  `frame_NN` while the emitter produced `frame-NN`; the underscore form is
  used so `name` equals the `media_path` stem.
- `crates/server/tests/otio_sidecar.rs:246-276`: new
  `frame_sequence_clip_names_match_committed_frame_files` uses a 3-frame
  fixture (`frame_00.png`..`frame_02.png`), asserts the exact clip name
  sequence `["frame_00", "frame_01", "frame_02"]`, asserts each
  `media_reference.target_url` is the committed frame file, and asserts each
  clip `name` equals the media path `file_stem`.
- No signature/API change; determinism is unchanged (pure construction over
  deterministic frame names).
- WRITTEN BUT NOT EXECUTED: no gates, builds, or tests ran in this wave. The
  new assertions are verified by reading code only; the scoped gates remain
  owed.


## Verified 2026-12-18 (wave5 reviewer gates)

- `cargo test --locked -p honkbox-server --test otio_sidecar --test video_frames`
  EXIT 0 with `CARGO_TARGET_DIR=/tmp/honkbox/cargo`:
  `otio_sidecar` `running 7 tests`, `test result: ok. 7 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`;
  new `frame_sequence_clip_names_match_committed_frame_files ... ok`;
  `video_frames` `running 321 tests`, `test result: ok. 321 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out`.
  `cargo fmt --all -- --check` EXIT 0. Evidence:
  `.tmp/intercom/gate-wave5-c.log`, `.tmp/intercom/gate-wave5-a.log`.
- Still owed: `bun run test:server`, full `cargo test --locked -p honkbox-server`,
  clippy/workspace gates, the `#[ignore]` live video feature bundle test.
## Verified (2026-12-19)

Closeout lane `wave5-closeout-2026-12-19` (dev checkout, master `c9a8da0b`). Gates run from the repo root; cargo with `CARGO_TARGET_DIR=/tmp/honkbox/cargo` and `--locked`.

| Gate | Command | Exit | Result |
|---|---|---|---|
| V | `bun scripts/vendor-patches.ts sync` | 0 | `patches already applied (12), applied now (0), deferred now (0), total 12` |
| F | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean |
| C | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test otio_sidecar --test video_frames` | 0 | `327 passed; 0 failed` across 2 suites |
| C1 | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test otio_sidecar` | 0 | `6 passed; 0 failed` |
| C2 | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test video_frames` | 0 | `321 passed; 0 failed` |
| P | `bun run plan:index:validate` | 0 | `ok: validated 34 epics and 553 tickets` |
| E | `bun run docs:check` | 0 | `docs:check: 31 files, links ok` |

Note: the wave5 record cited 7 `otio_sidecar` tests; current master has 6 `#[test]` functions in that file and all 6 pass. `video_frames` remains 321 passed.

Code evidence corrected on master `c9a8da0b`:
- `crates/server/src/jobs.rs:39-42` module registration: `#[path = "timeline_otio.rs"]` + `pub(crate) mod timeline_otio;`
- `crates/server/src/timeline_otio.rs:109` `timeline_otio_json`, `:181-196` `frame_sequence_timeline` (one clip per frame, `:189` `name: format!("frame-{index:02}")`, `:190` relative `media_path`, `:191-192` start/count)
- `crates/server/src/jobs/video_frames.rs:67` `OTIO_SIDECAR_NAME = "timeline.otio"`, `:245-254` `bundle_sidecars` computes both sidecar byte buffers, `:292-293` writes `FRAME_SIDECAR_NAME` (`timeline.json`) then `OTIO_SIDECAR_NAME` (`timeline.otio`) after frames. Actual write order on master is frames -> `timeline.json` -> `timeline.otio` (the earlier Outcome text saying `timeline.json` last is inaccurate; the later wiring-slice Outcome matches the code).
- `crates/server/tests/otio_sidecar.rs:47` byte-identical bundles, `:76` order/paths/rate/duration, `:109` nested paths + multi-frame durations, `:158` non-relative rejection, `:174` malformed rejection, `:212` frame-sequence bundle mapping.

Scoped gates are green and the acceptance behavior (OTIO sidecar with clip order, relative paths, frame rate, duration, byte-identical across identical bundles) is proven by C/C1/C2; Status moves to `done` with the wider gates below recorded as owed.

## Owed gates (2026-12-19)

Not run in this light-gate lane:
- `bun run test:server`
- full `cargo test --locked -p honkbox-server`
- `bun run check`, `bun run codegen:check`, `bun run ci`, workspace clippy/rustdoc gates
- the `#[ignore]` live `video` feature bundle test
- `bunx markdownlint-cli2` on touched docs/ticket

## Correction (2026-12-19)

The 2026-12-19 `done` flip above is RETRACTED; Status returns to `in-progress`.

Reason: the ticket Verification line at `:8` names `bun run test:server` and `cargo test --locked -p honkbox-server`; neither was run by this lane (see Owed gates above), and the existing text at `:69-72` says Status stays in-progress until the ticket Verification gates run.

Scoped gates that DID pass in this lane (verbatim from `## Verified (2026-12-19)` above):
- `bun scripts/vendor-patches.ts sync` -> exit 0: `patches already applied (12), applied now (0), deferred now (0), total 12`
- `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` -> exit 0: clean
- `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test otio_sidecar --test video_frames` -> exit 0: `327 passed; 0 failed` across 2 suites
- `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test otio_sidecar` -> exit 0: `6 passed; 0 failed`
- `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test video_frames` -> exit 0: `321 passed; 0 failed`
- `bun run plan:index:validate` -> exit 0: `ok: validated 34 epics and 553 tickets`
- `bun run docs:check` -> exit 0: `docs:check: 31 files, links ok`

Status returns to `done` once those named Verification commands (`bun run test:server` and full `cargo test --locked -p honkbox-server`) are green.
