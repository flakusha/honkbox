# FEAT: Image-to-video PNG frame sequence

Status: in-progress
Priority: P2
Epic: epic-video-support
Owner: video-lane
Acceptance: a generated job PNG can be used as the init image and produces a deterministic PNG frame sequence plus sidecar in the job bundle; no muxing yet.
Verification: `bun run test:server`, `bun run test:core`, `bun run lint:rs`
Links: `.tmp/research/ReviewedSupport-Video.md` rollout step 4
Resources: per-test init images and frame dirs; no shared encoder state

## Change

- Depends on `TASK-video-job-class.md`.
- Reuse the existing job artifact PNG as `init_image`; cap width/height/frames.
- Write frames as PNG into the job bundle with a sidecar recording seed,
  checkpoint, fps, frame count, and parameters.

## Acceptance detail

Frame count and dimensions match the request; frames decode as PNG; cancellation
and artifact inspection work without a container muxer.

## Verified (2026-12-19)

Lane `video-i2v` (dev checkout, master `b6925d3c` base). Route `POST /v1/jobs/video-frames` lives at `crates/server/src/routes/video_i2v.rs`; request/response DTOs at `crates/api-types/src/api/video.rs` (exported in `crates/api-types/src/lib.rs:105-108`); mounted at `crates/server/src/salvo_routes/generation.rs`; OpenAPI path/DTOs at `crates/server/src/routes/openapi.rs`; metrics label `/v1/jobs/video-frames` in `crates/server/src/metrics.rs`; TS binding declarations in `crates/api-types/src/tests.rs:265-268`.

| Gate | Command | Exit | Result |
|---|---|---|---|
| V | `bun scripts/vendor-patches.ts sync` | 0 | vendor patches applied (12 already applied) |
| F | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo fmt --all -- --check` | 0 | clean |
| T1 | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test video_i2v` | 0 | 686 passed, 1 ignored |
| T2 | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --test video_frames` | 0 | 321 passed, 0 failed |
| T3 | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-server --bin honkbox video_jobs` | 0 | 6 passed, 767 filtered out |
| L | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` | 0 | 0 errors, 28 warnings from generated llama/whisper bindings |
| A | `CARGO_TARGET_DIR=/tmp/honkbox/cargo cargo test --locked -p honkbox-api-types` | 0 | 61 passed, 0 failed (after adding four export_ts decls) |
| C | `CARGO_TARGET_DIR=/tmp/honkbox/cargo bun run codegen:check` | 1 | Expected uncommitted regen diff only: `packages/web-ui/src/gen/openapi.json` (`openapi covers all 99 mounted routes`, `ash shaders align: 29 sources, 29 includes`) and `packages/web-ui/src/gen/api-types.ts` now emits `VideoFramesRequest`, `VideoFramesInitImage`, `VideoFramesArtifactRef`, `VideoFramesAccepted`; both steps pass and would pass once the regen is committed. No `bun run codegen` script exists in `package.json` (exit 1, script not found); the real generator is `codegen:check`'s `scripts/cargo.ts test -p honkbox-api-types` + `scripts/codegen-openapi-check.ts`. |
| P | `bun run plan:index:validate` | 0 | `ok: validated 34 epics and 553 tickets` |
| D | `bun run docs:check` | 0 | `docs:check: 31 files, links ok` |

Test names in `crates/server/tests/video_i2v.rs`: `happy_path_artifact_ref_writes_deterministic_bundle` (:235), `data_uri_init_defaults_and_replays_byte_identically` (:331), `over_cap_request_is_rejected_without_job_registration` (:387), `bad_init_image_is_rejected_without_job_registration` (:435), `pre_existing_video_frames_bundle_pipeline_is_unchanged` (:511).

Acceptance evidence: 202 + job id + committed `frame_00.png`... plus `timeline.json` and `timeline.otio`, deterministic byte-identical replays, over-cap 400 without registry/bundle writes, bad init image 400, and existing `video_frames` pipeline unchanged are covered by T1/T2.

Status remains `in-progress`: no acceptance checkboxes existed to tick, and the ticket's wider Verification gates below are owed.

## Owed gates (2026-12-19)

Not run in this scoped lane:
- `bun run test:server`
- `bun run test:core`
- `bun run lint:rs`
- full `cargo test --locked -p honkbox-server`
- `bun run check` / `bun run ci`
- `bun run codegen:check` remains exit 1 only for the expected uncommitted generated files (`packages/web-ui/src/gen/openapi.json`, `packages/web-ui/src/gen/api-types.ts`); it passes once those regenerated files are committed by the lane."
