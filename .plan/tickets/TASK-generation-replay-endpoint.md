# TASK: Replay a recorded generation

Status: in-progress
Priority: P2
Epic: epic-full-ai-cycle
Owner: p1-lane
Acceptance: `POST /v1/jobs/{id}/replay` reuses the recorded request with
optional bounded overrides, creates a new job id, and reports the old and new
output hashes so determinism can be compared without overwriting the original.
Verification: `bun run test:server`, `bun run codegen:check`,
`bun run audit:gpu-slot`; a fake-backend test asserts a fresh lease and bundle.
Links: `.tmp/research/organic-growth-2026-11-20.md` §B,
`TASK-determinism-contract.md`, `TASK-generation-record-history-api.md`.
Resources: per-test temp data dir.

## Change

- Read the same manifest the history route uses; validate overrides through
  the existing generation contract before admission.
- No cache hit on replay by default: it must actually re-run unless a separate
  hash-cache experiment opts in.

## Non-goals

Cross-backend byte-equality claims, automatic replay on load.

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Added `JobReplayRequest` and `JobReplayResponse` DTOs in
  `crates/api-types/src/api/replay.rs` (re-exported from `crates/api-types/src/lib.rs`,
  registered in `crates/server/src/routes/openapi.rs`).
- Implemented `POST /v1/jobs/{id}/replay` in `crates/server/src/routes/job_replay.rs`,
  mounted in `crates/server/src/salvo_routes/generation.rs` and labelled in
  `crates/server/src/metrics.rs`:
  - Reads the same `final_00.json` sidecar used by `GET /v1/jobs/records/{id}`
    (symlink-safe, bounded) plus hashes the original `final_00.<ext>` output.
  - Merges optional bounded overrides and validates through the existing
    `validate_images_request` + license gate before touching the GPU slot.
  - Always bypasses the inline response cache (`cache_hit: false`), acquires a
    fresh GPU lease and registry job id (`X-Job-Id`), writes a new bundle
    without mutating the source bundle, and returns old/new `inputs_sha256`,
    old/new `output_sha256`, `output_hash_match`, backend ids, and
    `determinism_profile`.
- Added `crates/server/tests/job_replay.rs` (all tests hold `SLOT_LOCK` for
  `audit:gpu-slot`) exercising verbatim replay, seed override hash divergence,
  pre-slot validation rejections, and 429 contention on a held GPU lease.

Finalization commands (run once cargo/codegen are permitted):

- `bun run codegen`
- `cargo test --locked -p honkbox-api-types`
- `cargo test --locked -p honkbox-server --test job_replay`
- `cargo test --locked -p honkbox-server --test job_records`
- `cargo clippy --locked -p honkbox-api-types -p honkbox-server --all-targets -- -D warnings`
- `bun run audit:gpu-slot`
- `bun run codegen:check && bun run test:server`

Known risks:

- `post_job_replay` expects a JSON body (empty object `{}` for verbatim replay);
  if a client sends a completely empty HTTP body instead of `{}`, Salvo's JSON
  extractor will return 400 unless the adapter treats empty bytes as `Default`.
- Bundles recorded with `loras` or `hires_fix` replay their core prompt/seed/
  sampler/scheduler/cfg/steps/size/format without re-resolving historical LoRAs
  (keep in mind if full LoRA replay is later requested).
- `job_replay.rs` exceeds the ~250 code-line soft file budget slightly (~350 lines);
  verify `bun run size` / `bun run size:strict` or split sidecar loading into a submodule if flagged.
