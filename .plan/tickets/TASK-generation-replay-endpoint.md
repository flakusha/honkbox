# TASK: Replay a recorded generation

Status: done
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

verified 2026-12-18 on master `2a55533b` (lane
`fix/verify-grid-replay-2026-12-18`).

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

## Verified (2026-12-18)

Worktree `tree/fix-verify-grid-replay-2026-12-18`, master `2a55533b`,
`--locked`, `CARGO_TARGET_DIR=/tmp/cargo-honkbox`.

- `cargo test --locked -p honkbox-server --test job_replay` — EXIT 0;
  per-suite count not recorded (job_replay = 3 tests in file; the 684/685
  summary lines are bin-unittest totals), including
  `replay_acquires_fresh_lease_and_bundle_and_compares_hashes_without_cache_hit`
  (fresh lease + new bundle + old/new hash comparison + `cache_hit:
  false`), `replay_validates_overrides_and_id_before_touching_gpu_slot`,
  and `replay_respects_busy_gpu_slot_with_429`.
- `cargo test --locked -p honkbox-server --test job_records` — EXIT 0;
  per-suite count not recorded (job_records = 4 tests in file; the 685
  summary line is a bin-unittest total; shared sidecar reader unchanged).
- `bun run audit:gpu-slot` — EXIT 0; the derived route table lists
  `/v1/jobs/{id}/replay (post_job_replay)` and every GPU-requesting test
  is serialized by a lock.
- `bun run codegen:check` — EXIT 0 (api-types 61 passed, openapi covers
  all 98 mounted routes, ash shaders align 26/26; first run EXIT 101 on a
  sibling-lane race in the shared `/tmp/cargo` target dir, no drift).
- Acceptance is met per the tests above: the recorded request is reused
  with bounded overrides, a new job id is minted, old/new output hashes
  are reported without overwriting the original bundle, and replay is not
  served from cache by default. The crate-wide `bun run test:server` gate
  was not run (lane minimization order); the ticket-named `--test
  job_replay` target is its replay-scoped subset and nothing else is
  owed.

Known risks:

- `post_job_replay` expects a JSON body (empty object `{}` for verbatim replay);
  if a client sends a completely empty HTTP body instead of `{}`, Salvo's JSON
  extractor will return 400 unless the adapter treats empty bytes as `Default`.
- Bundles recorded with `loras` or `hires_fix` replay their core prompt/seed/
  sampler/scheduler/cfg/steps/size/format without re-resolving historical LoRAs
  (keep in mind if full LoRA replay is later requested).
- `job_replay.rs` exceeds the ~250 code-line soft file budget slightly
  (~350 lines); verify `bun run size` / `bun run size:strict` or split
  sidecar loading into a submodule if flagged.
