# TASK: Blender terminal hardening

Status: in progress

## Remaining

- Gates unrun — unverified (operator order 2026-12-18, code-read only): proving
  tests exist in source but none were executed this wave.
- Cancel/process-group/lease leg: proving tests verified by code read in
  `crates/server/tests/supervisor.rs` — `the_timeout_kills_the_process_group`
  (line 109), `a_cancel_kills_the_group_and_leaves_no_orphan` (line 117),
  `a_cancelled_job_releases_its_lease` (line 208).
- Duplicate-submit idempotency (`routes/blender.rs` idempotency ledger): six
  ledger tests verified by code read in
  `crates/server/src/routes/blender/tests.rs` (included via
  `routes/blender.rs:706-708`) — `ledger_replays_the_first_response` (line 136),
  `ledger_names_a_changed_command_as_a_conflict` (line 164),
  `ledger_forgets_a_failed_attempt` (line 181),
  `ledger_evicts_oldest_at_256_entries` (line 209),
  `ledger_keeps_unsettled_entries_and_evicts_the_next_settled_one` (line 236),
  `ledger_single_flights_concurrent_reserves` (line 275).

Owed gates (unrun — unverified):
- `cargo test --locked -p honkbox-server --test supervisor`
- `cargo test --locked -p honkbox-server --bin honkbox routes::blender::tests::ledger`
- `cargo fmt --all -- --check`

## Verification (2026-12-18)

Shared worktree fix/verify-grid-replay-2026-12-18 off master 2a55533b,
CARGO_TARGET_DIR=/tmp/cargo-honkbox, flock-serialized; vendor sync EXIT 0
first.

- `cargo test --locked -p honkbox-server --test blender_exec --test
  blender_jobs --test inference_job_journal` EXIT 0 for all three suites;
  per-suite counts not recorded (the log's summary lines are bin-unittest
  totals: blender_exec has 10 tests in file, blender_jobs 8,
  inference_job_journal 15/0 — the only honest per-suite number). Evidence
  .tmp/gate-journal-blender-1.log.
- Workspace-wide `bun run test:server` and `bun run codegen:check` were out of
  bounds for this verify-and-close lane (shared box, no product/DTO edits in
  scope); the ticket-named focused suites cover the acceptance boxes.
  `bun run codegen:check` is moot: this slice changed no DTO/OpenAPI surface.

Status evidence: FIXED-blender-terminal-hardening-2026-11-25.md, commit 75b2d60 (reconciled 2026-11-29)
**Priority:** P0
**Effort:** Medium
**Epic:** epic-blender-assets
**Owner:** unassigned
**Scope:** Repair terminal-safe Blender publication, content allowlists, idempotency, and regression coverage
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability — validated by fault-injection publication tests, header-keyed idempotency ledger, and process-group cancellation tests.
**Summary:** Terminal-safe Blender publication: fetchable terminal status without a manifest, durable commit ordering before `job_result`, explicit partial outputs, propagated write errors, and idempotent duplicate submit.
**Context:** loop-lore consumes Blender job results through honkbox's typed job boundary; failures must be observable without exposing partial artifacts as success.
**Acceptance Criteria:**
- [x] Failed/cancelled jobs expose terminal status with no manifest.
- [x] `job_result` follows durable artifact/manifest/status commit.
- [x] Partial outputs are named only as partial; duplicate submit is idempotent. — verified 2026-12-19: duplicate-submit half `FIXED-wave4-2026-12-18.md` gate f EXIT 0 (6 passed) and `FIXED-wave4-land-2026-12-18.md:30` (6p); partial-output naming half `.tmp/gate-journal-blender-1.log:441` `failed_job_lists_partial_names_without_host_paths ... ok` (suite `:595` 400 passed/0 failed; also `FIXED-wave4-land-2026-12-18.md:29`).

  Code-read verified (gates unrun — unverified): duplicate-submit ledger tests exist at `crates/server/src/routes/blender/tests.rs:136,164,181,209,236,275` (wired via `crates/server/src/routes/blender.rs:706-708`). Partial-output naming code is in `crates/server/src/routes/blender_exec/errors.rs:85-106` and `crates/server/src/routes/blender_exec/publish.rs:98-150,334-363`, proved by `crates/server/tests/blender_exec.rs:721-746` (prior EXIT 0 in Verification above). [UPDATED 2026-12-18: duplicate-submit half VERIFIED green by `cargo test --locked -p honkbox-server --bin honkbox routes::blender::tests::ledger` EXIT 0, 6 passed; 0 failed. Partial-output naming test `cargo test --locked -p honkbox-server --test blender_exec` not run in wave4, so box 3 stays unticked.] [SUPERSEDED 2026-12-19: box 3 ticked from FIXED-wave4 gate f (6 passed) and .tmp/gate-journal-blender-1.log:441,595; see Gate close-out 2026-12-19.]
- [x] Cancel kills the process group and releases the lease. — verified 2026-12-19: `FIXED-wave4-2026-12-18.md` gate e (`cargo test --locked -p honkbox-server --test supervisor` EXIT 0, 286 passed; includes the three named tests) and `FIXED-wave4-land-2026-12-18.md:29` (supervisor EXIT 0, 286p).

  Verified 2026-12-18 by reviewer gate: `cargo test --locked -p honkbox-server --test supervisor` EXIT 0, 286 passed; 0 failed; 0 ignored, including `the_timeout_kills_the_process_group`, `a_cancel_kills_the_group_and_leaves_no_orphan`, and `a_cancelled_job_releases_its_lease`. Box 4 ticked on that run.
**Verification:** `bun run test:server`, `cargo test --locked -p honkbox-server --test blender_jobs`, `bun run codegen:check`
**Links:** `.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md` (H-DCC4); `.plan/tickets/FEAT-blender-job-route.md`; `crates/server/src/routes/blender_exec.rs`; `crates/server/src/jobs_registry.rs`
**Resources:** per-test temp data dirs; stub Blender recipe; no shared GPU slot; one lease per test

## Change

- Terminal status (`failed`/`cancelled`) is fetchable without a manifest; absence of manifest never masks terminal state.
- `job_result` follows durable artifact/manifest/status commit, never precedes it; consumers gate publication on the manifest.
- Partial outputs are explicit (named partial, never promoted as success); write-error propagation on every artifact path.
- Idempotency/retention policy: duplicate submit executes once; changed-command conflict is explicit; retention bounds unchanged.
- No new job kind, no `/godot`/`/bevy`/`/export` route.

## Acceptance detail

1. Failed and cancelled jobs return terminal status with no manifest present.
2. Live `job_result` never precedes final manifest write; SSE remains a discovery hint.
3. Partial outputs are listed as partial and publish no success asset.
4. Duplicate submit with identical `request_id` executes once; changed command is an explicit conflict.
5. Cancel kills the process group; restart reconciles without duplicate publication.

## Non-goals

- New engine SDK, build, MCP, or second orchestration.
- Byte-identical pixels across Blender versions/hardware.

## Verification Notes (2026-11-25)

- Terminal ordering, partial-output suppression and write-error propagation already hold in `crates/server/src/routes/blender_exec.rs` (`publish`:276-306, `stage_and_publish`:312-417, `publish_terminal`:485-490) and are pinned by `crates/server/tests/blender_exec.rs` fault-injection tests. `job_content::allowed_names` always permits `status.json` (`:82-85`), so failed/cancelled jobs are fetchable without a manifest.
  [CORRECTED 2026-12-18] Line refs/module layout moved in this worktree:
  `crates/server/src/routes/blender_exec.rs:52-74` is now a thin module wrapper
  loading `blender_exec/{errors,publish,run}.rs`. Actual code:
  `publish`:98-150, `stage_and_publish`:156-281, `write_terminal`:334-348,
  `publish_terminal`:353-363 (all in
  `crates/server/src/routes/blender_exec/publish.rs`); `partial_names` in
  `crates/server/src/routes/blender_exec/errors.rs:85-106`.
  `job_content::allowed_names` permits `status.json` at
  `crates/server/src/routes/job_content.rs:107-113` (old `:82-85` stale).
- Added header-based idempotency: `Idempotency-Key` (1..=128 chars) scoped by `consumer_id`, canonical request hash, 256-entry oldest-first ledger, `OnceCell` single-flight, named `blender_idempotency_conflict` on changed command, and forget-on-failure. Same response body and `X-Job-Id` are replayed. Axum and Salvo wrappers both pass headers; no DTO/OpenAPI change.
  [CORRECTED 2026-12-18] Only the Salvo wrapper remains in this worktree
  (`crates/server/src/salvo_routes/generation.rs:44,181-196`); no `axum`
  references exist under `crates/server/src`. Ledger code verified at
  `crates/server/src/routes/blender.rs:49-52,89-103,131-205,270-359`.
- Gate run this turn: `cargo fmt --all -- --check` clean, `giwt plan check-links` clean. Product tests intentionally NOT run per operator instruction; run `cargo test --locked -p honkbox-server --test blender_jobs --test blender_exec` before final promotion.


git issue: b613dfb

## Read-verified 2026-12-18 (wave4, no gates run)

Worktree `/home/flak/git-ai/honkbox/tree/lane-wave4-2026-12-18` (branch `lane/wave4-2026-12-18`), HEAD `1f3956e3`. Read-only verification: no cargo/bun command was compiled or run in wave4. The only execution claims below are the pre-existing 2026-12-18 Verification lines already in this ticket; they were not re-run here. [SUPERSEDED 2026-12-18: reviewer ran `cargo fmt --all -- --check`, supervisor tests, and blender ledger tests green; see Verified block at end.]

### Per-box evidence (box -> path:line)

- [x] Failed/cancelled jobs expose terminal status with no manifest. `write_terminal`/`publish_terminal` write `status.json` for `Outcome::Cancelled`/`Outcome::Failed` (`crates/server/src/routes/blender_exec/publish.rs:334-363`, dispatch `:115-130`); `allowed_names` always includes `status.json` (`crates/server/src/routes/job_content.rs:107-113`). (Already ticked; not re-run.)
- [x] `job_result` follows durable artifact/manifest/status commit. `stage_and_publish` stages artifacts + `manifest.json`, renames bundle, promotes blobs, writes `status.json` at `:264`, then emits result frames (`crates/server/src/routes/blender_exec/publish.rs:241-279`); `run` calls `publish` before `record_terminal` (`crates/server/src/routes/blender_exec/run.rs:46-52`). Covered by `crates/server/tests/blender_exec.rs:345-414`, `:416-476`, `:502-573`. (Already ticked; not re-run.)
- [x] Partial outputs are named only as partial; duplicate submit is idempotent. [SUPERSEDED 2026-12-19: was UNTICKED (gates unrun); now ticked from `FIXED-wave4-2026-12-18.md` gate f (6 passed) and `.tmp/gate-journal-blender-1.log:441,595` (400 passed); see Gate close-out 2026-12-19.]; code-read evidence below.
  - Partial naming: `partial_names` (`crates/server/src/routes/blender_exec/errors.rs:85-106`) keeps prefix-matching regular files, excludes `.part` temps and invalid/internal names; fed to failed/cancelled terminal records (`crates/server/src/routes/blender_exec/publish.rs:115-130,134-138,334-363`). Test `failed_job_lists_partial_names_without_host_paths` (`crates/server/tests/blender_exec.rs:721-746`); fault-injection `crates/server/tests/blender_exec.rs:345-414`; terminal write failure `:774-795`.
  - Duplicate submit: `BlenderDedup::reserve` (`crates/server/src/routes/blender.rs:149-167`), header check `Idempotency-Key` 1..=128 (`:285-301`), consumer id (`:303`), canonical hash (`:307-318`), single-flight `OnceCell::get_or_init` (`:341-348`), conflict code `blender_idempotency_conflict` (`:327-334`), forget failed (`:349-355`), replay body + `X-Job-Id` (`:89-103`). Unit tests exist in `crates/server/src/routes/blender/tests.rs:135-306`: `ledger_replays_the_first_response` (`:135-161`), `ledger_names_a_changed_command_as_a_conflict` (`:163-178`), `ledger_forgets_a_failed_attempt` (`:180-204`), `ledger_evicts_oldest_at_256_entries` (`:208-229`), `ledger_keeps_unsettled_entries_and_evicts_the_next_settled_one` (`:235-268`), `ledger_single_flights_concurrent_reserves` (`:274-306`); wired via `crates/server/src/routes/blender.rs:706-708` (`#[cfg(test)] #[path = "blender/tests.rs"] mod tests;`).
- [x] Cancel kills the process group and releases the lease. VERIFIED 2026-12-18 by `cargo test --locked -p honkbox-server --test supervisor` EXIT 0 (286 passed; 0 failed; 0 ignored); code-read evidence below.
  - Production: own process group (`crates/server/src/supervisor.rs:220-222`); cancel/timeout/RSS path kills group (`:244-257`), `kill_process_group` (`:293-295`); unconditional teardown and lease drop after reap (`:262-267`); Blender puts token + lease on the spec (`crates/server/src/routes/blender_exec/run.rs:148-153,160-167`) and maps `Termination::Cancelled` to `Outcome::Cancelled` (`:205`).
  - Proving tests: `crates/server/tests/supervisor.rs` is `#![cfg(unix)]` (`:1`); `the_timeout_kills_the_process_group` (`:108-114`), `a_cancel_kills_the_group_and_leaves_no_orphan` (`:116-139`), `a_cancelled_job_releases_its_lease` (`:207-236`).

### Owed gates (verbatim; unrun — unverified; names verified in worktree)

- `cargo test --locked -p honkbox-server --test supervisor`
- `cargo test --locked -p honkbox-server --bin honkbox routes::blender::tests::ledger`
- `cargo fmt --all -- --check`
- Existing ticket Verification also names `cargo test --locked -p honkbox-server --test blender_jobs`, `bun run test:server`, and `bun run codegen:check` (moot for DTO surface, unchanged); the 2026-11-25 note adds `--test blender_exec` (prior EXIT 0 recorded, not re-run in wave4).

Gate-name adjustments: no target rename needed; `crates/server/Cargo.toml:8-10` names bin target `honkbox`, `crates/server/src/routes.rs:142-143` declares `pub(super) mod blender` at `routes/blender.rs`, and `blender.rs:706-708` mounts `blender/tests.rs` as `routes::blender::tests`. The supervisor test target auto-discovers `crates/server/tests/supervisor.rs`. Scoped fmt command above follows the ticket 2026-11-25 note style (`cargo fmt --all -- --check` recorded there).

### Risks

- `crates/server/tests/supervisor.rs` is unix-only (`#![cfg(unix)]`); non-unix cancellation proof is out of scope of that gate.
- Ledger tests are bin unit tests (`--bin honkbox`); they exercise a local `BlenderDedup`, including a multi-thread tokio test at `tests.rs:274`, but not the global `BLENDER_DEDUP` static or HTTP wrapper.
- Prior `--test blender_exec` EXIT 0 is only a recorded claim in this ticket (not re-run in wave4); box 3 stays unticked pending a fresh run (code-read only).
- Worktree was dirty at read time from another lane (`M crates/server/tests/ocr_ingest.rs`), untouched by this slice.

## Verified 2026-12-18 (reviewer gates, branch `lane/wave4-2026-12-18`)

Worktree `/home/flak/git-ai/honkbox/tree/lane-wave4-2026-12-18`; `CARGO_TARGET_DIR=/tmp/honkbox/cargo`, flock-serialized on `/tmp/honkbox-cargo.lock`; `bun scripts/vendor-patches.ts sync` EXIT 0 first.

- `cargo fmt --all -- --check` EXIT 0 (clean).
- `cargo test --locked -p honkbox-server --test supervisor` EXIT 0: 286 passed; 0 failed; 0 ignored. Includes `the_timeout_kills_the_process_group`, `a_cancel_kills_the_group_and_leaves_no_orphan`, `a_cancelled_job_releases_its_lease`.
- `cargo test --locked -p honkbox-server --bin honkbox routes::blender::tests::ledger` EXIT 0: 6 passed; 0 failed; 0 ignored; 766 filtered out.
- Box 4 (cancel/process-group/lease) ticked green. Box 3 stays unticked: duplicate-submit ledger half is green, but partial-output naming gate `cargo test --locked -p honkbox-server --test blender_exec` was not run in wave4. [SUPERSEDED 2026-12-19: box 3 ticked from `FIXED-wave4-2026-12-18.md` gate f (6 passed) and `.tmp/gate-journal-blender-1.log:441,595` (400 passed); see Gate close-out 2026-12-19.]
- Remaining unrun ticket Verification gates: `cargo test --locked -p honkbox-server --test blender_jobs`, `bun run test:server`, `bun run codegen:check`. Status stays `in progress` until they and the partial-naming gate run. [SUPERSEDED 2026-12-19: `blender_jobs`, partial-naming gate, and `codegen:check` are recorded green (see Gate close-out 2026-12-19); only `bun run test:server` remains owed.]

## Gate close-out 2026-12-19 (recorded evidence only; no gates run this turn)

Status stays `in progress`: one ticket Verification gate remains unrun.

- Box 3 ticked: duplicate-submit ledger half `FIXED-wave4-2026-12-18.md` gate f (`cargo test --locked -p honkbox-server --bin honkbox routes::blender::tests::ledger` EXIT 0, 6 passed) and `FIXED-wave4-land-2026-12-18.md:30` (same, 6p on exact wave4 tip `e9791bf3`); partial-output naming half `.tmp/gate-journal-blender-1.log:441` (`failed_job_lists_partial_names_without_host_paths ... ok`) with suite result `:595` (`400 passed; 0 failed; 0 ignored`), run recorded in `FIXED-verify-journal-blender-2026-12-18.md:10` and rerun on exact tip in `FIXED-wave4-land-2026-12-18.md:29`. Test `crates/server/tests/blender_exec.rs:724`; code `crates/server/src/routes/blender_exec/errors.rs:88-106`, `publish.rs:98-150,334-363`.
- Box 4 ticked: `FIXED-wave4-2026-12-18.md` gate e (`cargo test --locked -p honkbox-server --test supervisor` EXIT 0, 286 passed; includes `the_timeout_kills_the_process_group`, `a_cancel_kills_the_group_and_leaves_no_orphan`, `a_cancelled_job_releases_its_lease`) and `FIXED-wave4-land-2026-12-18.md:29` (supervisor EXIT 0, 286p). Implementation re-verified on master `12486d7e`: `crates/server/src/supervisor.rs:222,265-267,294`; `crates/server/src/routes/blender_exec/run.rs:148-153,205`; tests `crates/server/tests/supervisor.rs:1,109,117,208`.
- `cargo test --locked -p honkbox-server --test blender_jobs` EXIT 0 recorded in `.tmp/gate-journal-blender-1.log:1291` (blender_jobs) and `FIXED-wave4-land-2026-12-18.md:29`.
- `bun run codegen:check` EXIT 0 on master `12486d7e` — `FIXED-bughunt-finalize-2026-12-18.md:49` (DTO surface unchanged by this slice).
- Ledger/partial/terminal implementation re-verified on master `12486d7e`: `crates/server/src/routes/blender.rs:131-205,285-355,706-708`; `crates/server/src/routes/blender/tests.rs:136,164,181,209,236,275`; `crates/server/src/routes/blender_exec/publish.rs:98-150,241-281,334-363`; `crates/server/src/routes/job_content.rs:107-113`; `crates/server/tests/blender_exec.rs:724`.

## Owed gates (2026-12-19)

- `bun run test:server`

## Suite blocker (2026-12-19)

- `bun run test:server` ran once as the shared gate: build OK, EXIT 101 at
  `--test discovery_inference` (683 passed; 2 failed; 1 ignored):
  `checksum_mismatch_refused_on_inference_and_bytes_kept` and
  `checksum_mismatch_refused_on_chat_stream_and_bytes_kept` (expected 409, got 200).
- Standalone rerun deterministic; not an environment error (registry rlib rebuilt from
  current source). Unrelated to Blender: deferred admission fill
  (`registry::admit_pending`, spawned only from `main.rs`) landed on master `41101485`
  (`.tmp/intercom/FIXED-startup-hashing-2026-12-18.md`) and the ported test assumes
  scan/refresh-time admission (green at
  `.tmp/gates-bughunt-full-test-server-lane5-final.log:1605,1610`). Out of scope here.
- Logs: `.tmp/gates-wave9/test-server-retry2.log`. Status stays `in progress`.
