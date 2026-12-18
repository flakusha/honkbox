# TASK: Blender terminal hardening

Status: in-progress

## Remaining

- Cancel/process-group/lease leg unrun: proving tests exist in
  `crates/server/tests/supervisor.rs` but were not run in this lane (no gates
  by operator order 2026-12-18); owed `cargo test --locked -p honkbox-server
  --test supervisor`.
- Duplicate-submit idempotency (`routes/blender.rs` idempotency ledger) has no
  test on master; the box stays unticked until one exists.
  Implementation is on master (75b2d60).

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
- [ ] Partial outputs are named only as partial; duplicate submit is idempotent.

  Not tested: duplicate-submit idempotency (`routes/blender.rs` idempotency ledger) has no test on master; partial-output naming is proved by `blender_exec.rs`.
- [ ] Cancel kills the process group and releases the lease.

  Proving tests exist (`crates/server/tests/supervisor.rs`: the_timeout_kills_the_process_group, a_cancel_kills_the_group_and_leaves_no_orphan, a_cancelled_job_releases_its_lease) but were not run in this lane (no gates by operator order 2026-12-18); owed: `cargo test --locked -p honkbox-server --test supervisor`.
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
- Added header-based idempotency: `Idempotency-Key` (1..=128 chars) scoped by `consumer_id`, canonical request hash, 256-entry oldest-first ledger, `OnceCell` single-flight, named `blender_idempotency_conflict` on changed command, and forget-on-failure. Same response body and `X-Job-Id` are replayed. Axum and Salvo wrappers both pass headers; no DTO/OpenAPI change.
- Gate run this turn: `cargo fmt --all -- --check` clean, `giwt plan check-links` clean. Product tests intentionally NOT run per operator instruction; run `cargo test --locked -p honkbox-server --test blender_jobs --test blender_exec` before final promotion.


git issue: b613dfb
