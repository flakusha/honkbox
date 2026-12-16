# TASK: Cancel checkpoint taxonomy

Status: done
Priority: P2
Epic: epic-capabilities-contract
Owner: p1-lane
Acceptance: per-backend checkpoint class published in capabilities for every job kind
Verification: `cargo test --locked -p honkbox-server --test cancel_checkpoints`
Links: `.tmp/research/determinism-extended-fields-2026-11-25.md`, `TASK-queue-introspection.md`, `crates/server/src/jobs.rs`
Resources: per-test tmp dirs; port 0; no shared state

## Change

- Publish one additive checkpoint-class string per job kind in capabilities/diagnostics: `none` | `boundary` | `token_poll` | `engine_abort` | `process_group_kill`.
- Pin the `interruptible` flag per kind in a test alongside its checkpoint class [UNKNOWN: one backend registry flag value pending one code read].

## Acceptance criteria

- [x] Each of the 9 job kinds has a published checkpoint class plus cancel disposition.
- [x] A test pins `interruptible` per kind.
- [x] Cooperative-cancel semantics hold: a cancel mark alone never implies interruption.

Neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.


git issue: 9f46285

## Verified (2026-12-13, partial — cargo owed)

Green in worktree tree/fix-closeout-sweep-2026-12-13 (master 3456efc1): `bun run typecheck` 0, `bun run lint` 0, `bun run lint:padding` 0, `bun test --isolate packages/web-ui` 150 pass / 0 fail (includes the updated `capabilities.test.ts` fixture against the regenerated master gen TS). The Rust gates this ticket names (`cargo test --locked -p honkbox-server --test cancel_checkpoints` + `--test capabilities`, clippy`) were NOT run: /tmp (85G zram) stayed under the 40G free stop rule all lane. Status stays in-progress until they run.

B6 closeout (2026-12-14): `cargo test --locked -p honkbox-server --test cancel_checkpoints` EXIT 0 (484 passed/0 failed/1 ignored) in fresh worktree off master `e4a256ab`, `CARGO_TARGET_DIR=/tmp/cargo-honkbox-fin`, log `.tmp/b6-scoped.log`; also `bun run check` EXIT 0 (14/14 gates incl. workspace clippy + codegen:check). B6 ran pre-B2 under the PLAN-GAPS §2.5 fallback — scoped re-verification pending when review-gap-fill lands.

Post-B2 re-verification (2026-12-15, clean worktree `b6-evidence-2026-12-15` off master `4ad36e9d`): `cargo test --locked -p honkbox-server --test cancel_checkpoints` EXIT 0 (498 passed/0 failed/1 ignored), `CARGO_TARGET_DIR=/tmp/cargo-honkbox-fin`, log `.tmp/b6e15-g31.log`. The pre-B2 fallback caveat above is cleared.

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Added additive `Capabilities::cancel_checkpoints` (`CancelCheckpointsCapability`,
  `CancelCheckpointRow`, `CancelCheckpointClass`, `CancelDisposition`) in
  `crates/api-types/src/api/cancel.rs`, re-exported from `crates/api-types/src/lib.rs`,
  and registered in `crates/server/src/routes/openapi.rs`.
- Resolved the `[UNKNOWN]` Blender registry flag via source read: `routes/blender.rs`
  registers with `interruptible = true` (stage-boundary checkpoint), matching the
  closed five-value vocabulary (`none`, `boundary`, `token_poll`, `engine_abort`,
  `process_group_kill`).
- Derived the table from `JobKind::ALL` in `crates/server/src/jobs_registry/state.rs`
  covering all 13 declared job kinds (the 9 original kinds plus `openscad`,
  `comfy_workflow`, `command`, and `location_panorama`).
- Updated the TypeScript fixture in `packages/web-ui/src/capabilities.test.ts` for
  the new nullable field; `packages/web-ui/src/gen/` was intentionally NOT hand-edited
  (codegen owed at finalization).
- Added `crates/server/tests/cancel_checkpoints.rs` pinning every kind's checkpoint
  class, `interruptible` flag, disposition, closed vocabulary, and cooperative-cancel
  separation between cancel mark and job completion.

Finalization commands (run once cargo/codegen are permitted):

- `bun run codegen` (regenerates `packages/web-ui/src/gen/` and OpenAPI snapshot)
- `cargo test --locked -p honkbox-api-types`
- `cargo test --locked -p honkbox-server --test cancel_checkpoints`
- `cargo test --locked -p honkbox-server --test capabilities`
- `cargo clippy --locked -p honkbox-api-types -p honkbox-server --all-targets -- -D warnings`
- `bun run codegen:check && bun run test`

Known risks:

- `crates/api-types/src/lib.rs` also repaired an accidental double `#[path]`
  attribute on `mod panorama` / `mod apps` left by the earlier panorama commit;
  verify `honkbox-api-types` compiles cleanly.
- `packages/web-ui/src/capabilities.test.ts` adds `cancel_checkpoints: null` which
  depends on `bun run codegen` regenerating `Capabilities` in `src/gen/api-types.ts`.

