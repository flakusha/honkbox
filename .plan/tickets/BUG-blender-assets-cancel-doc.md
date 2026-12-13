# BUG: blender_assets run() doc falsely claims kill-on-cancel for marker-only loop

Status: done (2026-12-13)
- Verified: `cargo test --locked -p honkbox-external-tools` (206 passed / 0 failed, 13 ignored — first attempt blocked >300 s on the shared build lock behind the sibling lane, retry exit 0); `cargo clippy --locked -p honkbox-external-tools --all-targets -- -D warnings` 0; `cargo fmt --check -p honkbox-external-tools` 0; `bun run plan:index:validate` PASS (33 epics / 509 tickets).
Priority: P3
Epic: epic-external-tools
Owner: unassigned
Acceptance: the doc comment on `blender_assets::run` honestly states the loop's cancel semantics — cancel is a cooperative marker file the Blender recipe observes at stage boundaries, and only the job `timeout` deadline kills the process. No behavior change: `run_recipe`/`wait_with_cancel` are not rewired (killing Blender mid-stage would lose the recipe's structured cancelled-result contract).
Verification: `cargo test --locked -p honkbox-external-tools` (full); `cargo clippy --locked -p honkbox-external-tools --all-targets -- -D warnings`; `cargo fmt --check -p honkbox-external-tools`; `bun run plan:index:validate`.
Links: `crates/external-tools/src/blender_assets.rs:19-22,400-405,743-809`; `.tmp/intercom/WORKORDER-kill-on-cancel-2026-12-12.md` landing notes; `.tmp/intercom/WORKORDER-defects-doc-dep-size-2026-12-12.md`.
Resources: none beyond the crate test suite (unix fakes).

## Evidence

- `run()` doc (402–404) claims the process group is killed on cancel and "cancellation no longer waits for a stage boundary".
- `wait_with_cancel` (782–809) only writes the marker file on cancel (798–801); `child.kill()` fires solely at the deadline (802–805). `run_recipe` spawns a plain `Command` with no setsid/group (753–758).
- The module doc (19–22) already tells the truth; only the `run()` doc drifted (presumably copied from the supervisor's kill-on-cancel semantics).

## Fix

Rewrite the `run()` doc: cancel drops the marker, the recipe stops at its next stage boundary, and the `timeout` deadline is what kills the process.


git issue: f1c58a6
