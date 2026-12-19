<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# BUG: Blender QuadriFlow stage silently skips on missing operator

**Status:** done
**Priority:** high
**Effort:** Medium
**Epic:** epic-blender-assets
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Reproduction (historical): crates/external-tools/src/blender_asset.py called the dead `object.quadriflow` id and the stage wrapper converted the failure into a warning, so a required quadriflow stage reported success without retopology. Shipped contract: the recipe invokes `bpy.ops.object.quadriflow_remesh(target_faces=…)` (no seed, mode, poll or selection arguments) on the object the stage already prepared; a missing operator, an operator exception, a non-`FINISHED` result set or a `None` result is a hard `RecipeError`, never a warning; optional degradation remains explicit only where the stage contract says optional. A deterministic fake-`bpy` regression (`crates/external-tools/tests/blender_quadriflow.rs`) pins the operator call, the default target and each failure. Research: ../loop-lore/.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md (H-DCC1). Summary corrected 2026-12-17 to the shipped contract. Research: ../loop-lore/.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md (H-DCC1).

**Context:**

The Blender asset recipe is the single owner of stage execution. Correct the operator at that seam and prove the stage cannot silently degrade; do not patch loop-lore callers or add a second retopology path.

**Acceptance Criteria:**

- [x] Recipe invokes `bpy.ops.object.quadriflow_remesh(target_faces=…)` on the object the recipe stage already prepared; the operator takes only `target_faces` (no seed, mode or selection kwargs — corrected 2026-12-17 to the shipped contract).
- [x] A missing operator, an operator exception, a non-`FINISHED` result set or a `None` result on a required stage raises a hard `RecipeError`; the wrapper cannot convert that failure into a successful warning.
- [x] Fake-`bpy` regression proves the correct operator call and hard-fails when the operator is absent.
- [x] Targeted external-tools tests and formatting pass without requiring a live Blender install.


## Verified (2026-12-18, tree/lane-codegen2-2026-12-18)

- Operator contract: `crates/external-tools/src/blender_asset.py:269` (`operator = bpy.ops.object.quadriflow_remesh`), `:275` (`operator(target_faces=int(op.get("target_faces", 1000)))` - only `target_faces`). Harness `crates/external-tools/tests/blender_quadriflow.rs:90` asserts `calls == [{"target_faces": target}]` and `:94-95` asserts no `seed`/`mode`.
- Hard failure, never a warning: `blender_asset.py:270-273` (missing operator), `:274-277` (exception), `:278-279` (`None` result), `:280-281` (non-`FINISHED`); the runner writes a failed-stage result and re-raises (`:513-525`), so nothing downgrades it.
- Fake-`bpy` regression: harness `blender_quadriflow.rs:33-96`, runner `:99-137`. Executed directly here with python3: all six modes (`success default missing raises cancelled none`) exit 0, including the absent-operator hard-fail.
- Tests + formatting without Blender: the six-mode harness run passes against a stubbed `bpy` (no Blender install); `rustfmt --edition 2024 --check crates/external-tools/tests/blender_quadriflow.rs` EXIT 0.

Verification gates run 2026-12-18 in worktree `tree/lane-codegen2-2026-12-18` with `CARGO_TARGET_DIR=/tmp/cargo-honkbox`: `cargo test --locked -p honkbox-external-tools --test blender_quadriflow` -> EXIT 0, 1 passed / 0 failed (`quadriflow_pins_the_shipped_operator_contract`; the embedded fake-`bpy` harness runs all six modes against a stubbed `bpy`, no live Blender install); `cargo fmt --all -- --check` -> EXIT 0. Note: the filter form `cargo test --locked -p honkbox-external-tools blender_quadriflow` exits 0 but matches 0 tests because the test function name does not contain `blender_quadriflow`; use `--test blender_quadriflow`. Not run: full `honkbox-external-tools` crate suite and clippy.
## Verified (2026-12-18)

- `cargo test --locked -p honkbox-external-tools --test blender_quadriflow` — EXIT 0 (1 passed; fake-`bpy` harness covers success/default/missing/raises/cancelled/none, no live Blender).
- `rustfmt --edition 2024 --check crates/external-tools/tests/blender_quadriflow.rs crates/external-tools/src/blender_assets.rs crates/external-tools/src/blender_assets/tests.rs` — EXIT 0.
