<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# BUG: Blender QuadriFlow stage silently skips on missing operator

**Status:** In Progress
**Priority:** high
**Effort:** Medium
**Epic:** epic-blender-assets
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

Reproduction: crates/external-tools/src/blender_asset.py calls object.quadriflow_remesh, but Blender 4.5 exposes bpy.ops.object.quadriflow_remesh. The AttributeError is caught by the stage wrapper and converted to a warning, so a required quadriflow stage reports success without retopology. Acceptance: invoke bpy.ops.object.quadriflow_remesh with deterministic seed after activating the target object; a missing or non-pollable required operator is a hard stage failure; optional degradation remains explicit only where the stage contract says optional. Add a deterministic regression test with a fake bpy module that proves the correct operator is called and absence hard-fails. Research: ../loop-lore/.tmp/research/dcc-closed-loop-honkbox-2026-11-25.md (H-DCC1).

**Context:**

The Blender asset recipe is the single owner of stage execution. Correct the operator at that seam and prove the stage cannot silently degrade; do not patch loop-lore callers or add a second retopology path.

**Acceptance Criteria:**

- [ ] Recipe invokes `bpy.ops.object.quadriflow_remesh(target_faces=…)` on the object the recipe stage already prepared; the operator takes only `target_faces` (no seed, mode or selection kwargs — corrected 2026-12-17 to the shipped contract).
- [ ] A missing operator, an operator exception, a non-`FINISHED` result set or a `None` result on a required stage raises a hard `RecipeError`; the wrapper cannot convert that failure into a successful warning.
- [ ] Fake-`bpy` regression proves the correct operator call and hard-fails when the operator is absent.
- [ ] Targeted external-tools tests and formatting pass without requiring a live Blender install.
