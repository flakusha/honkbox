<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Record the view transform, display device and cage settings of a bake

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P2
Epic: epic-model-feedback
Owner: unassigned
Acceptance: every bake records `view_transform`, `display_device` and the cage/ray settings it used, the recipe pins `Standard` for PBR maps, and a pre-flight probe rejects a requested map whose bake pass is absent from the pinned Blender build.
Verification: `cargo test --locked -p honkbox-server --test blender_jobs`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/procedural-modeling-synthesis-2026-12-13.md` (T9), `.tmp/research/procedural-modeling-uncovered-items-2026-12-13.md` (UV/atlas metrics, map validation), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C28), `.plan/tickets/TASK-bake-job-contract.md` (done), `.plan/tickets/TASK-blender-bake-extended-maps.md` (Done — per-map role/colorspace manifest)
Resources: fake Blender recipe fixtures plus one opt-in live-Blender fixture; no GPU

## Context

`[FACT]` `TASK-blender-bake-extended-maps.md` is Done and owns the per-map role/colorspace manifest; this ticket
extends that manifest rather than reopening it. `[INFERENCE]` A PBR map baked under a filmic view transform is
wrong in a way no downstream consumer can detect from the pixels. `[UNKNOWN]` Which Blender patch version is
pinned is OD-29.

## Change

- Record `view_transform`, `display_device` and the cage/ray settings actually used, per map.
- Pin `Standard` for PBR maps.
- A pre-flight probe rejects a requested map whose bake pass does not exist in the pinned Blender build, with a
  named error rather than an unclassified Python exception.

## Acceptance criteria

- [ ] Every bake records `view_transform`, `display_device` and the cage/ray settings used.
- [ ] The recipe pins `Standard` for PBR maps, asserted by a fixture.
- [ ] A requested map whose bake pass is absent from the pinned build is refused pre-flight with a named error.
- [ ] The existing per-map role/colorspace manifest fields are unchanged (no rename, no second manifest).
- [ ] The ticket records which Blender patch version OD-29 pinned; no version is invented here.

## Non-goals

- No new bake pass, no UV/atlas threshold (OD-23), no decimation, no second Blender recipe profile.
