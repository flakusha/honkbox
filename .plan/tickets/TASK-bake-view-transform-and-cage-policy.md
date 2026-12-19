<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Record the view transform, display device and cage settings of a bake

<!-- markdownlint-disable MD013 MD034 -->

Status: in progress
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

- [x] Every bake records `view_transform`, `display_device` and the cage/ray settings used.
- [x] The recipe pins `Standard` for PBR maps, asserted by a fixture.
- [x] A requested map whose bake pass is absent from the pinned build is refused pre-flight with a named error.
- [x] The existing per-map role/colorspace manifest fields are unchanged (no rename, no second manifest).
- [x] The ticket records which Blender patch version OD-29 pinned; no version is invented here.

## Non-goals

- No new bake pass, no UV/atlas threshold (OD-23), no decimation, no second Blender recipe profile.

## Outcome

The recipe (`blender_asset.py`) sets `scene.view_settings.view_transform = "Standard"` and
`display_device = "sRGB"` before every bake and records what it used; each baked map artifact in
`bake-manifest.json` carries an additive `view` block (`view_transform`, `display_device`, `use_cage`,
`ray_distance`). `RECIPE_VERSION` bumps `1` -> `2` because the recipe bytes changed. The Rust pre-flight
resolves every requested `BakeMap` against a `recipe_bake_pass` table kept in lockstep with the recipe's
`BAKE_TYPES` (drift asserted by a test); a pass-less request is refused before any process starts with the
named error `no bake pass for map "<name>" in the pinned recipe build`. Existing role/colorspace fields are
unchanged (additive serde-defaulted `view` field only).

OD-29 record: **no Blender patch version is pinned** — OD-29 remains open, so this ticket pins and invents
no version; the deterministic settings (CPU Cycles, 1 sample, no denoising, Standard transform) are
version-independent recipe pins, and the opt-in live-Blender fixtures cover a real install when provided.

## Verified (2026-12-13)

- `cargo fmt --all -- --check` — EXIT 0.
- `cargo test --locked -p honkbox-external-tools blender_assets` — EXIT 0 (18 passed, 2 ignored).
- `cargo test --locked -p honkbox-external-tools` — EXIT 0 (210 passed, 13 ignored).
- `cargo clippy --locked -p honkbox-external-tools --all-targets -- -D warnings` — EXIT 0.
- `cargo test --locked -p honkbox-server --test blender_jobs` — EXIT 0 (484 passed, 1 ignored, 0 failed; the
  integration suite links the full bin unittest set; build 26m23s).
- `bun run plan:index:validate` EXIT 0; `bun run docs:check` EXIT 0; `bun run audit:plan-refs` EXIT 0 after
  regenerating the gitignored `.plan/` index artifacts (pre-existing advisory drift unchanged).
- NOT RUN GREEN — environment only: `bun run test:server` EXIT 101 at the first test binary
  (`validator_properties`) link — `collect2: fatal error: ld terminated with signal 7 [Bus error]` on the
  zram `/tmp` (known host issue; no test executed, no code failure). `bun run codegen:check` EXIT 101 with
  `No space left on device (os error 28)` after the server build filled zram `/tmp` to 100% (this lane makes
  no api-types change, so no gen drift exists). Both gates are owed on a disk-backed target dir; Status
  stays in-progress for that reason.

## Focused re-check (2026-12-18)

- `cargo test --locked -p honkbox-external-tools blender_assets` — EXIT 0 (19 passed, 2 ignored; includes
  the per-map view-settings, result-without-view lineage, recipe-bake-pass drift, and pre-flight rejection
  tests).
- Still owed, not run in this light-gate lane: `cargo test --locked -p honkbox-server --test blender_jobs`,
  `bun run test:server`, `bun run codegen:check`. Status remains in-progress until those pass.
