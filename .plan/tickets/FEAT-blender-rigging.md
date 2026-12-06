# FEAT: Blender rigging and skinning jobs

Status: Done
**Scope:** 3D/assets external-tool jobs and bundles: render-critique-loop, splat-turntable-job, model-bundle-validation, blender-rigging, polyhaven-cc0-seed-library
Priority: P2
Epic: epic-blender-assets
Owner: unassigned
Acceptance: OSS-first rig jobs (Rigify metarig generation, automatic weights, high→low weight transfer) with bone/weight reports and a base-rig-only warning.
Verification: headless fixture: generate rig → auto-weights → transfer; `cargo test --locked -p honkbox-server`
Outcome: `crates/external-tools::blender_rigging` adds a closed stage vocabulary (Rigify metarig gated on a passing add-on probe, `ARMATURE_AUTO` weights, `VGROUP_WEIGHTS` transfer), an embedded headless Blender recipe, structural bone/weight/unweighted-vertex report checks, a mandatory base-rig-only warning, GPL subprocess-only license note and a hashed manifest. Fake-binary tests cover a valid report, rejection of unweighted meshes, Rigify probe gating and absent tool by name; live Blender test `#[ignore]`. Scoped tests 4 passed/1 ignored, clippy `-D warnings` and fmt clean. Server job route NOT wired or executed. Residual: real Rigify/weight-transfer fixture stays opt-in; no hero-character/animation-ready claim.
Links: `.tmp/research/ReviewedFullCycle-Blender-Rigging.md`
Resources: per-job temp `.blend` files; no shared Blender process

## Change

- Built-in APIs: `parent_set(type='ARMATURE_AUTO')`,
  `data_transfer(data_type='VGROUP_WEIGHTS')`, Rigify generator; probe Rigify
  before any paid face/retargeting addon.
- BlenRig 6 is free but GPL-3.0 — external process only. Mixamo Rig importer
  pins Blender 4.2 LTS (unsupported 5.5+).
- Assert bone names/count, zero unweighted vertices, preserved weight groups —
  not raw float equality across Blender versions.

## Acceptance detail

Automatic rigs are labelled base meshes: no hero-character or animation-ready
claim; shoulder/neck/face hand-tweaking remains the artist's job.

**Resolved:** 2026-12-06 registry-driven close: git issue db24bd3 (registry tip: 4b09e1b1 Konstantin Fedotov Close issue)
