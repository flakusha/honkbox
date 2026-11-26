<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Blender retopology and optimization adapter

<!-- markdownlint-disable MD013 -->

**Status:** In Progress
**Priority:** high
**Effort:** Medium
**Epic:** epic-blender-assets
**Tags:** blender, retopology, mesh
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

## Context

**Pre-fix state:** the recipe called the non-existent
`bpy.ops.object.quadriflow`, caught `AttributeError`, warned that the stage was
skipped, and published an un-retopologized mesh as success. The addon probe
also listed the dead id, so capability advertisement contradicted the recipe.

**Landed on this branch (2026-11-27):**
`crates/external-tools/src/blender_asset.py` resolves
`bpy.ops.object.quadriflow_remesh(target_faces=…)` and raises `RecipeError`
when the operator is absent, fails, or does not return `FINISHED`.
`crates/external-tools/src/blender_addons.rs` probes the same operator id.
The public stage name remains `quadriflow`; no wire, DTO or manifest field
changes.

`quadriflow_failure_cannot_be_published_as_manifest_success` pins the
fail-closed contract. The ignored `a_real_quadriflow_retopologizes_and_records_provenance`
fixture uses Blender 4.5.15 LTS, exports the retopologized GLB, counts its
triangles, and checks the requested target, seed, recipe/tool versions and
base-mesh warning.

The named consumer remains loop-lore
`TASK-mesh-qa-and-repair-chain.md`: no silent backend failover, skipped
required stage or success asset on a failed run. Its Blender bridge already
probes `quadriflow_remesh`.

Blender built-ins cover the requested correction and coarse optimization;
external/native candidates stay research until another named consumer and a
pinned fixture require them. No second tool or generic DCC framework is added.

## Change

- Call `bpy.ops.object.quadriflow_remesh(target_faces=…)` from the recipe,
  keeping the same `target_faces` semantics and the same deterministic
  `seed`/version recording. The public stage name stays `quadriflow`; no
  wire, DTO or manifest field changes.

- When the operator is absent, fail the job with a named terminal status.
  A skipped stage must not produce a success manifest, a success artifact or
  a `done` terminal record — the recipe raises instead of warning, and the
  route publishes only the failed terminal record.

- Probe `object.quadriflow_remesh` instead of the dead id, so the capability
  row reports the operator the recipe actually invokes.

- Evaluate the retopology/optimization adapter options against one pinned
  fixture and one named consumer, and record the verdict in the ticket:

  - Blender `quadriflow_remesh` (built-in, GPL Blender as an external
    process, no new dependency);

  - Blender `decimate`/`voxel_remesh` for coarse optimization;
  - external candidates (`meshoptimizer`, `gltf-transform` — both MIT, see
    `.tmp/research/shaders-materials-uiux-asset-pipeline-2026-11-20.md` and
    `.tmp/research/product-licenses-include-vs-api-2026-11-20.md`).
  External and native candidates stay research until a named consumer and a
  pinned fixture exist; this ticket does not add a tool.

- Keep the existing ownership split: honkbox owns discovery, the closed
  recipe profile, admission, supervision, cancellation, artifact identity and
  manifest-last publication; loop-lore owns intent, approval, asset identity
  and retry policy.

## Adapter verdict

- **Blender 4.5.15 LTS (`quadriflow_remesh`, GPL-3.0-or-later):** selected for
  loop-lore `TASK-mesh-qa-and-repair-chain`. Smallest acceptance: the pinned
  cube fixture exports a GLB with a different triangle count and a manifest
  echoing `target_faces`, seed, recipe version and Blender version.
- **Blender 4.5.15 LTS (`decimate`/`voxel_remesh`, GPL-3.0-or-later):**
  retained for coarse optimization, not a replacement for QuadriFlow. No new
  consumer or fixture is claimed.
- **meshoptimizer (MIT):** version not pinned; no named consumer or fixture.
  Research only.
- **gltf-transform (MIT):** version not pinned; no named consumer or fixture.
  Research only.

## Acceptance criteria

- [ ] The recipe calls `quadriflow_remesh`; the operator id `object.quadriflow`
      appears nowhere in the source, and the probe baseline lists the same
      operator the recipe invokes.

- [ ] A Blender build without the operator produces a named failure status and
      no success manifest, no success artifact and no `done` record; the
      previous "stage skipped" success path is gone.

- [ ] A Blender build with the operator retopologizes to a measurably
      different face count on the pinned fixture, and the manifest records the
      requested `target_faces`, the seed and the Blender/addon versions.

- [ ] The automatic-retopology output keeps its base-mesh warning; no
      hero-character deformation rig is implied.

- [ ] The pinned fixture fails closed when the stage cannot run (missing
      operator, timeout, cancel between stages), and a cancelled run leaves no
      orphan Blender process and releases its lease.

- [ ] The adapter evaluation names, for each candidate, the named consumer,
      the exact pinned tool version, the license and the smallest observable
      acceptance, and states explicitly which candidates stay research.

- [ ] `cargo test --locked -p honkbox-external-tools`,
      `cargo test --locked -p honkbox-server --test blender_jobs` and
      `bun run codegen:check` pass; the live-Blender fixture stays opt-in.

- [ ] The epic and the Blender tickets state the corrected operator, the
      fail-closed rule and the remaining open items; no ticket is duplicated.

## Dependencies and relations

- Epic: `epic-blender-assets.md`.
- Sibling: `TASK-blender-bake-extended-maps.md` (the route-side
  `bake-manifest.json` sidecar and the per-map bake-pass proof are the same
  class of gap: the public contract is ahead of what the route publishes).

- Consumer: loop-lore `.plan/tickets/TASK-mesh-qa-and-repair-chain.md`.
- Reuse: `FEAT-blender-job-route.md`, `FEAT-blender-asset-preflight.md`,
  `TASK-blender-addon-capability-probe.md`, `TASK-process-supervisor.md`,
  the external-tool registry, the artifact store and the manifest-last
  publication in `routes/blender_exec.rs`.

## Non-goals

No new job kind, no second run ledger, no generic DCC framework, no raw
script/command proxy, no engine-specific honkbox route. No new external
tool, no add-on shipping, no native `.blend`/`.spp`/`.kra` round-trip, no
lossless native project overwrite, no promise of byte-identical meshes
across Blender versions. Retopology remains a base mesh.

## Verification

- `blender_jobs` integration target: 212 passed, including fail-closed stage
  conversion and completion-manifest tests.
- `bun run codegen:check`: generated TypeScript and OpenAPI are current.
- Live Blender retopology remains opt-in and was not claimed by this adapter
  evaluation.
