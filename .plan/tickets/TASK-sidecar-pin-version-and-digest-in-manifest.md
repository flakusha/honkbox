<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Every adopted sidecar records its version and binary sha256

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P1
Epic: epic-external-tools
Owner: unassigned
Acceptance: each already-adopted sidecar's exact version and binary sha256 appear in the job manifest beside the artifact, the pinned unit is an immutable artefact rather than a floating tag, and no sidecar becomes a CI dependency.
Verification: `cargo test --locked -p honkbox-external-tools`, `cargo test --locked -p honkbox-server --test blender_jobs`, `bun run test:server`
Links: `.tmp/intercom/RESEARCH-procedural-modeling-followups-2026-12-13.md` (top-5 #4), `.tmp/research/procedural-modeling-io-sidecar-to-rust-2026-12-13.md` (§17 packaging), `.tmp/research/procedural-modeling-existing-solutions-and-plugins-2026-12-13.md` (§7.1, §8(a)), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C36), `crates/api-types/src/api/jobs_3d.rs:76-92`, `crates/external-tools/src/model_bundle.rs:215-295`, `.plan/tickets/TASK-model-bundle-validation.md:10`, `.plan/tickets/TASK-blender-retopology-and-optimization-adapter.md:89-92`
Resources: fake sidecar binaries with recorded digests; no real tool download in CI

## Context

`[FACT]` `jobs_3d.rs:76-92` already records Blender's version and `recipe_sha256`, and
`TASK-model-bundle-validation.md:10` records the external `gltf-transform` version — the missing half is the
**binary sha256** and coverage of every adopted sidecar. `[FACT]`
`TASK-blender-retopology-and-optimization-adapter.md:89-92` keeps meshoptimizer and gltf-transform research-only
("version not pinned; no named consumer or fixture"), so this ticket must **not** adopt gltfpack or any new
sidecar.

## Change

- Record each adopted sidecar's exact version plus its binary sha256 in the job manifest, next to the artifact.
- The pinned unit is an immutable artefact, never a floating tag.
- Sidecars are never a CI dependency: any test needing one stays `#[ignore]`d or tool-probe-gated, as
  `model_bundle.rs:215-295` already does.
- A sidecar failure maps onto existing named reject codes.

## Acceptance criteria

- [ ] Every adopted sidecar's exact version and binary sha256 appear in the job manifest beside the artifact.
- [ ] The pinned unit is an immutable artefact; a floating tag is refused.
- [ ] No sidecar becomes a CI dependency: a test needing one is `#[ignore]`d or tool-probe-gated.
- [ ] A sidecar failure maps onto an existing named reject code, not a new taxonomy.
- [ ] No `bitexact` claim is made for any sidecar path (`contract` at most).
- [ ] No new sidecar is adopted — in particular not gltfpack or meshoptimizer.

## Non-goals

- No new external tool, no installer or package manager, no pinned version for a research-only candidate.
