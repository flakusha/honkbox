# TASK: Model bundle validation gate

Status: Done
**Scope:** 3D/assets external-tool jobs and bundles: render-critique-loop, splat-turntable-job, model-bundle-validation, blender-rigging, polyhaven-cc0-seed-library
Priority: P2
Epic: epic-model-feedback
Owner: unassigned
Acceptance: exported GLB bundles are validated with `gltf-transform` against an explicit extension allowlist before being marked ready.
Verification: external `gltf-transform inspect/validate`; `bun run test:server`
Outcome: landed `model_bundle` in `crates/external-tools`: hash-reverified bundle manifest, structural GLB header/extension scan, Bevy-baseline allowlist with default-denied Draco/meshopt/splats, external `gltf-transform` version/inspect/validate sidecar with argv and license, and named failures before readiness. Fake-binary tests cover a valid bundle, extension rejection and opt-in, digest/GLB corruption and absent tool by name; live validator test `#[ignore]`. Scoped tests 146 passed/6 ignored (+5 integration), clippy `-D warnings` and fmt clean. No `Cargo.toml` dependency added; server work UNVERIFIED.
Links: `.tmp/research/ReviewedCreative-BakingModels.md`, `FEAT-game-engine-export-bundles.md`
Resources: per-test bundle dirs; no shared validator cache

## Change

- Run the validator as an external tool; record version and result in the
  job sidecar.
- Reject Draco/meshopt/`KHR_gaussian_splatting` unless explicitly allowlisted;
  keep Bevy extension allowlist as the baseline.
- Keep checksums and manifest as the single source of truth.

## Acceptance detail

A malformed or unsupported bundle fails with a named error before engine import;
no validator dependency enters `Cargo.toml`.

**Resolved:** 2026-12-06 registry-driven close: git issue cd2c1b4 (registry tip: 5eb08865 Konstantin Fedotov Close issue)
