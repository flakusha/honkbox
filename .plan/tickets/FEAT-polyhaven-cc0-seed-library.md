# FEAT: PolyHaven CC0 texture/HDRI seed library

Status: In Progress
**Scope:** 3D/assets external-tool jobs and bundles: render-critique-loop, splat-turntable-job, model-bundle-validation, blender-rigging, polyhaven-cc0-seed-library
Priority: P3
Epic: epic-blender-assets
Owner: unassigned
Acceptance: curl + sha verified CC0 texture/HDRI seed packs land via jobs-bundle pattern; manifest records source + license.
Verification: `cargo test --locked -p honkbox-server`
Links: `.tmp/research/texture-creation-workflows.md` §3
Resources: per-test tmp dirs

## Change

- Download PolyHaven CC0 textures/HDRIs with sha verification into `<data_dir>/models`/assets.
- Record source URL + CC0 license in artifact manifest.
- No license-gating in app scope; operator/company responsibility.
