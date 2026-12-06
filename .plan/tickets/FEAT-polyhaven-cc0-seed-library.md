# FEAT: PolyHaven CC0 texture/HDRI seed library

Status: done
**Scope:** 3D/assets external-tool jobs and bundles: render-critique-loop, splat-turntable-job, model-bundle-validation, blender-rigging, polyhaven-cc0-seed-library
Priority: P3
Epic: epic-blender-assets
Owner: unassigned
Acceptance: curl + sha verified CC0 texture/HDRI seed packs land via jobs-bundle pattern; manifest records source + license.
Verification: `cargo test --locked -p honkbox-server`
Outcome: `crates/external-tools::polyhaven` fetches caller-pinned CC0 seeds through supervised `curl` into a `.part` file, verifies sha256 and a 128 MiB cap before promotion, and writes a manifest recording source URL, CC0-1.0 license claim, digest, curl version/license and exact argv. URLs are HTTPS-only and restricted to `PolyHaven` hosts; no discovery or license gating in app scope. Fake-binary tests cover promotion, digest mismatch cleanup, unsafe entries and absent tool by name; live network test `#[ignore]`. Scoped tests 4 passed/1 ignored, clippy `-D warnings` and fmt clean. No server route or generated file was touched.
Links: `.tmp/research/texture-creation-workflows.md` §3
Resources: per-test tmp dirs

## Change

- Download PolyHaven CC0 textures/HDRIs with sha verification into `<data_dir>/models`/assets.
- Record source URL + CC0 license in artifact manifest.
- No license-gating in app scope; operator/company responsibility.
