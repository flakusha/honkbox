# FEAT: Engine-agnostic export bundles

Status: in progress
Priority: P2
Epic: epic-game-engine-export
Owner: unassigned
Acceptance: a versioned glTF/texture bundle with checksums and an explicit extension allowlist, consumable by loop-lore's Godot/Bevy/Ren'Py export tiers.
Verification: `gltf-transform inspect/validate <bundle.glb>`, `bun run check`, `cargo test --locked -p honkbox-server`
Links: `.tmp/research/ReviewedFullCycle-GameEngines.md`
Resources: per-test bundle dirs; no shared glTF cache

## Change

- Package outputs from `FEAT-blender-asset-preflight`: GLB + PBR maps + rigs/
  animations + splat files + manifest with asset/engine versions and hashes.
- Hard-gate the glTF extension allowlist (no Draco/meshopt/
  `KHR_animation_pointer`/`KHR_gaussian_splatting` for the Bevy profile);
  splats ride web/Godot profiles only.
- DTO for bundle request/result in `crates/api-types`; regenerate TS/OpenAPI.
- Extend `EngineBundleManifest` **additively** with `units`, `up_axis`,
  `origin`, an `lod_set` reference, `provenance` and `animation_readiness`,
  following the versioned-fragment-beside pattern of
  `crates/external-tools/src/lod.rs:14-17`; no field is renamed and no second
  manifest schema appears.

## Acceptance detail

No engine SDK, engine build command, or MCP concept in honkbox code or DTOs.
Godot headless import is demonstrated externally with `godot --headless
--path <proj> --import`; loop-lore owns export profiles and MCP calls.

- [ ] A bundle whose manifest carries `units`, `up_axis`, `origin`, `lod_set`,
  `provenance` and `animation_readiness` validates (one fixture).
- [ ] A bundle written before those fields existed still validates (one
  fixture).
- [ ] The verifier still fails whole on a bad value in one of the new fields
  (one fixture).

## OpenSCAD producer addendum (2026-11-26)

`FEAT-openscad-parametric-prop-jobs.md` is the typed mesh producer for
code-authored props. Its STL artifact and manifest may feed this bundle after
mesh QA and Blender processing; it does not create a second bundle schema or
claim engine import. Loop-lore consumer record:
`.plan/tickets/TASK-openscad-parametric-render-via-cli-allowlist.md`.

## Outcome

Written, UNVERIFIED (no build/test by operator order). Additive only:
`EngineBundleProfile`/`EngineBundleManifest` (+ file/glb/texture/role/
colorspace/report types, `ENGINE_BUNDLE_SCHEMA_VERSION = 1`) in
`crates/api-types/src/api/jobs_3d.rs` (+ 8 `export_ts` decl lines, the TS
pin); `crates/server/src/engine_bundle.rs` writer (`write_bundle`: name
allowlist, manifest-bijection, byte-vs-manifest SHA-256, `.part`+fsync+
rename, manifest last) + verifier (`verify_bundle`: schema, Bevy
extension/splat deny, GLB header gate, full re-hash) with inline tests and
one `#[ignore]` opt-in `gltf-transform validate` test. No routes, no engine
SDK, no GDScript. Verify with: `cargo test --locked -p honkbox-api-types`
(regenerates `packages/web-ui/src/gen/api-types.ts`; committed TS is stale
until then), `cargo test --locked -p honkbox-server --bin honkbox
engine_bundle`, `bun run check`, `bun run codegen:check`. Risks: synthetic
GLB unseen by `gltf-transform`/the container walk; `export_ts` drift until
the api-types tests run; minimal-GLB acceptance by external validators is
assumed, not observed.
