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

- [x] A bundle whose manifest carries `units`, `up_axis`, `origin`, `lod_set`,
  `provenance` and `animation_readiness` validates (one fixture).
- [x] A bundle written before those fields existed still validates (one
  fixture).
- [x] The verifier still fails whole on a bad value in one of the new fields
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


## Metadata contract decisions (2026-12-19)

The scope doc `.tmp/intercom/NEXT-SCOPE-wave15-2026-12-19.md` does not exist in
the dev checkout or this worktree, so the ticket text is the contract and the
shapes below are the narrowest defensible ones. All six fields are optional;
an absent key means unknown, never a zero-filled default, and `null` reads as
absent. `ENGINE_BUNDLE_SCHEMA_VERSION` stays 1 so a pre-metadata bundle still
verifies; `#[serde(deny_unknown_fields)]` still makes an *older* reader refuse
a *newer* manifest, which is unavoidable without a second schema.

- `units`: `Option<String>`. Conventional tokens are `meters` (glTF default),
  `centimeters`, `millimeters`, `inches`; importers own the conversion table,
  so an unknown token is preserved verbatim. The verifier rejects only an
  empty/whitespace-only value.
- `up_axis`: `Option<EngineBundleUpAxis>` = `y_up` | `z_up` (glTF/Godot/Bevy
  vs Blender/OpenSCAD). Closed set; any other value is refused at parse time.
- `origin`: `Option<EngineBundleOrigin { x, y, z: f64 }>`, in `units` and
  against `up_axis`. `None` is not the zero triple. `f64` costs the manifest
  its `Eq` derive (now `PartialEq` only); no other type changed.
- `lod_set`: `Option<EngineBundleLodSetRef { manifest_version, name, sha256 }>`
  pointing at the versioned `LodSet` fragment beside the manifest
  (`crates/external-tools/src/lod.rs:14-17`). The writer folds the fragment
  into its manifest/file bijection; the verifier re-hashes it from disk and
  counts it in `EngineBundleReport::files_checked`.
- `provenance`: `Option<EngineBundleProvenance { source_sha256: Option<String>,
  toolchain: Vec<String> }>`. At least one member must be present; digests
  must be 64 lowercase hex; toolchain entries must be non-empty. The source is
  not shipped, so its digest cannot be re-hashed (recorded as a claim).
- `animation_readiness`: `Option<EngineBundleAnimationReadiness>` =
  `static` | `rigged` | `animated`. Cross-check: `static` contradicts a GLB
  that lists `KHR_animation_pointer`.

Verifier rejections (all fail the bundle whole): empty `units`; `lod_set`
version 0, unsafe name, malformed digest, missing fragment, or digest/file
mismatch; empty provenance; malformed provenance digest; empty toolchain
entry; `static` readiness with `KHR_animation_pointer`. No engine SDK, build
command or MCP concept was added, and no field was renamed.


## Verified (2026-12-19)

- `cargo fmt --all -- --check`: EXIT 0 (workspace, worktree).
- `cargo test --locked -p honkbox-api-types`: EXIT 0, 61 passed / 0 failed
  (2 suites); it regenerated `packages/web-ui/src/gen/api-types.ts` (the six
  fields as `?: … | null`, plus the five new type declarations).
- `cargo check --locked -p honkbox-server --test engine_bundle_verify`: EXIT 0
  (the test target, both test files and the inline module tests type-check).
- `bun run plan:index:validate`: EXIT 0 (34 epics / 553 tickets).
- `bun run docs:check`: EXIT 0 (31 files, links ok).

Fixtures added in `crates/server/tests/engine_bundle_verify.rs`:
`manifest_with_engine_metadata_verifies` (all six fields round-trip and
verify; 3 files checked), `manifest_written_before_metadata_fields_still_verifies`
(a hand-written pre-metadata manifest verifies, all six parse as `None` and
re-serialize absent), `bad_metadata_value_fails_verification_whole` (empty
units → `Metadata`; `x_up` → parse error; LOD digest mismatch →
`ChecksumMismatch`; malformed provenance digest → `Metadata`).


## Owed gates (2026-12-19)

- `cargo test --locked -p honkbox-server --test engine_bundle_verify`: EXIT
  101, could not compile the `honkbox-server` bin `honkbox` at this base:
  `crates/server/src/routes/downloads.rs:97` cannot find
  `crate::downloads::bootstrap::ERROR_CODE_MIXED_REQUEST`, and
  `DownloadRequest` initializers at `crates/server/src/downloads/bootstrap.rs:306`
  and `crates/server/src/routes/model_catalog_search.rs:540` miss `profile`.
  Not this lane's files (per assignment, handled elsewhere); no test in this
  file has been executed yet.
- `gltf-transform validate` (opt-in `#[ignore]` test) and
  `godot --headless --import`: external binaries not run here.
- `bun run check` and the full `cargo test -p honkbox-server`: not run in this
  lane by assignment.

Status stays `in-progress`: the acceptance fixtures are written but not yet
executed, and the ticket's own Verification commands are not green.


## Review fixes (2026-12-20)

Reviewer verdict `.tmp/intercom/REVIEW-engine-bundle-2026-12-19.md` asked for
four fixes; all are in, uncommitted in the lane worktree.

- Generated TS: after the ts-rs export the file is now run through the
  pipeline's normalizer (`bunx dprint fmt packages/web-ui/src/gen/api-types.ts`,
  the same step as `codegen:check`'s `dprint fmt packages/web-ui/src/gen`).
  `bunx dprint check packages/web-ui/src/gen/api-types.ts` EXIT 0 and the
  scoped numstat is `71 1 packages/web-ui/src/gen/api-types.ts` (was 13,788
  changed lines of raw output).
- `origin` finiteness: `validate_metadata` now rejects a non-finite component
  by name (`origin (NaN, 0, 0) is not finite`) and `write_bundle` calls
  `validate_metadata` before writing, so a manifest that could never verify
  (serde_json turns NaN/Infinity into `null`) is refused up front. The DTO doc
  states the rule. Test `writer_refuses_invalid_metadata` covers NaN,
  ±Infinity and an empty provenance, and asserts a refused write creates
  nothing.
- GLB cross-check: `verify_bundle` now parses the GLB JSON chunk's
  `extensionsUsed` (`glb_extensions`) when `animation_readiness` is `static`,
  so an extension present only inside the GLB is caught, not just the
  manifest-declared list (which `validate_metadata` still checks for the
  writer). Test `static_readiness_contradicts_animation_pointer` covers both.
- Extra fixtures in `metadata_field_edges_are_refused`: `lod_set` version 0,
  unsafe name, malformed digest, missing fragment, empty provenance toolchain
  entry, and an unknown `animation_readiness` wire value (parse error).
- Wording: the `units` doc now says an absent value means unknown (not zero,
  not an implied unit); an importer MAY fall back to glTF's metres but the
  manifest does not imply it.

Re-run gates: `cargo fmt --all -- --check` EXIT 0; `cargo test --locked -p
honkbox-api-types` EXIT 0 (61 passed / 0 failed); `cargo check --locked -p
honkbox-server --test engine_bundle_verify` EXIT 0; `bunx dprint check
packages/web-ui/src/gen/api-types.ts` EXIT 0; `bun run plan:index:validate`
EXIT 0 (34 epics / 553 tickets); `bun run docs:check` EXIT 0 (31 files). The
`--test engine_bundle_verify` RUN remains owed to the base bin breakage.

## Landing gates (2026-12-20)

Committed on `lane/wave15-2026-12-19` as `91b312f5` (follow-up `4e24a412`), rebased onto master `c240d29d`.

- Acceptance fixtures, run by name: `manifest_with_engine_metadata_verifies` EXIT 0; `manifest_written_before_metadata_fields_still_verifies` EXIT 0; `bad_metadata_value_fails_verification_whole` EXIT 0 (the three boxes above are now ticked).
- `cargo test --locked -p honkbox-server --test engine_bundle_verify`: EXIT 0, 17 passed / 2 ignored.
- `cargo test --locked -p honkbox-api-types`: EXIT 0, 61 passed. It regenerates raw TS; `bunx dprint fmt` restores exactly the committed file (`git diff --exit-code` clean) and `dprint check` EXIT 0.
- `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings`: EXIT 0.
- `cargo fmt --all -- --check`: EXIT 0. `bun run plan:index:validate`: EXIT 0. `bun run docs:check`: EXIT 0.

Still Owed: `gltf-transform inspect/validate` and `godot --headless --import` (external binaries not available), `bun run check`, and the full `cargo test --locked -p honkbox-server`. Status stays `in-progress`.

## Wave-15 verification (2026-12-20)

Worktree `tree/lane-wave15-2026-12-19`, shared target dir `/tmp/honkbox/cargo`.
External binaries: `godot` PRESENT (`/usr/bin/godot`, 4.8.stable.gentoo);
`gltf-transform` ABSENT.

- `cargo test --locked -p honkbox-server --bin honkbox engine_bundle`: EXIT 0,
  7 passed / 1 ignored / 767 filtered out.
- `cargo test --locked -p honkbox-server --test engine_bundle_verify`: EXIT 0,
  17 passed / 2 ignored.
- `live_godot_headless_import` (opt-in `#[ignore]`, run with `--ignored
  --exact`): EXIT 0, 1 passed / 18 filtered out. The real `godot --headless
  --path <proj> --import` over the synthetic Godot-profile bundle succeeded
  (Godot 4.8.stable.gentoo).
- `cargo test --locked -p honkbox-server` (full crate): EXIT 101. Two
  nondeterministic failures, both `crates/server/tests/scene_spec_admission.rs:230`
  (`assert_no_jobs`: `GET /v1/jobs` returned one entry, expected none) in
  `a_parenting_cycle_is_a_named_400` and
  `a_non_finite_transform_is_a_named_400`. Rerunning that binary alone: EXIT
  0, 694 passed / 1 ignored. The binary compiles `jobs`/`jobs_registry` in via
  `#[path]`, so the assertion races other parallel tests on one shared
  registry; nothing in this slice (`engine_bundle.rs`, the verify test,
  `jobs_3d.rs`) registers a job. Attributed as pre-existing/nondeterministic,
  not slice-caused.
- `cargo test --locked -p honkbox-api-types`: EXIT 0, 61 passed / 0 failed.

BLOCKED:

- `gltf-transform inspect/validate <bundle.glb>`: binary absent
  (`command -v` empty), so the opt-in test would skip. Nothing installed or
  downloaded.
- Later cargo runs hit `rustc-LLVM ERROR: IO failure on output stream: No
  space left on device`; `df -h /tmp` = 85G used / 0 available (zram). Stopped
  per assignment, deleted nothing. Before that, one stale-artifact symptom:
  the server bin could not see the new manifest fields until `touch
  crates/api-types/src/api/jobs_3d.rs` forced a rebuild (file content
  unchanged).

Still owed: `gltf-transform inspect/validate`, `bun run check`. Status stays
`in-progress`.
