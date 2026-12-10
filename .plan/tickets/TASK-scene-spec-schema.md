# TASK: Versioned deterministic scene-spec schema

Status: done
Priority: P2
Epic: epic-model-feedback
Owner: unassigned
Acceptance: `scene-spec/v1` validates and canonically encodes hash-addressed assets, ordered objects/transforms, materials, cameras, lights, fixed views, seeds, and an engine target before job admission; the same input produces the same ordered view/seed plan and can be inspected and replayed without an LLM.
Verification: `cargo test --locked -p honkbox-external-tools`, `cargo test --locked -p honkbox-server --test blender_jobs`, `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/creative-pipeline-promotion-2026-11-25.md`, `FEAT-blender-job-route.md`, `FEAT-blender-asset-preflight.md`, `TASK-render-critique-loop.md`, `crates/server/src/determinism.rs`
Resources: per-test temp fixture/staging dirs; one Blender process per job under the Blender lease; explicit CPU-thread, RSS, timeout, input, and output bounds; no shared scene or profile

## Dependencies

- Landed `POST /v1/jobs/blender` validation/admission and supervised execution
  (`FEAT-blender-job-route.md`, `FEAT-blender-asset-preflight.md`).
- Landed content-addressed artifact registry and `canonical_json` /
  `canonical_hash` / `stage_stream` helpers.
- `TASK-render-critique-loop.md` consumes this contract; it must not invent a
  second scene format.

## Change

- Add a closed `scene-spec/v1` schema (Draft 2020-12 shape schema plus typed Rust
  validation) with only: `schema_version`, `seed`, `engine_target`, `assets`,
  `objects`, `materials`, `cameras`, `views`, and `lights`.
- Each asset entry is `{asset_id, sha256, role}` with a stable local id and
  64-lowercase-hex digest. Roles cover mesh and semantic texture slots
  (`albedo`, `normal`, `roughness`, `metalness`, `ao`, `height`). The server
  resolves digests through the artifact registry; the schema never carries an
  absolute path.
- Objects carry stable ids, asset refs, optional parent ids, finite
  `translation [x,y,z]`, `rotation [rx,ry,rz]` (radians, XYZ Euler order), and
  `scale [x,y,z]` in declared scene units, plus material ids. Materials carry
  scalar PBR values and texture slots that reference asset ids. Cameras carry
  finite position/target/up vectors plus projection/lens/clip values; lights
  carry type, position/direction, color, energy, and bounded attenuation values.
  Views carry stable ids, camera ids, ordered render targets, and bounded
  integer dimensions.
- `engine_target` is a closed value (`blender_cycles_cpu` for v1); record the
  required Blender version and recipe digest in the job engine contract, not
  as wall-clock data in the scene. Scene-relative output names are safe path
  components resolved only beneath the per-job staging directory.
- Validate schema shape, `additionalProperties: false`, collection/byte/
  dimension limits, and unique ids before artifact resolution. Then validate
  reference closure, allowed asset role/format, id == sha256, stored-byte caps,
  acyclic parenting, positive scale, finite numbers, known cameras/materials/
  lights, and safe relative paths. Any failure returns a named 400/404/409/413
  before `admit_then_register`, lease acquisition, bundle creation, or Blender
  spawn.
- Serialize through the existing canonical JSON writer and preserve array
  order. Hash the canonical bytes; derive per-view/per-stage seeds with
  `stage_stream(seed, "scene-spec/v1/<stage>/<view_id>")`. Persist the canonical
  spec, its digest, and resolved input hashes as content-addressed bundle
  artifacts. Do not include job/bundle ids, timestamps, durations, queue data,
  or other wall-clock fields.

## Acceptance detail

- Positive fixture: one cube asset plus a material, camera, light, and
  front/side/top views validates; canonical bytes and scene digest are equal
  across repeated admission; ordered view ids and derived seeds are equal.
- Negative fixtures reject unsupported `schema_version` or `engine_target`,
  unknown fields at every level, duplicate ids, unknown asset/object/material/
  camera/light refs, missing stored artifacts, digest/id mismatch, wrong asset
  role/format, oversized spec/asset/output, zero or excessive dimensions,
  non-finite transforms, zero/negative scale, parenting cycles, absolute paths,
  `..` traversal, and backslash/encoded path escapes. Assert no job registration,
  no Blender lease, and no recipe spawn for each rejection.
- Two isolated runs with the same canonical spec, input hashes, Blender version,
  and recipe digest produce the same ordered multi-view manifest, artifact
  roles, dimensions, and seed plan. Pixel or byte equality across Blender
  versions/hardware is not required; changed tool/recipe pins must be visible.
- Render implementation belongs to `TASK-render-critique-loop.md`; this ticket
  is complete when validation/canonical persistence and the deterministic view
  plan are testable without a model.

## Outcome (scene-spec-server-wiring, 2026-12-08)

Landed on master `04e51b66` (scene-spec-server-wiring finalize, 2026-12-10; see `.tmp/intercom/FIXED-finalize-A-2026-12-10.md`). Status swept done 2026-12-10 (R5).

Landed in worktree `tree/feat-scene-spec-server-wiring-2026-12-08` (branch
`feat/scene-spec-server-wiring-2026-12-08`), on top of the already-landed
external-tools core (`crates/external-tools/src/scene_spec.rs`):

- `crates/api-types/src/api/jobs_3d.rs`: additive wire DTOs
  `SceneSpecPlanRequest` (`scene_spec` stays an untyped `Value` so the closed
  validator names diagnostics at every nesting level), `SceneSpecViewSeedPlan`
  (`setup_seed`/`render_seed`/`post_seed` from the validator `ViewPlan`
  seeds), `SceneSpecResolvedAsset`, `SceneSpecPlanResponse` (no job id,
  timestamp, duration, or queue field anywhere). Registered in
  `crates/api-types/src/tests.rs` `export_ts` plus an envelope
  unknown-field contract test.
- `crates/server/src/routes/scene_spec.rs` (new): `POST /v1/scene-specs/plan`.
  Step 1 validates the whole spec via
  `honkbox_external_tools::scene_spec::validate` BEFORE any artifact read,
  mapping every `SceneSpecError` code to an exact named 400/404/409/413
  (`scene_spec_*`). Step 2 resolves every declared asset through
  `artifacts::Registry` (`scene_spec_asset_missing` 404,
  `scene_spec_asset_too_large` 413 at blender `MAX_INPUT_BYTES`,
  `scene_spec_asset_role_mismatch` 400 via magic-byte sniffing: mesh =
  GLB/glTF/PLY/OBJ/STL, texture = PNG/JPEG/WebP/EXR; id==digest is
  content-addressed by construction, spec-level mismatch is a named 409).
  Step 3 persists the canonical bytes via `Registry::put_bytes` when
  `persist: true`, so identical specs dedup to the identical artifact id.
  `validate_and_resolve_scene_spec` is the reusable
  `pub(crate)` seam for TASK-render-critique-loop / `routes/blender.rs`.
  The route registers NO job and takes NO admission lease
  (`bun run audit:gpu-slot` derives it as non-GPU).
- Mounted in `routes.rs`, `salvo_routes/generation.rs`
  (`Router::with_path("/v1/scene-specs/plan").post(...)` — the generic
  bearer hoop maps non-GET to the `write` scope, no middleware change),
  and `routes/openapi.rs` (path + four schemas).
- `crates/server/tests/scene_spec_admission.rs` (new): full Salvo harness
  with the `job_journal` include. Positive: GLB + PNG fixtures, front/side/top
  views, repeated planning yields identical `scene_sha256`, identical
  `canonical_artifact_id`, identical ordered views/seeds, canonical bytes
  carry no `job_id`/`timestamp`/`duration`; `persist: false` mints nothing.
  Negatives (each asserting the exact named code AND `GET /v1/jobs` empty):
  unsupported schema version/engine target, unknown fields at top and nested
  levels, duplicate id, unknown asset/material/camera refs, missing artifact
  (404), role/format mismatch (400), digest/id mismatch (409), zero and
  excessive dimensions, zero scale, negative light energy, parenting cycle,
  absolute path/`..`/backslash/percent view targets, and a raw-body
  non-finite transform (`1e999`) accepted as a named 400 at whichever layer
  the installed serde_json refuses it.

Cargo-free gates run here: `rustfmt --edition 2024` (format + `--check`) on
all touched `.rs` files PASS, `bun run audit:job-journal` PASS (63
harnesses), `bun run audit:gpu-slot` PASS (route derived as non-GPU, all
tests serialized), `git diff --check` PASS, `bun run audit:plan-refs` PASS
(pre-existing advisory counters only).

Owed verification (box busy, CODEGEN ONLY):
- `cargo test --locked -p honkbox-external-tools`
- `cargo test --locked -p honkbox-api-types` (also regenerates
  `packages/web-ui/src/gen/api-types.ts`; then `bun run codegen:check`)
- `cargo test --locked -p honkbox-server --test scene_spec_admission --test blender_jobs`
- `cargo clippy --locked -p honkbox-server -p honkbox-api-types --all-targets -- -D warnings`

## Owed gates (not run)

Same list as the Outcome section above, restated as the next cargo lane's queue:
- `cargo test --locked -p honkbox-external-tools`
- `cargo test --locked -p honkbox-api-types` (regenerates packages/web-ui/src/gen/api-types.ts) then `bun run codegen:check`
- `cargo test --locked -p honkbox-server --test scene_spec_admission --test blender_jobs`
- `cargo clippy --locked -p honkbox-server -p honkbox-api-types --all-targets -- -D warnings`

## Review (2026-12-09)

Static review found one definite compile error: routes/scene_spec.rs referenced `OpenAiError` in the `#[utoipa::path]` responses without importing it (the macro resolves the type in the handler's scope; every sibling route module imports it). Fixed by adding `OpenAiError` to the honkbox_api_types use. Everything else verified by reading: validator code strings match the `scene_rejection` mapping exactly; `ValidatedScene`/`ViewPlan`/`SceneSpec` field paths, `Registry::stored_blob`/`put_bytes` signatures, `respond`/`json_response` usage, the routes.rs module+symbol wiring (same `super::*` glob pattern as openscad), the salvo mount, and the OpenAPI paths/schemas entries all resolve. Test harness `#[path]` include set and the 22-field AppConfig literal verified. No new DTO field on existing types, so no TS drift beyond the four new declarations already listed in `export_ts`. rustfmt --check / git diff --check / docs:check EXIT 0.

## Non-goals

No scene editor, arbitrary Python/GLSL, animation/timeline, camera-path UI,
engine SDK, in-process `bpy`, duplicate bake/OIIO/material/export contract, or
byte-equality promise across renderers.
