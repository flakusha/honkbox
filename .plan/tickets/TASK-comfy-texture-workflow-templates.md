# TASK: Curated ComfyUI texture workflow templates

Status: in-progress
Priority: P0
Epic: epic-comfyui-managed-runtime
Owner: unassigned
Acceptance: two pinned, versioned texture templates ship and emit map sets that pass PBR validation.
Verification: `bun run test:server`, `bun run codegen:check` (live-ComfyUI run opt-in/ignored)
Links: `.tmp/research/texture-creation-workflows.md` §4, `FEAT-comfyui-workflow-pipeline.md`, `TASK-material-map-validation.md`
Resources: per-test prompt IDs and temp output dirs; no shared ComfyUI queue state

## Change

- Depends on `FEAT-comfyui-workflow-pipeline.md` (template infra, 501s, lease).
  This ticket adds no infra — it ships the first two admin-installed templates:
  1. `texture-tileable-pbr`: text → seamlessly tiling PBR set (Patina nodes).
  2. `texture-image-to-pbr`: single image → baseColor/normal/rough/metal
     (Ubisoft CHORD nodes; Marigold/Lotus depth→normal fallback documented).
- Template hashes ride the pipeline manifest rule (workflows are code — only
  admin-installed templates); outputs feed the OIIO post-process ticket.

## Acceptance detail

- Both templates produce sets passing `TASK-material-map-validation.md` rules
  (required maps, matching dimensions, colorspace tags, recorded hashes).
- Unit tests mock ComfyUI HTTP; the live run is `ignored`, opt-in only.


## Note (2026-12-03)

Manifest shard landed (`crates/server/assets/comfy_workflows/templates.json`,
companion README and offline parse test). Weight pinning and live/PBR
validation remain unverified; status stays proposed/in_progress. Acceptance is
not claimed.

## Outcome

IN PROGRESS (2026-12-03) - shipped, not verified: nothing was built or run (operator order: no cargo commands); only `rustfmt`, `bun run format` and the static size/padding scripts ran. Live-ComfyUI and weight pinning stay unverified, so status is `in-progress`, not `done`.

- `crates/server/assets/comfy_workflows/templates.json`: two pinned, version `1` map-set templates replace the `image-to-pbr-chord` placeholder and its `UNKNOWN_CHORD` marker.
  - `texture-tileable-pbr`: `PatinaMaterialNode` -> five `SaveImage` maps (basecolor/albedo, normal, roughness, metalness, height). Authored against `Comfy-Org/ComfyUI` `91cc89caa2201433513ee155d4fda955d7347733` (`comfy_api_nodes/nodes_patina.py`): input names, toggles, output socket order. Patina is a partner API node (runs upstream through the Comfy.org proxy, billed per map) - documented in the README, not a local model.
  - `texture-image-to-pbr`: `LoadImage` -> `ChordLoadModel` + `ChordMaterialEstimation` -> four `SaveImage` maps, plus `ChordNormalToHeight` -> height. Authored against `ubisoft/ComfyUI-Chord` `53296391fe2cf7f3f370a5c6536dcb2177221257` (`nodes.py`). The checkpoint is an operator edit (`ckpt_name` placeholder `operator-set-chord-checkpoint`); no model file name is committed.
- `templates.lock.json` (new): canonical graph digest per template (`determinism::canonical_hash`) plus the source revisions above. Digests were computed off-repo with a scratch re-implementation of `canonical_json`; the test `texture_templates_are_pinned_map_sets` recomputes them through the real parser and fails if the lock is stale - run it first.
- Map-set contract (small schema extension, no new engine): a template output may carry `role` (`albedo|normal|rough|metal|ao|height|orm`). All outputs tagged or none, roles distinct, map outputs are PNG (`invalid template: unknown map role` / `map roles must cover every output` / `duplicate map role` at load).
- PBR validation reuses the landed rules (`honkbox_external_tools::texture_postprocess`): new tool-free `validate_map_set` (non-empty, distinct roles, colorspace claims, required roles left out) and `check_generated_map_set` (dimensions and probed bit depths agree); `run` now calls `validate_map_set` instead of its inline copy.
- `routes/apps/workflow_map_set.rs` (new) + `workflow_run.rs`: after download, a map-set template's outputs are probed from their PNG `IHDR` and checked before the manifest. Mismatch -> `502 pbr_map_set_mismatch`, files on disk but no manifest. Success -> per-row `role`, `colorspace` (role's), `width`, `height`, plus `pbr_map_set.missing_required_maps` (`["ao"]` for both templates: neither node estimates AO) and `bit_depth_unvalidated` (empty for PNG).
- Tests written, not run: `crates/external-tools/src/texture_postprocess/tests.rs` (+1 `generated_map_sets_follow_the_landed_rules`); `crates/server/tests/comfy_workflows.rs` (fake now scripted per request: `Script`, `fixture_with_script`; +4 `texture_templates_are_pinned_map_sets`, `map_roles_must_be_known_complete_and_distinct`, `map_set_outputs_pass_pbr_validation_into_the_bundle`, `mismatched_map_dimensions_never_publish_a_bundle`; `curated_manifest_shard_is_valid_offline` now expects five templates and one `UNKNOWN` marker). `live_chord_map_set_passes_pbr_validation` is the opt-in live run (`#[ignore]`; needs `HONKBOX_COMFYUI_LIVE_URL` and `HONKBOX_COMFYUI_CHORD_CKPT`, loopback only); the billed Patina upstream is never driven from a test.
- Not done / open: weight pinning (no verified sha256 for the CHORD checkpoint), live ComfyUI run, Patina `image_size` API encoding (authored as the preset label `"1:1 (1024x1024)"`, unverified).
- Finalization must run, in order: `bun scripts/vendor-patches.ts sync`; with `CARGO_TARGET_DIR=/tmp/cargo LIBCLANG_PATH=/usr/lib/llvm/23/lib64 flock /tmp/cargo/serialize.lock`: `cargo test --locked -p honkbox-external-tools texture_postprocess`, `cargo test --locked -p honkbox-server --test comfy_workflows`, `cargo clippy --workspace --all-targets -- -D warnings`; then `bun run test:server`, `bun run format`, `bun run lint:rs`.
