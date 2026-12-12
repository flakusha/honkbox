# TASK: Material generator spike

Status: in-progress
Priority: P3
Epic: epic-vector-materials
Owner: next-codegen
Acceptance: one local PBR generator path (ComfyUI nodes or Material Maker CLI) produces a valid map set for a named fixture; no route added yet.
Verification: opt-in local fixture; `bun run lint:rs`, `bun run deny`
Links: `.tmp/research/ReviewedCreative-TexturesMaterials.md`
Resources: per-test output dirs; process group killed in `finally`/drop

## Change

- Depends on `TASK-material-tool-capability-probe.md` and
  `TASK-material-map-validation.md`.
- Run through the external process supervisor; record version, license, argv,
  seed, and input hash in the sidecar.
- Compare structural validity only; no byte-equality claim.

## Acceptance detail

- [x] Run through the external process supervisor; record version, license, argv,
  seed, and input hash in the sidecar (plus per-map SHA-256 and generator
  version) in `crates/external-tools/src/material_generator.rs`.
- [x] Compare structural validity only; no byte-equality claim (`verdict` is
  `complete` only after every required role validates at matching dimensions;
  `byte_equality_claim: false`).
- [x] A failed or cancelled generation leaves no orphan process (shared
  supervisor deadline + cancel) and no partial map set advertised as complete
  (maps are staged, validated, then published; failures remove the staging
  directory and return a named error).

## Gates owed

Not run in the shared worktree (no cargo permitted on this lane):

- `cargo test --locked -p honkbox-external-tools material_generator` (tests
  compile by inspection only; not executed)
- `bun run lint:rs`
- `bun run deny`
