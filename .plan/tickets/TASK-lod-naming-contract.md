# TASK: LOD naming contract

Status: in-progress
Priority: P3
Epic: epic-model-feedback
Owner: p3-infra-contracts lane
Acceptance: generated LOD levels use deterministic names and manifest metadata so engine importers can discover them without heuristics.
Verification: `bun run test:server`, `bun run codegen:check`
Links: `.tmp/research/creative-pipeline-promotion-2026-11-25.md` (the `ReviewedCreative-BakingModels.md` name previously cited here is not present upstream and is not attributed)
Resources: per-test LOD fixture dirs; no shared asset database

## Change

- Define `<base>_LOD0..n` naming and record triangle counts, source hash, and
  decimation settings in the manifest.
- Validate monotonic triangle counts and matching material slots.
- Keep this a metadata/naming contract; decimation stays external.

## Acceptance detail

An engine importer can order LODs from the manifest alone; renamed files fail
validation with a named error.
## Outcome

written 2026-12-05, originally UNVERIFIED by operator order. Focused unit tests pass 2026-12-18 (see `Verified (2026-12-18)`); `Status` stays `in-progress` until the remaining finalization gates below pass.

### The contract (what `crates/external-tools/src/lod.rs` owns)

- Names: `<base>_LOD0..n` file stems via `level_name`; `split_level_name` / `split_file_name` parse them back (`rsplit`, so a base containing `_LOD` still splits at the last separator). Decimation stays external: honkbox never decimates, it only records.
- Manifest metadata: `LodSet { version: 1, base, levels }` with per-level `triangles`, `source_hash` (lowercase hex sha256 of the source mesh), `material_slots`, and optional `decimation { method, ratio }` (`None` on LOD0 and on artist-authored levels). Embedding is additive: a versioned fragment beside existing bundle manifests, never a rename or removal.
- Validation (`validate`, pure: no fs/network/clock): one shared base and container, indices exactly `0..n` (gaps and duplicates are one `level_gap`), lowercase-hex source hash identical on every level, identical material slot vectors, non-increasing triangle counts down the ladder, LOD0 carries no decimation, present decimation records are well-formed. Every rejection is a named `LodError { code, field }`. Success returns levels ordered ascending with a sha256 digest over the canonical JSON bytes, so input declaration order never affects the manifest.
- No `docs/` contract page: the ticket names none, so none was added.

### Tests written

`crates/external-tools/src/lod/tests.rs`: name round-trips (incl. separator-in-base), deterministic ordering + digest across shuffled input, renamed/mixed-base/mixed-container failures, gaps/duplicates/empty/version, triangle growth vs non-increasing acceptance, slot/source/hash-shape mismatch, decimation rules (redundant on LOD0, honest-absent allowed, malformed rejected).

### Known risks

1. 2026-12-18: compiled and focused unit tests pass; clippy and `bun run test:server` remain owed.
2. No HTTP route or DTO was added, so no `bun run codegen` is owed; engine importers read the manifest fragment directly.
3. `sha256_hex` duplicates the three-line helper already in `scene_spec.rs` / `blender_assets.rs` / `texture_postprocess.rs` rather than sharing it: the crate has no shared-util module and each copy is four lines.

### Finalization, in order

`bun scripts/vendor-patches.ts sync`; `cargo test --locked -p honkbox-external-tools lod`; `cargo clippy --locked -p honkbox-external-tools --all-targets -- -D warnings`; `bun run test:server`.


## Verified (2026-12-18, tree/lane-codegen2-2026-12-18)

Code-read only: no cargo/bun gate ran in this sweep, so `Status` stays `in-progress`.

- Deterministic names: `crates/external-tools/src/lod.rs:38-40` `level_name` formats `{base}{LEVEL_SEP}{level}`; `:45-54` `split_level_name` and `:59-65` `split_file_name` parse it back with `rsplit`, so a base containing `_LOD` still splits at the last separator.
- Manifest metadata: `crates/external-tools/src/lod.rs:99-106` `LodSet { version, base, levels }`; `:81-94` `LodLevel` carries `triangles`, `source_hash`, `material_slots` and an optional `decimation`; `:69-76` `Decimation { method, ratio }`.
- Validation: `crates/external-tools/src/lod.rs:173-255` `validate` is pure and rejects `unknown_version`, `empty_base`, `empty_set`, `too_many_levels`, `bad_name`, `mixed_base`, `mixed_container`, `level_gap`, `bad_source_hash`, `source_mismatch`, `slot_mismatch`, `triangle_growth`, `redundant_decimation` and `bad_decimation`; `:245-254` returns the ordered set plus a sha256 digest over the canonical JSON.
- Named-error tests: `crates/external-tools/src/lod/tests.rs:88-105` asserts `bad_name`, `mixed_base` and `mixed_container` for renamed files; `:107-128` gaps/duplicates/empty/version; `:130-141` `triangle_growth` plus equal-count acceptance; `:143-163` slots/source/hash shape; `:165-189` decimation rules.
- Deterministic ordering and digest: `crates/external-tools/src/lod/tests.rs:72-86` shuffled input yields `LOD0..2` ordered levels and the same digest.
- Name round-trips: `crates/external-tools/src/lod/tests.rs:57-70`.

Remaining gap: the ticket's own finalization commands (`cargo test --locked -p honkbox-external-tools lod`, scoped clippy, `bun run test:server`) have not been run in this sweep. There is no acceptance box to tick; `Status` stays `in-progress` until those gates pass.
## Verified (2026-12-18)

- `cargo test --locked -p honkbox-external-tools lod` — EXIT 0 (7 passed, 256 filtered out).
- Still owed before `Status: done`: `cargo clippy --locked -p honkbox-external-tools --all-targets -- -D warnings` and `bun run test:server` (not run in this light-gate lane).
