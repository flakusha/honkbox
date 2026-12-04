# TASK: Named-axis grid sweep over batch generation

Status: in-progress
Priority: P2
Epic: epic-full-ai-cycle
Owner: surfaces-lane
Acceptance: the batch DTO gains an additive closed axis declaration
(`sampler|steps|cfg|seed|model|preset|prompt`) with a bounded total cell count;
each cell has a canonical hash from base request, axis assignment, preset
digest, and model digest; the labeled sheet is a derived artifact with a sidecar
and PNG text chunk; failed cells are named in the job record and marked empty on
the sheet; one lease covers serial cells and no new route appears.
Verification: `cargo test --locked -p honkbox-api-types grid_sweep`;
`cargo test --locked -p honkbox-server --test batch_generation`;
`bun run codegen:check`; `bun run check`
Links: `.tmp/research/batch-grid-preset-contract-2026-11-26.md` §§2–4;
`TASK-batch-generation-request.md`; `TASK-negative-prompt-preset-library.md`;
`crates/server/src/determinism.rs`
Resources: per-test temp data/job roots and stub `SdPipeline`; no GPU, real
model, model download, external process, fixed port, or global catalog state
Dependencies: `TASK-batch-generation-request.md` (bundle/sheet shape first)

## Change

- Add ordered axes with bounded value lists and a total cell cap; reject
  unknown axes, non-finite numbers, and oversized sweeps before admission.
- Resolve presets server-side per cell; pin preset id/version and model digest
  in the per-cell generation record using `determinism::canonical_hash`.
- Render the sheet after every cell commits; write labels into the sidecar and
  the shared image-metadata emission point, never as the only cell copy.
- Keep one lease and serial cells; report cell failures by name, never drop.

## Parallel/resource contract

Each test owns unique batch roots, a local registry, and a stub pipeline. No
fixed port, global lease, shared preset cache mutation, or order dependence;
teardown removes temp roots in `finally`/RAII.

## Non-goals

Parallel cells, client-side collages, preset management, new routes, raw axis
values such as path/url/command/code, and scheduler changes.

git issue: 5a9d255

## Outcome

written, UNVERIFIED (no build/test by operator order).

- Added additive `grid_axes: Option<Vec<GridSweepAxis>>` with closed `GridAxisKind` (`sampler|steps|cfg|seed|model|preset|prompt`), `GridAxisValue`, and `ImageVariantFailure::cell_name` in `crates/api-types/src/api/images.rs`, registered in `crates/api-types/src/tests.rs` and `crates/server/src/routes/openapi.rs`, plus DTO unit tests (`grid_sweep_tests`).
- Added `crates/server/src/routes/grid_sweep.rs` validating axes, value types/bounds (rejecting unknown axes, non-finite numbers, empty lists, duplicates, unknown presets/models, and >16 total cells before GPU admission), resolving presets server-side per cell with canonical `preset.sha256` and `model_sha256`, and computing canonical `cell_hash` via `determinism::canonical_hash`.
- Integrated grid sweeps into `POST /v1/images/generations` (`crates/server/src/routes/images_generate.rs`, `crates/server/src/routes/presets.rs`, `crates/server/src/jobs.rs`): one lease covers serial cells, no new route, failed cells are named in `batch_failures` and `contact_sheet.json`/PNG metadata with empty sheet slots, and labeled `grid_sweep` provenance is written to both `contact_sheet.json` and the `contact_sheet.png` `honkbox_generation_record` PNG text chunk via `image_metadata::embed_record`.
- Added integration test suite `crates/server/tests/batch_generation.rs`.
- Finalization commands owed: `cargo test --locked -p honkbox-api-types grid_sweep`, `cargo test --locked -p honkbox-server --test batch_generation`, `bun run codegen:check`, `bun run check` (note: `packages/web-ui/src/gen/` regeneration owed at finalization).
- Known risks: code and tests were formatted with `rustfmt --edition 2024` only and are UNRUN.
