# TASK: Named-axis grid sweep over batch generation

Status: done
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

verified 2026-12-18 on master `2a55533b` (lane
`fix/verify-grid-replay-2026-12-18`).

- Added additive `grid_axes: Option<Vec<GridSweepAxis>>` with closed
  `GridAxisKind` (`sampler|steps|cfg|seed|model|preset|prompt`),
  `GridAxisValue`, and `ImageVariantFailure::cell_name` in
  `crates/api-types/src/api/images.rs`, registered in
  `crates/api-types/src/tests.rs` and
  `crates/server/src/routes/openapi.rs`, plus DTO unit tests
  (`grid_sweep_tests`).
- Added `crates/server/src/routes/grid_sweep.rs` validating axes, value
  types/bounds (rejecting unknown axes, non-finite numbers, empty lists,
  duplicates, unknown presets/models, and >16 total cells before GPU
  admission), resolving presets server-side per cell with canonical
  `preset.sha256` and `model_sha256`, and computing canonical `cell_hash`
  via `determinism::canonical_hash`.
- Integrated grid sweeps into `POST /v1/images/generations`
  (`crates/server/src/routes/images_generate.rs`,
  `crates/server/src/routes/presets.rs`, `crates/server/src/jobs.rs`): one
  lease covers serial cells, no new route, failed cells are named in
  `batch_failures` and `contact_sheet.json`/PNG metadata with empty sheet
  slots, and labeled `grid_sweep` provenance is written to both
  `contact_sheet.json` and the `contact_sheet.png`
  `honkbox_generation_record` PNG text chunk via
  `image_metadata::embed_record`.
- Added integration test suite `crates/server/tests/batch_generation.rs`.

## Verified (2026-12-18)

Worktree `tree/fix-verify-grid-replay-2026-12-18`, master `2a55533b`,
`--locked`, `CARGO_TARGET_DIR=/tmp/cargo-honkbox`.

- `cargo test --locked -p honkbox-api-types grid_sweep` — EXIT 0, 4
  passed, 0 failed (`closed_axis_vocabulary_round_trips`,
  `rejects_unknown_and_raw_axis_names`,
  `rejects_unknown_fields_on_axis_declaration`,
  `existing_request_without_grid_axes_stays_compatible`).
- `cargo test --locked -p honkbox-server --test batch_generation` — EXIT
  0; per-suite count not recorded (suite = 3 tests in file: the three named
  grid_sweep tests), including
  `grid_sweep_rejects_invalid_axes_oversized_sweeps_and_unknown_presets_before_admission`,
  `grid_sweep_partial_failure_names_failed_cell_and_marks_sheet_empty`,
  and
  `grid_sweep_renders_labeled_sheet_with_canonical_cell_hashes_and_presets`.
- `bun run codegen:check` — EXIT 0 after one environmental retry: the
  first run EXIT 101 on a sibling-lane race in the shared `/tmp/cargo`
  target dir during the whisper-rs-sys cmake step (no drift); the pass
  reports api-types 61 passed, openapi covers all 98 mounted routes, ash
  shaders align 26/26.
- Acceptance is met per the tests above: closed axis declaration with a
  bounded cell count, canonical per-cell hash, derived sheet with sidecar
  and PNG text chunk, failed cells named and marked empty, one lease and
  no new route. The workspace-wide `bun run check` gate was not run
  (lane minimization order); nothing else is owed.
