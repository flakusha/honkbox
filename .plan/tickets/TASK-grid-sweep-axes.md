# TASK: Named-axis grid sweep over batch generation

Status: proposed
Priority: P2
Epic: epic-full-ai-cycle
Owner: unassigned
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
