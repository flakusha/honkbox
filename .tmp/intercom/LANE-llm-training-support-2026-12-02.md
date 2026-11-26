# LANE: llm-training-support (2026-12-02)

- Claimed by: `advance-training-support` worker.
- Worktree: `/home/flak/git-ai/honkbox/tree/feat-llm-training-support`
  (branch `feat/llm-training-support`). No work on `master` or
  `tree/feat-frontend-playground-validation`.
- Slice: T1 typed `/v1/train` request/response contract — closed trainer/export
  enums, bounded hyperparameters, typed accepted/status DTOs, TS bindings and
  contract tests. No route, sidecar, model, GPU, network or new dependency.
- Files owned: `crates/api-types/src/lib.rs`, generated
  `packages/web-ui/src/gen/api-types.ts`, this lane file.
- Validation: `cargo fmt --all -- --check`, `bun run lint:rs`, focused
  `cargo test --locked -p honkbox-api-types`, `bun run codegen:check`,
  `bun run check` where feasible.
