# TASK: Command validation and deterministic plan preview

Status: in-progress
Priority: P0
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: `POST /v1/commands/plan` validates scenario invocations and bounded static block DAGs, returns a canonical plan hash plus ordered stages, capability/resource basis, and reason codes, and creates no job, lease, artifact, or upstream side effect.
Verification: `cargo test --locked -p honkbox-server --test command_plan`; `cargo test --locked -p honkbox-api-types command_plan`; `bun run codegen:check`; `bun run check`
Links: `.tmp/research/workflow-command-orchestration-research-2026-11-26.md`; `.plan/tickets/FEAT-command-block-registry.md`; `.plan/tickets/TASK-scheduler-lifecycle-spec.md`; `.plan/tickets/TASK-queue-introspection.md`; `crates/server/src/determinism.rs`
Resources: per-test command/artifact roots; local `Registry` and `Ledger`; port 0 if a fake upstream is used; no GPU/model/tool process

## Context

- **[FACT]** Blender and Fizgig already compile route-specific requests into plans; neither is a generic consumer DAG.
- **[FACT]** `determinism.rs` provides canonical JSON/hash, volatile-key filtering, stage streams, and stable tie-break helpers.
- **[FACT]** `TASK-scheduler-lifecycle-spec.md` owns `AdmissionOutcome`/`JobPhase`; this ticket does not redefine them.
- **[INFERENCE]** Plan preview is the authoritative editor contract and the precondition for execution.

## Change

1. Add `CommandRequest` (`honkbox.command.v1`) with either:
   - a scenario id/version plus typed inputs; or
   - a bounded static DAG of block invocations with unique step ids, typed inputs/refs, declared outputs, and policy.
2. Proposed initial bounds: 64 KiB body, 32 steps, 128 edges, depth 16, 64 input artifacts. Reject, never clamp. Policy permits only `optimization:"exact"`, `allow_external:false`, bounded priority enum, and bounded wall time.
3. Implement validation phases:
   - V0 shape/schema/unknown fields/counts;
   - V1 block/scenario version and digest;
   - V2 ports, types, cardinality, cycles, output closure, artifact existence/media/schema;
   - V3 actual backend/model/tool capability and limits;
   - V4 resource feasibility using the current snapshot;
   - V5 deterministic plan construction and reason codes.
4. Add `ResourceBasis::{SlotOnly, DemandProfiles}`. Until `TASK-ledger-resource-snapshot.md` and `TASK-command-stage-admission.md` land, plans explicitly use `SlotOnly`; never imply byte-aware scheduling.
5. Persist nothing in plan preview. Do not register a job, acquire a lease, create a bundle, call an upstream, or mutate cache/registry state.
6. Return `command_sha256`, `plan_hash`, `planner_version`, resolved block/scenario digests, stage order, dependencies, chosen runtime/backend, resource basis, and reason codes. Exclude job id, queue position, wall-clock, and elapsed time from semantic hashes.
7. Add `POST /v1/commands/plan` to OpenAPI and generated types. `POST /v1/commands` is owned by `FEAT-command-execution-linear.md`.

## Acceptance criteria

- [x] Valid scenario and linear DAG produce byte-stable canonical hashes across repeated calls and map insertion order.
- [x] Cycles, dangling refs, type/cardinality mismatch, missing outputs, unknown versions, digest mismatch, unsupported runtime, oversize body, and excessive depth/count fail before side effects.
- [x] Artifact refs resolve only committed content-addressed artifacts; paths, URLs, data URIs, argv, and arbitrary JSON are rejected.
- [x] `SlotOnly` versus `DemandProfiles` is explicit in the response and matches the server capabilities actually available.
- [x] Invalid/capability/oversized plans return named 400/404/409/501/503 outcomes without a job or lease; queue-related 429 behavior is not invented in preview.
- [x] Plan output contains no host paths, raw upstream graph, secret, or unbounded user text.
- [x] Existing route behavior and `TASK-scheduler-lifecycle-spec.md` ownership remain unchanged.

## Parallel/resource contract

Each test owns unique command/artifact ids, temp roots, local ledger/registry, and any fake upstream bound to port 0. No shared global queue, fixed fixture path, GPU, model, or test-order dependency. Concurrency tests assert only hash/plan/ledger state, not wall-clock ordering.

## Non-goals

- Execution, queueing policy, admission mutation, durable accepted-command journal.
- Dynamic loops/conditionals, cross-command edges, graph mutation, arbitrary code.
- Internal rewrites, approximate quality fallback, multi-node placement, global optimality.
- A second `JobPhase`/`AdmissionOutcome` model or scheduler.



git issue: ff881bd

## Verified (2026-12-13, lane feat/next-lane-b-2026-12-13, worktree base master 77e54ec5)

- `cargo test --locked -p honkbox-server --test command_plan`: EXIT 0 (474 passed / 1 ignored — the target compiles the full bin unittest via `#[path]` includes, so route behavior is also exercised).
- `cargo test --locked -p honkbox-api-types command_plan`: EXIT 0 (4 passed / 0 failed).
- `cargo fmt --all -- --check`: EXIT 0.
- `cargo clippy ... -D warnings`: BLOCKED on the shared `/tmp/cargo-honkbox` (sibling holder >15 min); `bun run codegen:check` / `bun run check` not run. Status stays `in-progress` because those Verification commands have not executed.

## Outcome

written, UNVERIFIED - code and tests were never built or run (operator order 2026-12-03: no cargo commands, no bun tests). Only `rustfmt --edition 2024` ran on the new files. `Status` is `in-progress` and every acceptance box stays unticked until the finalization commands below pass.

- Added `POST /v1/commands/plan`: `crates/server/src/routes/command_plan.rs` + `routes/command_plan/{validate,values,catalog,resolve,order,facts,hash,stages,tests}.rs`; DTOs in `crates/api-types/src/api/command_plan.rs` (+ `command_plan_tests.rs`); OpenAPI and router wiring; `command_blocks::canonical` is now shared.
- Tests written, not run: `crates/server/tests/command_plan.rs` (5 integration tests), 8 inline planner tests, 4 DTO tests.
- This lane did not run `bun run codegen` (it needs cargo) and committed nothing under `packages/web-ui/src/gen/`. The main session later regenerated the bindings in `856b281` (chore(codegen)) and landed compile fixes `611ebad`, `594852c`, `6d24768`; this lane has no record of a test run, so the code stays UNVERIFIED here and `bun run codegen` + `bun run codegen:check` are still owed at finalization.
- Finalization must run, in order: `bun scripts/vendor-patches.ts sync`; `CARGO_TARGET_DIR=/tmp/cargo LIBCLANG_PATH=/usr/lib/llvm/23/lib64 flock /tmp/cargo/serialize.lock cargo test --locked -p honkbox-api-types command_plan`; the same wrapper with `cargo test --locked -p honkbox-server --test command_plan`, then `cargo test --locked -p honkbox-server command_plan`, then `cargo clippy --workspace --all-targets -- -D warnings`; `bun run codegen`; `bun run codegen:check`; `bun run check`.
- Known open point: the scenario catalog is empty, so scenario planning is covered only by inline fixture-catalog tests.
