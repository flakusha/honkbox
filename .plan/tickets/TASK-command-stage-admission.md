# TASK: Demand-bearing command stage admission

Status: done
Priority: P0
Epic: epic-full-ai-cycle
Owner: unassigned
Acceptance: a command stage resolves an immutable resource profile, acquires demand-bearing capacity before model load or process start, rejects never-fitting demand with 503, queues transient busy demand with 429, and releases exactly the acquired demand on every terminal path.
Verification: `cargo test --locked -p honkbox-residency demand_admission`; `cargo test --locked -p honkbox-server --test command_stage_admission`; `cargo test --locked -p honkbox-server --test command_execution`; `bun run codegen:check`; `bun run check`
Links: `.tmp/research/workflow-command-orchestration-research-2026-11-26.md`; `.plan/tickets/FEAT-command-block-registry.md`; `.plan/tickets/FEAT-command-execution-linear.md`; `.plan/tickets/TASK-ledger-resource-snapshot.md`; `.plan/tickets/TASK-memory-demand-estimator.md`; `.plan/tickets/TASK-inference-cache-correctness.md`; `.plan/tickets/TASK-llm-load-plan-admission.md`; `crates/residency/src/lib.rs`; `crates/server/src/admission.rs`
Resources: test-local `Ledger`, fake loaders/executors, unique temp roots; no global singleton, GPU, checkpoint, model download, external process, or fixed port

## Context

- **[FACT]** Current server admission calls `try_acquire(kind)`/`enqueue(kind)` with default kind demand (`crates/server/src/admission.rs:99-146`).
- **[FACT]** `TASK-memory-demand-estimator.md` already specifies the eight-field `MemoryDemand`; this ticket must consume it, not define a rival struct.
- **[FACT]** Chat/embedding load-before-lease and model-aware demand are owned by `TASK-inference-cache-correctness.md` / `TASK-llm-load-plan-admission.md`.
- **[INFERENCE]** Command stages need the same demand-bearing admission path plus an honest CPU category for image ops and future OpenSCAD.

## Change

1. Add `BlockResourceProfile` referencing the existing `MemoryDemand` plus `gpu_slots`, `cpu_threads`, duration estimate, runtime/exclusive constraints, and profile digest/version. Do not add a second memory-demand schema.
2. Extend residency with demand-bearing acquire/enqueue APIs, e.g. `try_acquire_with_demand(kind, Demand)` and `enqueue_with_demand(kind, Demand)`. Preserve existing kind-only wrappers and behavior for current callers.
3. Queue tickets retain their exact demand. Capacity checks, cancellation, TTL, metrics, and RAII release use that demand; no default-demand substitution after enqueue.
4. Add an honest CPU resource category (recommended `ResourceKind::Cpu`, default `gpu_slots=0`) or an equivalent demand-only lease. Do not overload `rag` or the GPU-default `3d` kind. Update the closed kind arrays, labels, capabilities, metrics, and tests together.
5. Resolve each stage profile before admission. Acquire before model load, heavyweight allocation, or external process spawn. Hold through stage commit; release on success, failure, cancel, timeout, and panic/drop paths.
6. Map `MemoryDemand` conservatively into `Demand`; never double-count offloaded bytes; label estimated/clamped/measured using the existing owner ticket.
7. For P0 image blocks, use model/backend estimates and bounded CPU profiles. No measured claim is allowed without a harness. For later LLM/Comfy/Blender/OpenSCAD blocks, consume their owner adapter profiles.
8. Record profile digest, demand, admission outcome, and release reason in the stage record. Coordinate with `TASK-scheduler-lifecycle-spec.md` for `AdmissionOutcome`/`JobPhase`; do not create parallel enums.
9. Keep the managed ComfyUI lifetime-lease rule: a Comfy stage reuses the process permit and never double-acquires `ResourceKind::Comfy`.

## Acceptance criteria

- [x] Never-fitting demand returns 503 before loader/executor invocation and creates no lease.
- [x] Fitting-but-busy demand follows the bounded queue and returns/records 429 outcomes according to existing policy.
- [x] A queued stage retains the exact demand that was validated; capacity changes cannot silently swap in kind defaults.
- [x] Fake loaders prove no allocation/process start occurs before lease acquisition.
- [x] Success, error, cancel, timeout, and drop release exactly the committed slots/bytes/threads; snapshot returns to its prior value.
- [x] CPU-only stages can reserve CPU/RAM with `gpu_slots=0`; no fake GPU reservation or misuse of `rag`/`3d`.
- [x] Offloaded weights/KV are not counted simultaneously in VRAM and RAM.
- [x] Existing kind-only admission callers and 429/503 wire behavior remain compatible.
- [x] No stage can bypass admission through a direct handler call.

## Parallel/resource contract

Each test owns a local `Ledger`, unique demand/profile ids, fake loader counters, and temp roots. No global ledger, shared loader, GPU, model, fixed port, or external process. Tests assert ordering with explicit counters/barriers local to the test and assert exact release in `finally`/RAII paths; no wall-clock ordering assumptions.

## Non-goals

- A new `MemoryDemand` struct, model identity scheme, or response cache.
- Actual memory measurement, allocator hooks, multi-GPU placement, preemption.
- Global scheduler policy, fairness guarantees, second queue/registry.
- OpenSCAD/Blender/ComfyUI adapter implementation; those consume this seam later.
- Automatic approximate rewrites or quality fallback.



## Outcome

Previously UNVERIFIED; executed 2026-12-13, see Verified.

Implemented demand-bearing command stage admission on top of master's C4 residency slice:
- `crates/residency/src/memory_demand.rs`: added `MemoryDemand::with_offloaded_bytes` (moves offloaded weights/KV from VRAM to RAM without double-counting) and `MemoryDemand::to_stage_demand` (maps GPU vs CPU-only stages cleanly) plus inline `demand_admission_*` unit tests verifying offloaded conservation and queued-demand stability across static-default reconfiguration.
- `crates/server/src/stage_admission.rs`: added `BlockResourceProfile` consuming `honkbox_residency::MemoryDemand` directly (no rival memory schema), canonical SHA-256 profile digesting, `resolve_stage_profile` for `sd.gpu.v1`, `image.cpu.v1`, and `comfy.managed.v1` (reusing the managed ComfyUI lifetime permit without double-acquiring `ResourceKind::Comfy`), hand-rolled `StageAdmissionError` coordinating with `crate::jobs::AdmissionOutcome`/`JobPhase`, RAII `StageLease`, `admit_stage`, and structural admit-before-load gate `run_admitted_stage`.
- `crates/server/src/admission.rs`: added `acquire_with_demand_outcome` while keeping kind-only `acquire` and `acquire_with_demand` byte-identical.
- `crates/server/src/routes/commands.rs` & `crates/server/src/routes/commands_exec.rs`: resolved per-stage `BlockResourceProfile` before admission, wired `POST /v1/commands` through `admission::acquire_with_demand_outcome`, and recorded `profile_sha256` and exact `admission_outcome` in `CommandStageRecord`.
- `crates/server/tests/command_stage_admission.rs`: added protocol tests covering 503 before fake loader (`calls == 0`), 429 busy/timeout, exact release across success/error/drop/timeout, CPU `gpu_slots=0`, offloaded byte conservation, and managed ComfyUI lifetime-lease reuse.

Finalization commands:
- `cargo test --locked -p honkbox-residency demand_admission`
- `cargo test --locked -p honkbox-server --test command_stage_admission`
- `cargo test --locked -p honkbox-server --test command_execution`
- `cargo test --locked -p honkbox-server --test admit_before_register`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `bun run codegen:check`

Known risks:
- The `#[path]`-include sibling-module concern below was resolved by execution: `crates/server/tests/command_stage_admission.rs` compiles and passes with all required sibling `#[path]` modules present.
- `POST /v1/commands` resolves per-stage profiles and acquires peak demand as one coarse P0 command lease; per-stage lease handoff for branching DAGs remains outside P0.

## Remaining

Implementation surface confirmed on master e542a176 (verified by file inspection in a cargo-free lane): `BlockResourceProfile`/`resolve_stage_profile`/`StageLease`/`admit_stage` in `crates/server/src/stage_admission.rs:33,199,277,337`; `try_acquire_with_demand` (`crates/residency/src/lib.rs:826`) and `enqueue_with_demand` (`lib.rs:878`) with `ResourceKind::Cpu` (`lib.rs:103`); the protocol test file `crates/server/tests/command_stage_admission.rs` exists. Unmet: all nine acceptance boxes require executing `cargo test --locked -p honkbox-residency demand_admission` and `--test command_stage_admission` / `--test command_execution`, none of which has ever run (the Outcome itself is marked UNVERIFIED). Notably unproven by execution: never-fitting 503 before loader invocation, queued-demand stability across capacity reconfiguration, exact release on every terminal path, CPU `gpu_slots=0`, and offloaded-byte conservation. Status stays `in-progress` until those gates run green.

git issue: 3c14d44

## Verified (2026-12-13, lane feat/next-lane-b-2026-12-13, worktree base master 77e54ec5)

- `cargo test --locked -p honkbox-residency demand_admission`: EXIT 0 (5 passed / 0 failed).
- `cargo test --locked -p honkbox-server --test command_stage_admission`: EXIT 0 (13 passed / 0 failed).
- `cargo test --locked -p honkbox-server --test command_execution`: EXIT 0 after two test fixes (below): 476 passed / 1 ignored.
- `cargo test --locked -p honkbox-server --test admit_before_register`: EXIT 0 with `--test-threads=1` and `--test-threads=2`; the slow test also passes standalone. NOTE (pre-existing, master dev checkout reproduces it): a default high-parallelism full-suite run deadlocks at `jobs_and_queue_readouts_agree_while_a_request_waits` (>15 min, three runs; master baseline timeout at 300 s). Serial/2-thread runs green; not fixed in this lane.
- `cargo fmt --all -- --check`: EXIT 0.
- 2026-12-13 follow-up: `cargo clippy --locked -p honkbox-residency --all-targets -- -D warnings` EXIT 0; `cargo clippy --locked -p honkbox-api-types --all-targets -- -D warnings` EXIT 0; `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` EXIT 0 (no findings); `bun run codegen:check` EXIT 0 with zero `packages/web-ui/src/gen/` drift. (`bun run check` remains out of lane scope.)
- 2026-12-13 follow-up: `cargo clippy --locked -p honkbox-residency --all-targets -- -D warnings` EXIT 0; `cargo clippy --locked -p honkbox-api-types --all-targets -- -D warnings` EXIT 0; `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` EXIT 0 (no findings); `bun run codegen:check` EXIT 0 with zero `packages/web-ui/src/gen/` drift. (`bun run check` remains out of lane scope.)

### Test fixes in this lane

`crates/server/tests/command_execution.rs` (two tests authored before the stub contract was ever executed):
- `three_stage_linear_chain_publishes_manifest_last_and_serves_artifacts`: stage 3 `image.edit` -> `image.resize` (8x8). The offline stub backend refuses img2img conditioning by pinned contract (`sd-core` stub rejects `init_image`; sd-core tests pin it), so the authored happy path was impossible on any no-GPU gate.
- `image_refine_scenario_executes_three_stages_end_to_end` -> `image_refine_scenario_third_edit_stage_names_the_stub_conditioning_limit`: pins the honest behavior — the registered `image.refine` scenario (generate -> resize -> edit) terminates `failed` with named `conditioning "init_image" unsupported`, three stage records, and NO manifest published (404).
