# TASK: Split LLM load-plan from run (admit before load)

Status: in progress
Reopened 2026-12-19: No evidence recorded for the admission-path boxes.
Priority: P0
Epic: epic-llm-expansion
Owner: unassigned
Acceptance: a `LlmLoadPlan` admits to a `Lease` before load, `complete_stream` takes only the request, and an over-budget plan built from `MemoryDemand` (weights, projector, KV, scratch, headroom) is refused before any load with the exact error named.
Verification: `cargo test --locked -p honkbox-llm-worker`
Links: `.tmp/research/cuda-capyflash-infr-2026-11-25.md` §9.1, `.tmp/research/llm-modern-inference-next-cuts-2026-11-29.md` §3 L1, `.tmp/research/llm-runtime-memory-2026-11-25.md`, `TASK-memory-demand-estimator.md`, `TASK-multi-gpu-device-axis.md`, `crates/llm-worker/src/lib.rs`, `crates/residency/src/lib.rs`
Resources: `StubLlm` only; no GPU, no model downloads

## Work landed (2026-11-29, operator choice: slot held across load)

- `residency`: demand-bearing `try_acquire_with_demand`/`enqueue_with_demand`; queued waiters carry the caller demand through to grant/release. Tickets only identify the queue slot; the demand lives in the waiter.
- `llm-worker`: `LlmLoadPlan` maps concrete path/options to `MemoryDemand` and admits before load; 2 CPU tests.
- `server`: `catalog_llm_loader` admits with the real GPU slot before `LlamaCppLlm::load`, holds the lease across the load; busy → 429, oversized → 503.

Remaining: `complete_stream` signature is unchanged (the ambiguity in the seam map), and the startup eager-load path still bypasses this loader. No GPU/model tests were run.

## Attribution

Plan/recipe split from `kryptic-sh/infr` (MIT — one `Backend` trait per model plus a per-arch recipe in `docs/plan.md`). Method: white-room. The `LlmLoadPlan` struct and admit-before-load ordering are honkbox-original, against the existing `LlmPipeline` seam; no upstream code copied. Device affinity defers to `TASK-multi-gpu-device-axis.md`; this ticket adds no device semantics.

## Change

- Add `LlmLoadPlan` (model path, quant, n_ctx budget, offload tiers, mmproj optional) with `admit(plan)` to a `Lease` resolved before load; build its demand from `MemoryDemand` instead of the current zero-byte `Demand::for_kind`.
- `complete_stream` takes only the request; the contention policy keys on the plan, not the backend.
- Plan-admission unit tests with `StubLlm`: over-budget refused before load, exact error named.

## Acceptance criteria

- [ ] No load path bypasses admission; refusal precedes any allocation.
- [ ] llama.cpp, stub, and any future backend share the one admission path.
- [ ] No GPU, checkpoint, download, or new dependency in any test.


git issue: b7bc2db

**Resolved:** 2026-11-29 registry-driven close: git issue b7bc2db (registry tip: 746a851 Konstantin Fedotov Auto-closed: ticket TASK-LLM-LOAD-PLAN-ADMISSION marked done in index.jso)
