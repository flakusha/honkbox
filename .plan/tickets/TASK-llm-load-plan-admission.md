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

- [x] No load path bypasses admission; refusal precedes any allocation.
- [ ] llama.cpp, stub, and any future backend share the one admission path.
- [x] No GPU, checkpoint, download, or new dependency in any test.


git issue: b7bc2db

## Verified (wave24 D2, 2026-12-20 — tests written, not run)

The startup eager construction no longer bypasses admission (lane wave24-D2, worktree `wave24-2026-12-20`, all uncommitted):

- `crates/server/src/main.rs:505-576` `admit_eager_llm` + `EagerAdmission`: the local-weight backends (llama.cpp, Ash) resolve the slug through `swap::catalog_llm_inputs` (the swap loader's one source) and admit the concrete `LlmLoadPlan` via `plan.admit(honkbox_residency::global())` BEFORE any model bytes are touched.
- `crates/server/src/main.rs:1221-1311` eager region: the lease is held across `backends::make_llm` and dropped on return (swap-loader ordering); a refusal (Busy / Oversized) logs and installs `StubLlm`, clears `startup_identity` so a refused load is never swap-seeded; stub / attached / llama-server / unresolved-slug paths are byte-for-byte the old behaviour.
- Box 1 TICKED 2026-12-20 (follow-up: every weighted LLM load path in `crates/server/src/main.rs` now admits before any allocation; inventory re-done by reading every load call after the `chat` CLI fix):
  - :1253 `make_llm` serve eager, `Admitted` arm - admitted at :1228 via `admit_eager_llm`, lease held across the load. OK.
  - :1281 `make_llm` Attached arm (spawn_blocking) - no local weights touched; `NotApplicable`. OK.
  - :1299 `make_llm` stub / llama-server / unresolved-slug arm - stub and llama-server touch no weights; an unresolved slug fails by name before any load. OK.
  - :629 `swap::catalog_llm_loader` (swap manager) - admits before load, holds the lease. OK.
  - :1654-1667 + :1668 `chat` CLI - FIXED: for LlamaCpp/Ash, `try_acquire(ResourceKind::Llm)` now runs BEFORE `make_llm` and exits with "gpu slot busy: another load or inference is running; not loading <model>" on a busy slot; the lease stays held across load + inference. OK.
  - :1743-1744 + :1753 `logits` CLI - `try_acquire` reserves BEFORE `make_llm`. OK (coarse kind-level admission, not plan demand).
  - :659 `run_probe_child` - dedicated one-shot probe process with its own ledger; isolation is the probe's documented design.
  - :1312/:1318/:1324/:1544/:1834/:1901 stt/tts/sd constructors - non-LLM modalities, outside this ticket's LLM load-plan seam.
- Box 2 stays unticked: routing the eager llama.cpp path through the shared loader satisfies the lane's slice, but a full all-backends audit beyond main.rs is out of lane scope.
- Box 3: tests use only a few scratch bytes under `honkbox_residency::tmp_root()` — no GPU, checkpoint, download, or new dependency (`crates/server/src/main.rs:1945-2062` inline `eager_admission_tests`, run with `cargo test --locked -p honkbox-server --bin honkbox eager_admission_tests`; an earlier external harness mirroring `main.rs` as a submodule duplicated every module type and was dropped in finalization).
- Not covered: `serve()` startup itself (the eager region is not reachable from a `TestServer` without refactor beyond the lane's owned files); the tests pin the decision helper against the real process ledger (held slot → `Busy`, free slot → admitted lease holds the slot) and the refusal outcome at the server surface (`GET /v1/memory` with the stub outcome app reports no resident llm).

**Resolved:** 2026-11-29 registry-driven close: git issue b7bc2db (registry tip: 746a851 Konstantin Fedotov Auto-closed: ticket TASK-LLM-LOAD-PLAN-ADMISSION marked done in index.jso)
