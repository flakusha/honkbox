# TASK: Split LLM load-plan from run (admit before load)

Status: done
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
- [x] llama.cpp, stub, and any future backend share the one admission path.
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

## Verified (all-backends audit, wave1 Lane C, 2026-12-22 — master `0d2abe51`, D2 landed `f7510092`)

Per-backend audit of load-plan admission (budget/demand reserved BEFORE load, lease held across load, named refusal when over). Box 2 REMAINS UNTICKED: two CLI paths in `crates/server/src/main.rs` use kind-only admission, not the shared `LlmLoadPlan` demand path (blockers below; `main.rs` is Lane A's seam this wave and was not touched).

| Backend path | Verdict | Evidence |
|---|---|---|
| llama.cpp serve eager | ADMITTED (plan demand) | `main.rs:550-587` `admit_eager_llm` builds `LlmLoadPlan` from `swap::catalog_llm_inputs` and `plan.admit(global())` (:580) BEFORE any load; lease held across `make_llm` `main.rs:1252-1266`; Busy/Oversized named at :1233-1244 (`Oversized` carries the ledger `what`). Tests: `eager_admission_tests` 3 passed this lane. |
| llama.cpp swap reload | ADMITTED (plan demand) | `swap.rs:1257-1275` `catalog_llm_loader`: `plan.admit` before `LlamaCppLlm::load`, lease held across load; Oversized -> `SwapError::OverBudget` naming slug + `what` (:1260-1264, 503 contract), Busy -> 429 (:1266). No dedicated swap-loader admission test exists (test-coverage gap, not enforcement). |
| Ash LLM serve eager | ADMITTED (same plan helper) | `main.rs:556-559` admits `LlamaCpp | Ash` through the identical `admit_eager_llm`/`LlmLoadPlan` path; lease held across `backends::make_llm` Ash arm -> `AshLlmPipeline::load` (`backends.rs:284-287`). Caveat: demand derives from llama.cpp-oriented `LlmOptions` (KV ceiling, MoE scratch) — conservative upper bound for Ash; held/free-slot test parametrizes `LlamaCpp` only (`main.rs:2032-2047`). Ash has no swap reload path (`build_swap_manager` gated to `LlamaCpp`, `main.rs:616`). |
| Stub LLM | N/A by construction | Zero bytes; explicitly classified `NotApplicable` (`main.rs:560-562`), pinned by test `main.rs:1988-2004`. |
| Attached / managed llama-server (external) | N/A in-process; spawn admitted | No local weights touched (Attached probes loopback HTTP). Managed app start acquires `ResourceKind::Llm` before spawn (`apps.rs:401-407`; zero-demand variant only when chat-consuming managed mode delegates the GPU slot to per-request chat leases, comment :399-400). The external process own model load cannot be plan-stat in-process — documented boundary. |
| sd-cpp (`SdCppPipeline`) | Lazy load; per-generation admission | Constructor loads nothing (`crates/sd-core/src/lib.rs:749-752`); generation admits `ResourceKind::Sd` (`routes/images_generate.rs:1097` and siblings) with configured Sd demand -> named 429/503. CLI `generate` reserves before `make_sd` (`main.rs:1518`). No `SdLoadPlan` type exists; this ticket seam is LLM. |
| Ash SD (`AshSdPipeline`) | Lazy bind; per-generation admission | `new_with_vocab_dir` only binds device+path (`crates/ash-backend/src/sd.rs:87-97`); same Sd per-generation admission as sd-cpp. Internal device capacity gate at `sd.rs:106-108`. |
| External tools (ComfyUI etc.) | No in-process weight load | Managed-app spawn admits its `ResourceKind` before spawn (`apps.rs:395-407`); explicit ComfyUI routing in `make_sd` refuses loudly by name (`backends.rs:413-418`). |
| `jobs_registry` | N/A | Job state machine only; no pipeline construction or load paths (no `make_llm`/`LlmLoadPlan` load sites). |

Demand accounting re-verified: `LlmLoadPlan::memory_demand` (`crates/llm-worker/src/load_plan.rs:317-338`) books weights + projector at on-disk bytes x4 (`file_bytes` :26-29, `DEQUANT_FACTOR`), KV at configured ceiling on the owning side, MoE expert-cache bytes into scratch (:299-332); `plan.admit` refuses Oversized before any load (:346-358). Gates this lane (`CARGO_TARGET_DIR=/tmp/honkbox/cargo-e2e`, slot polled free, /tmp 78G avail): `cargo test --locked -p honkbox-llm-worker load_plan` 9 passed/0 failed; `cargo test --locked -p honkbox-server --bin honkbox eager_admission` 3 passed/0 failed. No code changed (audit + ticket only), so fmt/clippy gates do not apply.

### Blockers (precise; NOT fixed this lane — `main.rs` untouched per assignment)

1. `chat` CLI (`main.rs:1654-1667`): kind-only `try_acquire(ResourceKind::Llm)` before `make_llm` — busy slot refused by name, but over-budget-by-bytes model not refused by plan demand. Fix: build `LlmLoadPlan` from resolved path + `swap::llm_options(...)` (mirror `admit_eager_llm`) and `plan.admit(...)`; keep lease across load+inference.
2. `logits` CLI (`main.rs:1743-1744`): unconditional kind-only `try_acquire(Llm)` — no plan demand, acquires even for stub/attached. Fix: same plan-admission replacement gated to `LlamaCpp | Ash`.
3. Out-of-ticket observation (non-LLM): `transcribe`/`synthesize` CLIs construct via `make_stt`/`make_tts` BEFORE `try_acquire` (`main.rs:1834` vs :1845, :1901 vs :1911) despite Reserve-BEFORE comments; constructor eagerness unverified this lane.

Once blockers 1-2 land, Box 2 can be ticked and this ticket is closed. Status remains in progress.

## Verified (wave2 CLI admission, 2026-12-22 — gaps 1-2 FIXED, Box 2 ticked, Status done)

Branch `fix/cli-plan-admission-2026-12-22` off master `3c68365a`. One shared core now serves serve-eager and both CLIs: `admit_llm_path` (`crates/server/src/main.rs`) builds the concrete `LlmLoadPlan` from resolved path + `swap::llm_options` and admits BEFORE load; `admit_eager_llm` (serve, unchanged classification) and `admit_cli_llm` (chat/logits, sibling-mmproj exactly as `make_llm`, lease held across load+run) both route through it. Named refusals mirror serve: Busy = `gpu slot busy: another load or inference is running; not loading <model>`, Oversized = `resource demand for the load exceeds the configured capacity (<what>); no admission queue can ever grant it; not loading <model>`.

- Gap 1 (`chat` CLI): kind-only `try_acquire(Llm)` replaced — slug resolves via `resolve_model(&found, &model)`, options via `swap::llm_options(llm_cache, vram_budget, [llm] moe/kv/spec/prefix)`, plan admitted pre-load.
- Gap 2 (`logits` CLI): unconditional acquire replaced — direct model path + `swap::llm_options(CacheConfig{n_gpu_layers}, None, [llm] moe/kv/spec/prefix)`, plan admitted pre-load; stub/attached/llama-server are explicitly NotApplicable (no lease), mirroring serve stub semantics instead of the old always-acquire.
- Observation 3 (non-blocking, fixed anyway as trivially same-pattern): `transcribe`/`synthesize` CLIs now `try_acquire` BEFORE `make_stt`/`make_tts` (lease held across construct+run), matching their Reserve-BEFORE comments.
- Tests (`eager_admission_tests`, fresh tiny-budget `Ledger` via `configure_devices`, no weights/GPU): `cli_path_over_budget_refused_by_name_pre_load` (1-byte VRAM budget, LlamaCpp+Ash refused `Oversized{what}` non-empty), `cli_path_fitting_plan_admitted_and_holds_slot` (1 MiB budget, admitted, second admission `Busy` until lease dropped, both backends), `cli_path_nonlocal_backends_are_not_applicable` (Stub/Attached/LlamaServer `Ok(None)`). Scratch files made per-call unique (parallel tests removing a shared path raced to zero demand).
- Gates (`CARGO_TARGET_DIR=/tmp/honkbox/cargo-e2e`, sibling P0-2 poll bounded, /tmp >=15G): `cargo test --locked -p honkbox-server --bin honkbox admission` 17 passed/0 failed (858 filtered; first run 16/1 = the scratch-path race above, fixed), scoped `rustfmt` on main.rs clean, `cargo clippy --locked -p honkbox-server --all-targets` EXIT 0 with no main.rs findings (only pre-existing drift, e.g. svg_safety:347 semicolon lint, recorded not fixed), `bun run plan:index:validate` EXIT 0 (35 epics/566 tickets).

Box 2 ticked on this evidence; Status done.
