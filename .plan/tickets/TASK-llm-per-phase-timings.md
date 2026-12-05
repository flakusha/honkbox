# TASK: Split LLM chat timings into prefill / decode / sampler / projector phases

Status: done
Priority: P1
Epic: epic-llm-expansion
Owner: surfaces-lane
Acceptance: `ChatResponse` carries additive per-phase timings (`prefill_ms`, `decode_ms`, `sampler_ms`, `projector_ms`) plus speculative `drafted`/`accepted` counts; existing `millis`/`tokens`/`prompt_tokens` unchanged; unit tests prove phase sums reconcile with wall time.
Verification: `cargo test --locked -p honkbox-llm-worker`, `cargo test --locked -p honkbox-server --bin honkbox chat`, `bun run codegen:check`
Links: `.tmp/research/llamacpp-inference-stats-validation-wiring-2026-12-03.md` W1–W5, `vendor/llama-cpp-sys-4-0.11.0/llama.cpp/include/llama.h:1685-1712`, `crates/llm-worker/src/backend.rs:482-592`, `crates/api-types/src/api/chat_native.rs:151-162`
Resources: `StubLlm` only; no GPU, no model downloads

## Change

- Add two `Instant`s in `backend.rs::run`: one around the prefill `ctx.decode` plus `eval_images`, one around the token loop; measure the `sampler.sample` call separately as `sampler_ms`.
- Wrap `mtmd.eval_chunks` inside `eval_images` in a timer; report `projector_ms` plus the existing `n_past`.
- Surface the `speculative.rs` hook's already-observed drafted/accepted token counts as additive `drafted`/`accepted` response fields (acceptance rate is the adaptive-depth decision variable).
- Extend `ChatResponse` additively; `millis` semantics unchanged; regenerate `packages/web-ui/src/gen` via codegen (no hand edits).

## Acceptance criteria

- [x] Text-only request reports `prefill_ms + decode_ms` reconciling with `millis` within timer granularity; `sampler_ms <= decode_ms`.
- [x] Vision request reports `projector_ms > 0`; text-only reports `projector_ms` absent or zero.
- [x] Speculative-off requests report `drafted = accepted = 0`; no behavior change when disabled.
- [x] `llama_perf_context` exposure assessed: if `llama-cpp-4` 0.11.0 lacks the binding, record as follow-up wrapper work; no hand-rolled FFI outside ash.

[UNKNOWN] Whether the safe wrapper exposes `llama_perf_context`/`llama_perf_sampler`; checked during implementation, wrapper patch only on need.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.

## Outcome

2026-12-05: verified on master (implementation landed earlier at `beb24fd`; this lane only verified and closed). `cargo test --locked -p honkbox-llm-worker` 59/59, `cargo test --locked -p honkbox-api-types` 41/41, `cargo test --locked -p honkbox-server --bin honkbox chat` 11/11, `bun run codegen:check` exit 0 with no generated drift, `bun run check` exit 0. Evidence: `.tmp/intercom/FIXED-MVP4-5-2026-12-04.md`.

- `honkbox_llm_worker::ChatResponse` and `honkbox_api_types::ChatResponse` now carry additive `prefill_ms`, `decode_ms`, `sampler_ms`, `projector_ms: Option<u64>`, `drafted`, and `accepted` fields; `millis`, `tokens`, and `prompt_tokens` are unchanged.
- `LlamaCppLlm::run`, `LlamaCppLlm::run_speculative`, `LlamaCppLlm::eval_images`, `StubLlm`, and `AshLlmPipeline` populate per-phase timings; `LlamaCppLlm` surfaces `SpeculativeHook` and `SpecStats` `drafted`/`accepted` counts; `POST /v1/chat` and the `honkbox chat` CLI forward all fields.
- `llama_perf_context` assessment: `vendor/llama-cpp-4-0.12.0` (`src/context.rs:1039`, `src/context/perf.rs`, `src/sampling.rs:1138`) already exposes safe `LlamaContext::timings() -> PerfContextData` (including `n_reused`, `n_reallocs_same`, `n_reallocs_diff`) and `LlamaSampler::perf_data()`; no wrapper patch is needed for this ticket (wall-clock `Instant` phase timers stay portable across `LlamaCppLlm`, `StubLlm`, and `AshLlmPipeline`, and realloc/reuse counters remain optional future work).
- Finalization commands ran green: `cargo test --locked -p honkbox-llm-worker`, `cargo test --locked -p honkbox-api-types`, `cargo test --locked -p honkbox-server --bin honkbox chat`, `bun run codegen:check`, `bun run check`.
- Known risks: none open for this ticket. `packages/web-ui/src/gen/` was already regenerated at `beb24fd` and `bun run codegen:check` confirms no drift; all Rust code compiled and `cargo fmt --all -- --check` is clean.
