# TASK: Split LLM chat timings into prefill / decode / sampler / projector phases

Status: proposed
Priority: P1
Epic: epic-llm-expansion
Owner: unassigned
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

- [ ] Text-only request reports `prefill_ms + decode_ms` reconciling with `millis` within timer granularity; `sampler_ms <= decode_ms`.
- [ ] Vision request reports `projector_ms > 0`; text-only reports `projector_ms` absent or zero.
- [ ] Speculative-off requests report `drafted = accepted = 0`; no behavior change when disabled.
- [ ] `llama_perf_context` exposure assessed: if `llama-cpp-4` 0.11.0 lacks the binding, record as follow-up wrapper work; no hand-rolled FFI outside ash.

[UNKNOWN] Whether the safe wrapper exposes `llama_perf_context`/`llama_perf_sampler`; checked during implementation, wrapper patch only on need.

Licensing: neural-network weight/tokenizer license and inference-use applicability are the operator's responsibility; honkbox records digest/source and never clears, grants, or assumes a license.
