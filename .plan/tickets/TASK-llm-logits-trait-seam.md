# TASK: Route logits dump through the LlmPipeline trait seam

Status: proposed
Priority: P0
Epic: epic-ash-llm-e2e
Owner: unassigned
Acceptance: `logits_topk(prompt, top_k, max_tokens) -> LogitsDump` becomes a default-error trait method on `LlmPipeline`; the `logits` subcommand constructs its backend via `backends::make_llm` (or a `--llm-backend` flag) instead of `LlamaCppLlm::load` directly; llama.cpp dumps stay byte-identical to the current ones on the same inputs (self-KLD 0); stub backend returns the named unsupported error. Research action A1 — enabler for every other ticket in the epic.
Verification: `cargo test -p honkbox-llm-worker`; perf-lane `honkbox logits` self-KLD 0 via `bun test scripts/llm-bench/kld.test.ts`; `bun run test:server`
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §2 (hard-wiring evidence), §3 A1, §4 row 1; `crates/server/src/main.rs:1124-1207` (logits handler, `LlamaCppLlm::load` hard-wired at :1164-1166); `crates/llm-worker/src/backend.rs:1446` (inherent `LlamaCppLlm::logits_topk`); `crates/llm-worker/src/lib.rs:431-475` (`LlmPipeline` trait, no logits method); `scripts/llm-bench/kld.ts`
Resources: no CI downloads; dump-format driven so backend-agnostic once a dump exists; local tiny GGUF fixture via `HONKBOX_BENCH_MODEL` only

## Change

- Add `logits_topk` to the `LlmPipeline` trait in `crates/llm-worker/src/lib.rs` with a named unsupported default; keep the deterministic dump contract (`backend_id`, `n_vocab`, `prompt_hash`, per-step `sampled` + sorted `top_k`, ties to lower token id).
- Rewire the `logits` handler in `crates/server/src/main.rs:1164` to construct via `backends::make_llm` / `--llm-backend` instead of the inherent `LlamaCppLlm::load` + `logits_topk` path.
- llama.cpp must remain byte-identical on same model+prompt+top-k+max-tokens (KLD 0 vs itself) — the perf-lane KLD gate depends on it.

## Acceptance criteria

- [ ] `LlmPipeline::logits_topk` exists as a default-error trait method.
- [ ] `honkbox logits --llm-backend llama-cpp …` dump is byte-identical to the current implementation on the same inputs.
- [ ] Stub backend returns the named unsupported error from the trait default.
- [ ] `scripts/llm-bench/kld.ts` still compares dumps unchanged (format-driven, backend-agnostic).
