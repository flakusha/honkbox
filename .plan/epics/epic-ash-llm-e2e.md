# EPIC: Ash LLM end-to-end decode (llama.cpp lane as oracle)

Status: proposed
Priority: P0
Owner: unassigned
Research: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` (§0 verdict, §1 inventory, §2 oracle, §3 ranked actions A1–A9, §4 ticket table)

## Scope

Ash LLM is kernel-rich but seam-poor: real Qwen3.5 hybrid prefill/decode
kernels, Unigram tokenizer, autoregressive state runtime and Q8_0 dequant all
exist under `--features ash-llm` (research §1.1), but `AshLlmPipeline`
(`crates/ash-backend/src/llm.rs:46`) is a named-error placeholder — no model
family decodes end to end on Ash today. The server `LlmBackend` enum has no
Ash arm (`crates/server/src/backends.rs:14-23`) and the server `ash-llm`
feature is dead wiring (`crates/server/Cargo.toml:126`). The llama.cpp perf
lane provides a complete backend-agnostic e2e oracle (`logits` dumps,
`scripts/llm-bench/` KLD/bench/soak harness); two seams must be generalized
first: `logits` must route through the `LlmPipeline` trait (research A1) and
Ash must gain a real decode path (research A2).

Note: sibling branch `feat/ash-llm-impl` was not present locally
(research §1.3); **[UNVERIFIED]** whether it exists on a remote.

## Ordered steps

1. `TASK-llm-logits-trait-seam.md` (P0) — A1: `logits_topk` on the
   `LlmPipeline` trait; `logits` subcommand routed via `make_llm`/
   `--llm-backend`. Enabler for every gate below.
2. `FEAT-ash-llm-decode-e2e.md` (P0) — A2: real Qwen3.5 prefill + greedy
   decode behind `AshLlmPipeline`, from loaded GGUF weights (blocked by
   `TASK-ash-gguf-reader` + Q4_K dequant or Q8_0/F32-only fixtures); abort
   wired to state-runtime cancellation.
3. `TASK-llm-backend-ash-arm.md` (P1) — A3: `LlmBackend::Ash` + `make_llm`
   arm behind the server `ash-llm` feature; loud feature-off error. Can run
   in parallel with step 1 once step 2 has a constructible pipeline.
4. `TASK-test-ash-llm-ci-feature.md` (P1) — A9: `bun run test:ash` gains the
   `--features ash-llm` synthetic run; cheap, parallel with steps 1–3.
5. `TASK-ash-llm-kld-parity.md` (P1) — A4: opt-in cross-backend KLD parity
   test (`crates/sd-core/tests/parity.rs` pattern) via
   `scripts/llm-bench/kld.ts`; calibrate llama.cpp-vs-llama.cpp noise first.
6. `TASK-ash-llm-token-agreement.md` (P1) — A5: greedy argmax sequence
   equality on the same dumps as step 5.
7. `TASK-ash-llm-fixture-policy.md` (P2) — A6: documented fixture matrix
   (Qwen3.5-shaped GGUF only; Q8_0/F32 vs Q4_K_M needs); no CI downloads.
8. `TASK-ash-llm-bench-soak.md` (P2) — A7: ceiling/bench/soak against
   `--llm-backend ash`; needs cancel + residency-lease correctness on the
   Ash path first.
9. `TASK-ash-llm-capabilities-honesty.md` (P2) — A8:
   `features.{spec_decoding,kv_cache_quant,moe_cache}` false/absent for Ash.

## Non-goals

No CPU fallback lane for Ash (research §1.4: Vulkan-only per
`.tmp/research/openset-llm-cpu-ash-cleanroom-2026-11-29.md`; lavapipe only
for synthetic tests). No new kernel work (tiled GEMM, paged KV etc. stay in
the perf roadmap docs). GGUF weight loading itself is owned by
`TASK-ash-gguf-reader.md` / `TASK-ash-gguf-dequant.md` /
`TASK-ash-gguf-q8_0-dequant.md` — this epic consumes them, not recreates
them. Evidence-format design stays with `TASK-ash-llm-evidence-integration.md`
(extended, not duplicated, by the parity gates). No CI model downloads.

## Acceptance

A small chat request completes end to end on-device through
`--llm-backend ash` without the placeholder error; Ash vs llama.cpp parity is
gated by calibrated KLD bound and token agreement on the same GGUF+prompt;
`/v1/capabilities` never advertises more than Ash truth; the LLM lane is
gated in CI by synthetic `--features ash-llm` tests; bench/soak runs green on
the operator GPU. No claim without a number from the existing harness.

## Verification

Per-ticket commands (`cargo test -p honkbox-llm-worker`,
`cargo test -p honkbox-ash-backend --features ash-llm`,
`bun run test:server`, `bun run test:ash`, `bun run codegen:check`), opt-in
GPU gates via `--include-ignored` with local fixture
(`HONKBOX_ASH_QWEN35_MODEL`), then `bun run ci`. No CI downloads; `.tmp/`
scratch only.
