# EPIC: Ash LLM end-to-end decode (llama.cpp lane as oracle)

Status: in-progress
Priority: P0
Owner: unassigned
Research: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` (§0 verdict, §1 inventory, §2 oracle, §3 ranked actions A1–A9, §4 ticket table)

## Scope

Ash LLM now has a real end-to-end decode seam: `AshLlmPipeline`
(`crates/ash-backend/src/llm.rs:44-48,181,276-367`) implements `LlmPipeline`,
the server `LlmBackend::Ash` arm loads a resolved GGUF
(`crates/server/src/backends.rs:19-31,124-146`), and the server `ash-llm`
feature is live (`crates/server/Cargo.toml:129`). Synthetic bundled-model
decode is proven; the real 9B Q4_K_M leg remains blocked on Q6_K dequant and
the GDN reference (`FEAT-ash-llm-decode-e2e.md`). The llama.cpp perf lane still
provides a complete backend-agnostic e2e oracle (`logits` dumps,
`scripts/llm-bench/` KLD/bench/soak harness); the remaining seams are calibrated
parity gates and the operator-GPU bench/soak.

Note: sibling branch `feat/ash-llm-impl` was not present locally
(research §1.3); **[UNVERIFIED]** whether it exists on a remote.

## Ordered steps

1. `TASK-llm-logits-trait-seam.md` (P0) — A1: `logits_topk` on the
   `LlmPipeline` trait; `logits` subcommand routed via `make_llm`/
   `--llm-backend`. Enabler for every gate below.
2. `FEAT-ash-llm-decode-e2e.md` (P0) — A2: real Qwen3.5 prefill + greedy
   decode behind `AshLlmPipeline`, from loaded GGUF weights (GDN reference now
   carries `ssm_a`/`ssm_dt.bias`/conv1d; still blocked by `ssm_norm`, the gguf
   reader + Q4_K dequant or Q8_0/F32-only fixtures); abort wired to
   state-runtime cancellation.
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

## Landed state (2026-12-16)

Re-checked against `feat/ash-vulkan-codegen-2026-12-16` @ `63ddd768` (branch
not finalized/pushed at note time):

- `AshLlmPipeline` loads a `qwen35` GGUF; `Session` runs GPU body projections
  (`decode_chunk_gpu`/`decode_token_gpu`) with a cached `PreparedMatMul` lm-head
  (`llm.rs:183`, `:199`, `:236`). Commits `ca1b9763`, `63ddd768` on top of
  `9ba8614b`, `af27234e`.
- qwen4 twins (prefill, block decode, QSA, MTP) are public and parity-tested,
  but `llm.rs` only declares the module (`llm.rs:38`) and has no qwen4
  pipeline, so no qwen4 request reaches the product.
- Gates on `63ddd768`: 643 passed / 8 ignored ash-llm tests; 59 integration
  tests on a real Vulkan device; clippy `-D warnings` and rustfmt 0.
- Still open: real 9B/real-checkpoint decode (no operator weights or reference
  here), calibrated KLD/token agreement, bench/soak on the operator GPU, and
  the host-side ops (attention core, GDN scan, norms/RoPE/gating, sampler).
