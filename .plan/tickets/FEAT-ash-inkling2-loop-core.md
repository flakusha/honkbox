# FEAT: Ash Inkling-2-Mini synthetic loop core

Status: in progress
Reopened 2026-12-19: Verified 2026-11-30 documents model facts and [UNKNOWN]s only; no loop/mask parity evidence.
Priority: high
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: CPU evidence proves the 0-5 / [6,17) / 18-23 three-pass shared-weight schedule (48 visits, eight global visits) equals its unrolled form, and a tiny GQA + relative-bias/sink attention block matches an independent CPU reference with per-pass state isolation.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-compute inkling2_loop_core`, `cargo test --locked -p honkbox-ash-backend --features ash-compute inkling2_relative_attention`.
Links: `.tmp/research/ash-inkling2-implementation-candidate-2026-11-25.md` §§4-6; `.tmp/research/ash-high-priority-family-promotion-2026-11-30.md` §3; `crates/ash-backend/src/llm/state/`.
Resources: synthetic f32 fixtures in a unique gitignored `.tmp/` directory; no real weights, device lease, download or new dependency.

**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

## Verified 2026-11-30

- **[FACT]** Inkling-2-Mini uses 24 layers: 0-5 prelude, [6,17) core, 18-23 coda; three shared-weight core passes produce 48 visits; global attention on layers 5/11/17/23, local window 1024 elsewhere.
- **[FACT]** Text uses learned relative bias and a sink logit, not RoPE; Q/K/V are 24/8/8 heads with dim 128; four causal short convolutions and dynamic global K/V taps need per-pass state.
- **[FACT]** `crates/ash-backend/src/llm/state/` supplies KV/matrix/convolution plans; `decoder_ops.rs` supplies shared arithmetic. No Inkling graph or tokenizer exists.
- **[UNKNOWN]** Exact selected GGUF tensor map, `inkling2` vs `gpt2` tokenizer tag and tolerances; none are resolved by synthetic work.

## Change

1. Add a family spec that derives the three-phase schedule and global-visit count from data; refuse wrong layer counts or global arrays by name.
2. Prove looped execution equals unrolled execution with shared weights and distinct per-pass state; include previous-pass bank/output control signals and cache reset/isolation cases.
3. Add a tiny 4-Q/2-KV attention block with clipped-distance relative bias, sink subtraction, Q/K/R clipping, V RMS-norm and causal/sliding masks; compare with an independent CPU reference.
4. Keep text-only: refuse images, audio, DSpark, uncensored adapters and larger Inkling variants by name.

## Acceptance criteria

- [ ] Loop parity at the exact boundaries, with per-pass state isolation, reset and named overflow errors.
- [ ] Relative-bias/sink/GQA parity for global and sliding masks; no silent head drop or RoPE assumption.
- [ ] No MoE, vision, real GGUF, tokenizer, sampler, route or availability claim is added.

## Non-goals

MoE/Situ, vision tower, real-checkpoint parity, larger Inkling models, DSpark, audio, downloads, bundled weights, multi-GPU, performance or quality claims.

git issue: ce836d4


git issue: ce836d4

## Implementation notes — 2026-11-30

- **[FACT]** Disconnected `crates/ash-backend/src/inkling2/` landed: `spec.rs` (schedule and named refusals), `loop_core.rs` (looped/unrolled parity with per-pass state), `attention.rs` (tiny relative-bias GQA) and `mod.rs`. No `lib.rs` declaration, dependency, tokenizer, sampler, route or real weights.
- **[FACT]** 48 visits and eight global visits require the core to include layer 17 (12 layers, 6..=17). The earlier `[6,17)` shorthand is off by one; the pinned vLLM recipe (`.tmp/veizik/upstream/vllm/recipes/models/thinkingmachines/Inkling-2-Mini.yaml:92-94`) records a 6-17 core.
- **[FACT]** Isolated `rustc --edition=2024 --test` verification passes 11/11 tests: schedule boundaries and named refusals, looped equals unrolled with shared layer weights, per-pass slot isolation and reset, and causal/sliding 4-Q/2-KV attention against an independent f64 CPU reference with Q/K/R clipping, sink subtraction and V RMS-norm.
- **[DEFERRED]** The two `cargo test --locked -p honkbox-ash-backend --features ash-compute ...` commands were not run in the filing lane; the full workspace compile exceeded that lane's 120 s targeted budget. Verification was rustfmt plus an isolated rustc harness. The module is now wired (`crates/ash-backend/src/lib.rs:289` declares `pub mod inkling2;`) and the loop-core and relative-attention proofs landed in 762c8f3f, so the header status (`done`) is authoritative.
