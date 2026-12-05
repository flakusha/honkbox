# TASK: Ash-native synthetic proofs for granite-4.2 hybrid and LFM3 conv-hybrid

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P2
Epic: epic-llm-landscape-2026h2
Owner: unassigned
Acceptance: synthetic-GGUF end-to-end proofs exist under crates/ash-backend for the two post-Aug hybrid classes — granite-4.2's mamba-attention hybrid (granitehybrid) and LFM3's conv-hybrid — mirroring the existing qwen35 GDN pipeline tests, with causal and state-isolation tests passing on synthetic CPU-referenced fixtures.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-llm` new family modules; e2e pattern per `tests/ash_llm_pipeline.rs`.
Links: `.tmp/research/llm-landscape-review-2026-12-05.md` §1 (granite-4.2, LFM3 rows), §2 items 6 and 9, ticket 8; `vendor/…/src/models/{granite-hybrid,lfm3}.cpp` (reference semantics); `crates/ash-backend/src/llm/qwen35*` (existing GDN reference); epic-ash-llm-e2e (harness conventions).
Resources: synthetic fixtures and CPU golden vectors; no real weights, no GPU required; reuses the existing synthetic harness.

## Change

- Add an ash llm family module per class: granite-hybrid (mamba-2 blocks interleaved with attention) and lfm3 (short-conv + attention mix), loading from synthetic GGUF metadata only.
- Prove prefill/decode state isolation and causality with the established test shapes.
- Keep kernel work minimal: reuse existing GDN/conv primitives before adding new ones, and record any genuinely missing primitive in the module docs.

## Acceptance detail

- [ ] Both families decode synthetic fixtures end to end under ash-llm.
- [ ] Causality and state-isolation tests green.
- [ ] Missing-primitive list recorded (feeds future kernel tickets).

## Non-goals

No real-weight validation, no performance work, no multimodal towers, no llama.cpp parity gates (owned by epic-ash-llm-e2e).
