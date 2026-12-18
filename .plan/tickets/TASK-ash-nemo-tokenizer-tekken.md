# TASK: Ash Nemo tekken tokenizer support (P2.1)

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P2
Epic: epic-ash-native-families
Owner: unassigned
Acceptance: ash tokenizer (crates/ash-backend/src/tokenizer) gains tekken (n4-v6, ~262k vocab) decode/encode for the Mistral NemoChonk family, or a documented GGUF-converted vocab path, so a converted checkpoint can tokenize end to end.
Verification: `cargo test --locked -p honkbox-ash-backend --features ash-llm` tokenizer tests; round-trip on a recorded prompt.
Links: `.tmp/intercom/PLAN-nemo-ash-llama-2026-12-18.md` Backend A P2.1; crates/ash-backend/src/tokenizer (qwen35 BPE, gguf_bpe).
Resources: research into tekken decoder (tiktoken-style?) before impl; GGUF availability.

## Change

- Determine tekken encoding (research first) and either implement a decoder or consume a GGUF-converted vocab.
- Wire into the Nemo family loader once P2.2 lands.

## Acceptance criteria

- [ ] Tekken vocab loads and round-trips a recorded prompt.
- [ ] Documented dependency on GGUF availability (no silent fallback).

## Non-goals

No llama.cpp path, no training, no perf.

git issue: 8abf4ae
