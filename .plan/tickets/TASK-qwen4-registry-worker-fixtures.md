# TASK: qwen4exp-40L loader acceptance fixtures in registry + worker

Status: proposed
Priority: P0
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: synthetic `qwen4exp` GGUF fixtures (40-layer, `LLM_TYPE_35B_A3B` kv_u32 geometry) exist and the test suite proves the vendored 0.12.0 loader refuses them (unknown type) and the bumped tree (ticket 1) loads them; the MTP-sidecar draft classification path is asserted for whatever arch/filename the ggml-org sidecars actually carry.
Verification: `cargo test --locked -p honkbox-registry`, `cargo test --locked -p honkbox-llm-worker`, `bun run test:server`
Links: `.tmp/research/qwen4-support-2026-12-05.md` §5 (registry arch-agnostic evidence, `src/metadata.rs:238-273`, draft detection `lib.rs:294-315`) + §6 item 2; fixture pattern `crates/ash-backend/tests/ash_llm_pipeline.rs` (synthetic kv_u32 `qwen4exp.*` keys)
Resources: synthetic fixtures only (no model downloads); registry needs no arch allowlist change — classification is metadata-driven; no CI network

## Change

- Add a synthetic qwen4exp 40-layer GGUF fixture writer (kv_u32
  `qwen4exp.block_count = 40`, expert counts per the 35B-A3B geometry) reusing
  the synthetic-GGUF harness pattern already proven in
  `tests/ash_llm_pipeline.rs`.
- Registry test: `qwen4exp` GGUFs classify as LLM with context length read
  from `<arch>.context_length` — no code change expected.
- Worker/loader split gate: pre-bump, the vendored loader refuses
  (`LLM_TYPE_UNKNOWN` from `case 48`-only `qwen4exp.cpp:168-171`); post-bump
  (ticket 1), the same fixture loads. Encode both states so the ticket-1 gate
  is mechanical.
- Assert MTP-sidecar draft classification (see
  `BUG-qwen4-mtp-sidecar-classification.md`) with a fixture matching the
  ggml-org sidecar naming/arch; mark the expectation UNVERIFIED until a real
  sidecar header is inspected.

## Acceptance criteria

- [ ] Synthetic qwen4exp 40L fixture builds deterministically (kv_u32 keys only).
- [ ] Registry test: fixture classifies as LLM, arch string reported verbatim by `honkbox models show`.
- [ ] Loader refusal asserted against the 0.12.0 vendored rev; loader success asserted after ticket 1 lands.
- [ ] MTP sidecar fixture classification asserted (or the no-op recorded in the BUG ticket).
