# FEAT: Advertise Qwen4 capabilities end-to-end

Status: proposed
Priority: P1
Epic: epic-qwen4-support
Owner: unassigned
Acceptance: with a qwen4exp GGUF fixture (mmproj sibling present), `/v1/capabilities` advertises chat, plus vision only under the `vision` feature; moe-cache and spec-decode flags light up through the existing compile-flag + sibling-discovery machinery; `honkbox models show` prints `qwen4exp` verbatim.
Verification: `bun run test:server`, `cargo test --locked -p honkbox-llm-worker`; fixture-driven, no downloads
Links: `.tmp/research/qwen4-support-2026-12-05.md` §5 (`crates/llm-worker/src/{backend,lib,spec_decode}.rs` loud-refusal pattern; `crates/server/src/formats/capabilities.rs` kind/override-based) + §6 item 3
Resources: synthetic fixtures only; no per-arch capabilities table is added — architecture-agnostic advertisement stays the contract

## Change

- Add an integration test: qwen4exp GGUF + Q8_0 mmproj sibling →
  `capabilities.vision` true only when the `vision` feature is compiled in;
  absent sibling → chat only.
- Exercise `features.moe_cache` and the `spec_decode` surface (MTP:
  `--spec-type draft-mtp`) with the fixture; keep the loud-refusal pattern for
  unavailable features rather than a new allowlist.
- No expected change in `crates/registry`, `/v1/capabilities` logic, or
  `honkbox models show` — this ticket proves that claim with tests instead of
  assuming it.

## Acceptance criteria

- [ ] `/v1/capabilities` shows chat(+vision under feature) for the qwen4exp fixture; no vision advertisement without the mmproj sibling.
- [ ] moe-cache + spec-decode flags reflect compiled features with the fixture loaded.
- [ ] `honkbox models show` prints `qwen4exp` verbatim.
- [ ] No per-arch table introduced; advertisement logic untouched (test-only unless a defect surfaces).
