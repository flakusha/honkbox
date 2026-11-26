# TASK: Ash LLM model-fixture policy

Status: proposed
Priority: P2
Epic: epic-ash-llm-e2e
Owner: unassigned
Acceptance: documented fixture matrix — which GGUF fits the Ash qwen35 gate; a tiny GGUF only helps if it is Qwen3.5-architecture-shaped (a generic tiny GGUF will not load into the hybrid kernels); the honest fixture today is the Q4_K_M Qwen3.5-9B user artifact behind `HONKBOX_ASH_QWEN35_MODEL`; Q8_0/F32 vs Q4_K_M needs stated (only Q8_0 dequant is real today); no CI downloads, opt-in only. Research action A6.
Verification: docs review; `bun run audit:ash-provenance`
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §3 A6, §4 row 6; `crates/registry/src/lib.rs` (scan-based `llm:<path>.gguf` registry, no baked slugs); `FEAT-ash-qwen35-dense.md` (verification block with the 9B fixture manifest); `TASK-ash-gguf-reader.md`, `TASK-ash-gguf-q8_0-dequant.md`
Resources: no CI downloads; GPU opt-in `--include-ignored`; fixture chosen by running `honkbox models show` to pick a local GGUF (`HONKBOX_ASH_QWEN35_MODEL` overrides with a path/slug); lavapipe only for synthetic tests. A local Qwen3.5-9B Q4_K_M GGUF is available; a tiny Qwen3.5-shaped GGUF is still unverified.

## Change

- Document the fixture matrix in the ticket/docs the parity and decode tests reference: artifact shape requirement (Qwen3.5 hybrid), quantization constraints, provenance/digest/license requirements, and the env-var contract.

## Acceptance criteria

- [ ] Fixture matrix documented and referenced by the decode/parity tickets.
- [ ] `bun run audit:ash-provenance` stays green for the declared fixtures.
- [ ] CI downloads nothing; all model access opt-in behind env vars.
