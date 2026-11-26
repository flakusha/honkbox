# TASK: /v1/capabilities honesty for the Ash LLM backend

Status: proposed
Priority: P2
Epic: epic-ash-llm-e2e
Owner: unassigned
Acceptance: `features.spec_decoding` / `features.kv_cache_quant` / `features.moe_cache` report false/absent when `--llm-backend ash` (they are llama.cpp compile/config facts); `tool_calling`, vision and audio-attachment flags reflect actual Ash support (likely all false initially). Research action A8.
Verification: `bun run codegen:check`; capabilities route test in `bun run test:server`
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §2, §3 A8, §4 row 8; `tree/feat-llamacpp-vulkan-perf` `routes/capabilities.rs:154-351` and `swap.rs:416-1207` (llama.cpp-only knob advertisement/validation); `FEAT-capabilities-api.md`; `TASK-llm-backend-ash-arm.md`
Resources: no GPU, no downloads; contract-test level

## Change

- Make capability feature flags backend-aware: llama.cpp-only features false/unset for the Ash backend; extend the capabilities contract test to cover the Ash case.

## Acceptance criteria

- [ ] `features.{spec_decoding,kv_cache_quant,moe_cache}` are false/absent for `--llm-backend ash`.
- [ ] `tool_calling`, vision, audio-attachment flags match actual Ash support.
- [ ] Contract test + `bun run codegen:check` green.
