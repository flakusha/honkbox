# TASK: /v1/capabilities honesty for the Ash LLM backend

Status: done
Priority: P2
Epic: epic-ash-llm-e2e
Owner: ash-e2e-impl
Acceptance: `features.spec_decoding` / `features.kv_cache_quant` / `features.moe_cache` report false/absent when `--llm-backend ash` (they are llama.cpp compile/config facts); `tool_calling`, vision and audio-attachment flags reflect actual Ash support (likely all false initially). Research action A8.
Verification: `bun run codegen:check`; capabilities route test in `bun run test:server`
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §2, §3 A8, §4 row 8; `tree/feat-llamacpp-vulkan-perf` `routes/capabilities.rs:154-351` and `swap.rs:416-1207` (llama.cpp-only knob advertisement/validation); `FEAT-capabilities-api.md`; `TASK-llm-backend-ash-arm.md`
Resources: no GPU, no downloads; contract-test level

## Change

- Make capability feature flags backend-aware: llama.cpp-only features false/unset for the Ash backend; extend the capabilities contract test to cover the Ash case.

## Acceptance criteria

- [x] `features.{spec_decoding,kv_cache_quant,moe_cache}` are false/absent for `--llm-backend ash`.
- [x] `tool_calling`, vision, audio-attachment flags match actual Ash support.
- [x] Contract test + `bun run codegen:check` green.

## Outcome

- `crates/server/src/routes/capabilities.rs`: split the backend predicate into a pure `llama_cpp_serves(backend_id, swap_active)`; added `ash_llm_serves_chat`. `spec_decoding.enabled`, `moe_cache`, and the widened `kv_quant` list now all require the llama.cpp pipeline to actually serve chat. When the `ash-llm` backend serves chat: `kv_quant` is empty, `vision.built` is `false` with `models: 0`, and the top-level `tools` block is omitted (Ash LLM has no vision or tool-calling path yet). No wire fields are added or removed, so `codegen:check` is unaffected.
- Contract tests: `non_llama_backends_do_not_serve_llama_cpp_features` (pure predicate truth table, in `capabilities.rs`) and `ash_llm_capabilities_are_honest` (full document via a `FakeAshLlm` pipeline, in `tests/capabilities.rs`; needs no GPU or the `ash-llm` feature).
- Also fixed pre-existing drift in `crates/server/tests/fixtures/capabilities-v1.paths`: it omitted the always-serialized `features.{kv_quant,moe_cache,spec_decoding.enabled,spec_decoding.max_draft}` paths, so `capabilities_key_paths_match_golden_fixture` failed before this lane touched the file (the fixture and the fields were committed together in the `e2390e9` squash). Appended the four lines in sorted order.
- Verified: `cargo test --locked -p honkbox-server --test capabilities` — 334 passed, 0 failed (was 333/1 on the stale fixture). `cargo clippy --locked -p honkbox-server --all-targets -- -D warnings` and `--features ash-llm -- -D warnings` — exit 0. `cargo test --locked -p honkbox-server --bin honkbox` — 330 passed.
