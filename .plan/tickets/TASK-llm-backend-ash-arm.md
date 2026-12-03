# TASK: Add LlmBackend::Ash server arm

Status: done
Priority: P1
Epic: epic-ash-llm-e2e
Owner: ash-e2e-impl
Acceptance: `LlmBackend::Ash` variant + `make_llm` arm behind the existing server `ash-llm` feature (currently dead at `crates/server/Cargo.toml:126`); `--llm-backend ash --llm-model llm:<slug>` constructs the pipeline; feature-off build compiles and exits loudly naming the absence, mirroring `SttBackend::AudioCpp`. Research action A3.
Verification: `cargo check -p honkbox-server --features ash-llm` and without; `bun run test:server`
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §1.2, §3 A3, §4 row 3; `crates/server/src/backends.rs:14-23` (`LlmBackend` = `Stub | LlamaCpp | Attached`, no Ash arm), `:57-99` (`make_llm`), `:125-160` (`SdBackend::Ash` pattern to copy), `:99` (backend-agnostic `Arc<dyn LlmPipeline>` seam); `crates/server/Cargo.toml:126` (`ash-llm` feature defined but zero uses in `crates/server/src`)
Resources: no CI downloads; no GPU required for the compile/feature gates

## Change

- Add the `Ash` variant and `make_llm` arm in `crates/server/src/backends.rs`, gated by the `ash-llm` server feature; loud exit-1 when the feature is off (same promotion pattern as `SdBackend::Ash`).
- Chat/streaming/cancel need no changes — the routes are backend-agnostic at the `Arc<dyn LlmPipeline>` seam.

## Acceptance criteria

- [x] `--llm-backend ash --llm-model llm:<slug>` constructs `AshLlmPipeline` with the feature on.
- [x] Feature-off build compiles and names the absence loudly.
- [x] No dead wiring left: the `ash-llm` feature has at least one real use in `crates/server/src`.

## Outcome

- Added `ASH_LLM_COMPILED` and `LlmBackend::Ash` to `crates/server/src/backends.rs`, with a `make_llm` arm gated by `#[cfg(feature = "ash-llm")]` (resolves the slug, creates a headless `VulkanDevice`, and constructs `AshLlmPipeline::new(device)`) and a loud exit-1 message naming the absent `ash-llm` feature under `#[cfg(not(feature = "ash-llm"))]` (mirroring `SttBackend::AudioCpp`).
- Updated `fn chat` in `crates/server/src/main.rs` to scan models for `LlmBackend::Ash`.
- Added CLI/promotion tests in `crates/server/src/tests.rs` and `crates/server/tests/ash_promotion.rs`.
- Verified:
  - `cargo check --locked -p honkbox-server --features ash-llm` — exit 0.
  - `cargo check --locked -p honkbox-server --no-default-features` — exit 0.
  - `cargo clippy --locked -p honkbox-server --features ash-llm -- -D warnings` — exit 0.
  - `cargo test --locked -p honkbox-server --test ash_promotion` — 321 passed, 0 failed.
  - `honkbox logits --llm-backend ash` (default build, `ash-llm` feature off) — exit 1 naming the missing `ash-llm` cargo feature.
