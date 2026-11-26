# TASK: Add LlmBackend::Ash server arm

Status: proposed
Priority: P1
Epic: epic-ash-llm-e2e
Owner: unassigned
Acceptance: `LlmBackend::Ash` variant + `make_llm` arm behind the existing server `ash-llm` feature (currently dead at `crates/server/Cargo.toml:126`); `--llm-backend ash --llm-model llm:<slug>` constructs the pipeline; feature-off build compiles and exits loudly naming the absence, mirroring `SttBackend::AudioCpp`. Research action A3.
Verification: `cargo check -p honkbox-server --features ash-llm` and without; `bun run test:server`
Links: `.tmp/research/ash-e2e-testing-required-actions-2026-12-03.md` §1.2, §3 A3, §4 row 3; `crates/server/src/backends.rs:14-23` (`LlmBackend` = `Stub | LlamaCpp | Attached`, no Ash arm), `:57-99` (`make_llm`), `:125-160` (`SdBackend::Ash` pattern to copy), `:99` (backend-agnostic `Arc<dyn LlmPipeline>` seam); `crates/server/Cargo.toml:126` (`ash-llm` feature defined but zero uses in `crates/server/src`)
Resources: no CI downloads; no GPU required for the compile/feature gates

## Change

- Add the `Ash` variant and `make_llm` arm in `crates/server/src/backends.rs`, gated by the `ash-llm` server feature; loud exit-1 when the feature is off (same promotion pattern as `SdBackend::Ash`).
- Chat/streaming/cancel need no changes — the routes are backend-agnostic at the `Arc<dyn LlmPipeline>` seam.

## Acceptance criteria

- [ ] `--llm-backend ash --llm-model llm:<slug>` constructs `AshLlmPipeline` with the feature on.
- [ ] Feature-off build compiles and names the absence loudly.
- [ ] No dead wiring left: the `ash-llm` feature has at least one real use in `crates/server/src`.
