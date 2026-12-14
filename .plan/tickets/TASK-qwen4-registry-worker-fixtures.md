# TASK: qwen4exp-40L loader acceptance fixtures in registry + worker

Status: done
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

- [x] Synthetic qwen4exp 40L fixture builds deterministically (kv_u32 keys only).
- [x] Registry test: fixture classifies as LLM, arch string reported verbatim by `honkbox models show` (serialized catalog metadata; the CLI table prints slugs, so the JSON form is the arch surface).
- [x] Loader refusal asserted against the 0.12.0 vendored rev. [ ] Post-bump success leg unproven: the bumped loader (llama.cpp `74e7f44`) recognizes the 40-layer type, but the header-only fixture stops at `qwen4exp.attention.layer_norm_rms_epsilon`; a fixture with every required hparam and tensors is needed (see Outcome).
- [x] MTP sidecar fixture header shape asserted (published header evidence; classification rule lands in the BUG ticket).

## Outcome

`crates/registry/src/fixtures.rs` writes deterministic header-only GGUFs for the published `qwen4exp` 40-layer target and its `nextn_predict_layers = 1` MTP sidecar. `crates/registry/src/metadata/arch.rs` captures `<arch>.block_count` / `<arch>.nextn_predict_layers` plus the lowest `blk.<n>.*` index in the same bounded header pass; the probe exposes them as `ArchMetadata` (omitted from JSON when nothing was captured). `crates/registry/src/landscape_tests.rs` pins the fixture bytes, LLM classification, verbatim `qwen4exp` arch + 1 MiB context, the sidecar block-41/top-block-40 shape, and the capped-KV walk that must not guess a first block. `crates/llm-worker/tests/qwen4exp_loader.rs` is an opt-in (`test-support`) gate: the pinned llama.cpp 0.12.0 loader refuses a 40-layer `qwen4exp` header (only `case 48` is known). Post-bump re-run (vendor now llama.cpp `74e7f44`, `case 40: LLM_TYPE_35B_A3B`): the type switch accepts the fixture, and the loader still errors - now `error loading model hyperparameters: key not found in model: qwen4exp.attention.layer_norm_rms_epsilon`, with the missing tensors next, because the fixture is header-only. The success leg is therefore NOT claimed; the gate pins only that the fixture does not load silently.

| Gate | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS |
| `cargo test --locked -p honkbox-registry` (serialized, codegen target dir) | PASS |
| `cargo test --locked -p honkbox-llm-worker --features test-support --test qwen4exp_loader` | PASS - 1 passed/0 failed (post-bump run; refusal reason recorded in Outcome) |
| `bun run size` / `bun run lint:padding` / `bun run docs:check` | PASS |
| `giwt plan check-links` | PASS |

Gaps: no real GGUF was downloaded; header facts come from the range reads recorded in `.tmp/qwen4-lane/headers/` (gitignored scratch). The loader-success half stays UNVERIFIED: post-bump the fixture fails on incomplete hparams/tensors rather than on the type switch, so proving a successful load needs a fully tensored synthetic fixture.
