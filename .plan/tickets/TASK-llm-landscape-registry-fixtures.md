# TASK: Registry fixtures for the LLM-landscape shortlist archs

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P0
Epic: epic-llm-landscape-2026h2
Owner: unassigned
Acceptance: synthetic GGUF fixtures exist for qwen35 (27B layer count), qwen35moe (35B-A3B shape), gemma4 (31B / 26B-A4B / E4B layer counts), lfm3, lfm2moe, mistral3 and granitehybrid; each classifies as LLM with correct context length, and draft-shaped fixtures classify as drafts, at both the current vendored rev and post-bump.
Verification: `cargo test --locked -p honkbox-registry`; fixture loading asserted against the vendored `src/models/` type cases (qwen35.cpp case 64, gemma4.cpp cases 30/35/42/60) before and after the bump.
Links: `.tmp/research/llm-landscape-review-2026-12-05.md` §1, §3, ticket 2; `crates/registry/src/lib.rs:296-315` (draft detection); `crates/registry/src/metadata.rs:238-273`; `vendor/llama-cpp-sys-4-0.12.0/llama.cpp/src/models/{qwen35,gemma4}.cpp`; `tests/ash_llm_pipeline.rs` synthetic-GGUF harness pattern.
Resources: synthetic in-repo GGUF fixtures only (kv_u32 keys per arch); no weight downloads; existing registry test harness.

## Change

- Add one minimal synthetic GGUF per shortlist arch carrying only the metadata keys registry reads (general.architecture, context length, layer count matching the vendored type-case dispatch).
- Add draft-shaped fixtures (mtp, eagle, dflash) asserting RootKind::Draft classification.
- Pin the classification contract in unit tests so the vendor bump cannot silently change kind or context parsing.

## Acceptance detail

- [ ] One fixture per shortlist arch loads and classifies as LLM with the expected context key.
- [ ] Draft fixtures classify via both arch-id and file-name token paths.
- [ ] Tests green pre- and post-vendor-bump (run the post-gate first where possible).

## Non-goals

No tensor-correctness fixtures (owned by the smoke ticket); no ash-backend work; no server route changes.
