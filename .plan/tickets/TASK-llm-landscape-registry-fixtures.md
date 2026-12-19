# TASK: Registry fixtures for the LLM-landscape shortlist archs

<!-- markdownlint-disable MD013 MD060 -->

Status: done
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

- [x] One fixture per shortlist arch loads and classifies as LLM with the expected context key.
- [x] Draft fixtures classify via both arch-id and file-name token paths.
- [x] Tests green at the pinned vendor rev.
- [ ] Post-bump leg partially evidenced: vendored tree 0.12.0-bump compiles and llm-worker loader tests pass 2026-12-18, but the shortlist landscape fixtures have not been loaded against the bumped vendored type cases; keep with the vendor/smoke lane.

Deferred 2026-12-19: post-bump fixture loading is only partially evidenced and needs a quiet cargo slot per the box text.

## Outcome

`crates/registry/src/fixtures.rs` gains a minimal `landscape(arch, blocks, context, file_type, name)` header writer and named fixtures for qwen35 (64L), qwen35moe (40L), gemma4 E2B/E4B/26B-A4B/31B (35/42/30/60L), lfm3, lfm2moe, mistral3 and granite. The published granite arch id is `granite`, not `granitehybrid`; E2B/31B layer counts come from the captured `config.json` files, all other geometry from ranged header reads in `.tmp/qwen4-lane/headers/`. `crates/registry/src/landscape_tests.rs` pins kind, verbatim arch, context length and block count for each family, plus draft fixtures on the arch-id path (`eagle3`, `medusa`, `dflash`) and the file-name-token path (`mtp` with no declared arch). No registry allowlist or server route was touched.

| Gate | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS |
| `cargo test --locked -p honkbox-registry` (serialized, codegen target dir) | EXIT 0; per-suite counts not recorded |
| `cargo test --locked -p honkbox-llm-worker` (vendored type-case split) | PASS 2026-12-18 post-bump - 101 lib + 2 constrained_output_eval + 4 vision_ingest_contract passed, 0 failed, 1 ignored (real-backend eval) |
| `bun run size` / `bun run lint:padding` / `bun run docs:check` | PASS |
| `giwt plan check-links` | PASS |

Post-bump leg PARTIAL 2026-12-18: `bun scripts/vendor-patches.ts sync` PASS (12 patches), `cargo test --locked -p honkbox-registry` EXIT 0 (per-suite counts not recorded; both runs EXIT 0), `cargo test --locked -p honkbox-llm-worker` EXIT 0 against the bumped vendored tree, both under `CARGO_TARGET_DIR=/tmp/cargo-honkbox` off master `2a55533b`. PARTIAL because the llm-worker post-bump run exercises only qwen4/qwen4exp fixtures; the qwen35/gemma4/lfm3/lfm2moe/mistral3/granite/draft landscape fixtures are loaded only by vendor-independent `honkbox-registry` tests, never against the bumped vendored `src/models/` type cases. Gaps: any tensor-correctness check stays with the smoke lane; file-type numbers are fixture-only where no header was captured.

## Non-goals

No tensor-correctness fixtures (owned by the smoke ticket); no ash-backend work; no server route changes.
