# BUG: Draft detection misses the dflash2 file-name token

<!-- markdownlint-disable MD013 MD060 -->

Status: done
Priority: P1
Epic: epic-llm-landscape-2026h2
Owner: unassigned
Acceptance: a draft GGUF named with the dflash2 token (or a dflash2-marked draft architecture) classifies as RootKind::Draft, while exact-token matches for eagle, eagle3, medusa, mtp and dflash are unchanged.
Verification: `cargo test --locked -p honkbox-registry` with a dflash2-named fixture and a dflash2-arch fixture; existing draft-detection tests stay green.
Links: `.tmp/research/llm-landscape-review-2026-12-05.md` §3 (draft-token detection row), ticket 3; `crates/registry/src/lib.rs:296-315` (is_draft_arch / is_draft_file_name exact-token matches); community dflash2 sidecars (Qwen3.6-35B-A3B-DFlash2, GLM-5.3-Flash-DFlash2 — HF API, 2026-12-05).
Resources: one synthetic fixture; no downloads; no server changes.

## Verified defect (2026-12-05)

- **[FACT]** `is_draft_file_name` token match uses exact equality (`matches!(token, "eagle" | "eagle3" | "medusa" | "mtp" | "dflash")`), so a `…-dflash2` file name fails the match although `dflash2.cpp` exists as an upstream draft model and dflash2 sidecars circulate in the wild.
- **[UNVERIFIED]** whether any dflash2 GGUF declares `general.architecture = dflash2` (would be covered by is_draft_arch once the token is added) or only the file-name path.

## Change

- Accept the `dflash2` token in both `is_draft_arch` and `is_draft_file_name` (or match the dflash prefix deterministically), keeping the exact-token contract for the existing five tokens.
- Add the fixture tests from TASK-llm-landscape-registry-fixtures for both classification paths.

## Acceptance detail

- [x] dflash2-named draft file classifies as draft.
- [x] dflash2-marked draft arch classifies as draft (already covered by the existing `dflash` substring; pinned by test).
- [x] No regression on eagle/eagle3/medusa/mtp/dflash and no false positives on ordinary model names containing these substrings as file-name tokens.

## Outcome

**Header evidence (range read, 2026-12-05, worktree scratch `.tmp/qwen4-lane/headers/dflash2-q4km.txt`):** `z-lab/Qwen3.8-27B-DFlash2-GGUF/Qwen3.8-27B-DFlash2-Q4_K_M.gguf` declares `general.architecture = dflash` and tags `dflash2`; the `2` appears only in the file name. This resolves the ticket's UNVERIFIED item in favour of the file-name path. A hypothetical `dflash2` arch id is already covered by `is_draft_arch`'s `dflash` substring and is pinned by a fixture test.

`crates/registry/src/lib.rs` adds `dflash2` to the exact file-name token set; `is_draft_arch` is unchanged. `crates/registry/src/landscape_tests.rs` pins the DFlash2 file-name and arch paths, all five existing tokens, and a longer ordinary stem (`qwen-dflash2ish-checkpoint.gguf`) that must stay an LLM.

| Gate | Result |
|---|---|
| `cargo fmt --all -- --check` | PASS |
| `cargo test --locked -p honkbox-registry` (serialized, codegen target dir) | PASS - 79 lib + 6 integration, 0 failed |
| `bun run size` / `bun run lint:padding` / `bun run docs:check` | PASS |
| `giwt plan check-links` | PASS |

Gaps: no speculative runtime change; worker-side acceptance is covered by TASK-llm-landscape-spec-decode-matrix.

## Non-goals

No spec-decode runtime changes; no loader-side draft support (upstream owns dflash2.cpp); no rename of the existing tokens.
