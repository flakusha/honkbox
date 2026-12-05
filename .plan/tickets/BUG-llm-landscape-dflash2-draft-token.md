# BUG: Draft detection misses the dflash2 file-name token

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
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

- [ ] dflash2-named draft file classifies as draft.
- [ ] dflash2-marked draft arch classifies as draft.
- [ ] No regression on eagle/eagle3/medusa/mtp/dflash and no false positives on ordinary model names containing these substrings as file-name tokens.

## Non-goals

No spec-decode runtime changes; no loader-side draft support (upstream owns dflash2.cpp); no rename of the existing tokens.
