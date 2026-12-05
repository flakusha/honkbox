# TASK: Per-family Vulkan (RDNA3) smoke validation for the shortlist

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P1
Epic: epic-llm-landscape-2026h2
Owner: unassigned
Acceptance: each shortlist model family (Qwen3.8-27B, gemma-4-26B-A4B, gemma-4-E4B, LFM3-1.7B, LFM2.5-8B-A1B, Devstral-Small-2-24B, granite-4.2-30b) loads on the vendored-or-bumped llama.cpp Vulkan backend on the RX 7900 XTX, generates at least 32 tokens, and the result is logged per model+quant with tok/s; any family that fails records the upstream issue instead of a workaround.
Verification: operator-run smokes with local fixtures logged to `.tmp/intercom/` evidence files (model family, quant, backend flags, tok/s, any warnings); no CI runs.
Links: `.tmp/research/llm-landscape-review-2026-12-05.md` §2 (ranked shortlist), §3, ticket 4; `TASK-llm-landscape-vendor-bump-survey.md` (dependency); no RDNA3 reports exist for any post-Aug model as of 2026-12-05 (UNVERIFIED absence, research §3).
Resources: operator-supplied GGUFs and mmproj files locally; 24 GB VRAM GPU; no CI downloads.

## Change

- Run one smoke per family per tier: 24 GB tier (Qwen3.8-27B Q4_K_M, gemma-4-31B/26B-A4B, Devstral, granite-4.2), 12 GB tier (gemma-4-E4B, LFM2.5-8B-A1B, LFM3-1.7B).
- Record load result, generation, memory headroom, and whether mmproj/vision paths engage.
- File upstream issues for loader or Vulkan kernel failures instead of patching in-repo.

## Acceptance detail

- [ ] Seven families smoked with logged evidence lines.
- [ ] Each family marked pass, or a linked upstream issue.
- [ ] Memory fit at the stated quant confirmed (no host-spill surprise).

## Non-goals

No performance tuning, no CPU-lane validation, no Windows/macOS, no capability advertisement (next ticket), no weight hosting.
