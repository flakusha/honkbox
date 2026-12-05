# TASK: Watch — Molmo3, ERNIE-5.5, olmicro and dense-Qwen4/SmolLM follow-ups

<!-- markdownlint-disable MD013 MD060 -->

Status: proposed
Priority: P3
Epic: epic-llm-landscape-2026h2
Owner: unassigned
Acceptance: a dated watch note in .tmp/research/ tracks when upstream llama.cpp lands support for Molmo3, olmicro and Ernie5_5 archs (absent from the vendored rev, verified 2026-12-05), plus any dense-Qwen4, SmolLM4 or distilled small-model releases from the watched orgs, each with a verdict: file a follow-up ticket or close the watch item.
Verification: watch note committed under `.tmp/research/` with HF API and upstream llama.cpp citations and access dates; no code changes.
Links: `.tmp/research/llm-landscape-review-2026-12-05.md` §0 (missing archs), §1 (Molmo3/olmicro/ERNIE rows), ticket 9; `TASK-llm-landscape-vendor-bump-survey.md` (post-bump re-check); `.tmp/research/qwen4-support-2026-12-05.md` §6 (dense-Qwen4 watch item — same pattern).
Resources: HF API and GitHub reads only (mind the unauth rate limit); no downloads.

## Change

- Create the watch note with the four verified-absent archs, the watched orgs (allenai, baidu, Qwen, HuggingFaceTB) and explicit auto-close criteria (e.g. upstream commit merged + community GGUF availability).
- On trigger, file the follow-up ticket under this epic with priority sized from community signal.

## Acceptance detail

- [ ] Watch note exists with dates, citations and criteria.
- [ ] Re-checked once after the vendor bump lands.

## Non-goals

No speculative implementation ahead of upstream support; no downloads; no license negotiation.
