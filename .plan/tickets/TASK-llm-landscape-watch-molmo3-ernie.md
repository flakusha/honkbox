# TASK: Watch — Molmo3, ERNIE-5.5, olmicro and dense-Qwen4/SmolLM follow-ups

<!-- markdownlint-disable MD013 MD060 -->

Status: in progress
Priority: P3
Epic: epic-llm-landscape-2026h2
Owner: docs-contracts-lane
Acceptance: a dated watch note in .tmp/research/ tracks when upstream llama.cpp lands support for Molmo3, olmicro and Ernie5_5 archs (absent from the vendored rev, verified 2026-12-05), plus any dense-Qwen4, SmolLM4 or distilled small-model releases from the watched orgs, each with a verdict: file a follow-up ticket or close the watch item.
Verification: watch note committed under `.tmp/research/` with HF API and upstream llama.cpp citations and access dates; no code changes.
Links: `.tmp/research/llm-landscape-review-2026-12-05.md` §0 (missing archs), §1 (Molmo3/olmicro/ERNIE rows), ticket 9; `TASK-llm-landscape-vendor-bump-survey.md` (post-bump re-check); `.tmp/research/qwen4-support-2026-12-05.md` §6 (dense-Qwen4 watch item — same pattern).
Resources: HF API and GitHub reads only (mind the unauth rate limit); no downloads.

## Change

- Create the watch note with the four verified-absent archs, the watched orgs (allenai, baidu, Qwen, HuggingFaceTB) and explicit auto-close criteria (e.g. upstream commit merged + community GGUF availability).
- On trigger, file the follow-up ticket under this epic with priority sized from community signal.

## Acceptance detail

- [x] Watch note exists with dates, citations and criteria.
- [x] Re-checked once after the vendor bump lands.
  (2026-12-20, llama-cpp-sys-4 0.12.0 bump: re-check section
  `## Re-check (wave28 H3, 2026-12-20)` in
  `.tmp/research/llm-landscape-watch-molmo3-ernie-olmicro-2026-12-06.md`.
  All four archs still absent from vendored 0.12.0 and upstream master
  `src/llama-arch.cpp`; Molmo3 and ERNIE-5.5 now have community GGUF quants on
  HF (trigger GGUF half met, arch half unmet) — all four stay watch items.)

## Non-goals

No speculative implementation ahead of upstream support; no downloads; no license negotiation.


## Outcome (docs-contracts-lane, 2026-12-06)

Watch note written (scratch, gitignored, NOT committed):
`.tmp/research/llm-landscape-watch-molmo3-ernie-olmicro-2026-12-06.md`
(main checkout). Re-checked 2026-12-06 via `llama.cpp` master
`src/llama-arch.cpp` raw fetch and unauthenticated HF API queries (access date
2026-12-06, URLs in the note): Molmo3, `Ernie5_5` and olmicro archs are still
ABSENT upstream (only `ernie4_5`/`ernie4_5-moe` exist; Qwen4 is still
`qwen4exp` only); `allenai/Molmo3-4B`/`-8B`, `baidu/ERNIE-5.5-Flash-*`
(preview, BF16/FP8), and `allenai/olmicro-{275m,450m,810m,1.4b,2.7b}-base`
are published on HF. Verdicts in the note: all four stay watch items; the
Molmo3 and ERNIE-5.5 triggers are the closest (file follow-ups when the arch
lands + GGUF quants exist). No follow-up tickets filed (trigger unmet).
Auto-close criteria stated in the note.

Gates: doc-only scratch note; ticket file is the only committed change.
- PASS `bun run audit:plan-refs` and `bun run plan:index:check` (run this
  lane, ~0.2 s each) — both clean.

Risks: none; re-check after the next vendor bump (per ticket link).
