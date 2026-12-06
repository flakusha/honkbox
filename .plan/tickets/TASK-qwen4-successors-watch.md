# TASK: Research note — dense Qwen4 / Coder / Embedding / Image successors

Status: in-progress
Priority: P3
Epic: epic-qwen4-support
Owner: docs-contracts-lane
Acceptance: a dated research note in `.tmp/research/` recording the state of Qwen4 successors (dense 4B/27B community hints, Coder/Embedding/Rerank/Omni/TTS/Qwen-Image) as of its writing, with follow-up tickets filed only for released weights.
Verification: note exists, dated, sources linked; HF API query recorded (author=Qwen search=Qwen4)
Links: `.tmp/research/qwen4-support-2026-12-05.md` §1 (absence verified 2026-12-05; dense hints UNVERIFIED, seen only in https://github.com/enwove/flyx/pull/119); Qwen4-Max press release https://www.alibabacloud.com/en/press-room/alibaba-unveils-qwen4-max
Resources: read-only research; no implementation, no downloads

## Change

- Watch the `Qwen/` HF org; when weights land, verify via HF API (not
  community rumor), capture config deltas vs 35B-A3B (layer count, dense vs
  MoE-only, tokenizer specials), and file follow-up tickets scoped to the
  actual release.
- Track whether upstream llama.cpp adds a real `LLM_ARCH_QWEN4*` or keeps
  extending `qwen4exp` (affects vendor patches and ash loader naming).

## Acceptance criteria

- [x] Dated note in `.tmp/research/` with HF API query evidence and links.
- [ ] Each candidate release classified: no-op / vendor-bump / ash family candidate.
- [x] UNVERIFIED community hints kept explicitly marked as such.


## Outcome (docs-contracts-lane, 2026-12-06)

Dated note written: `.tmp/research/qwen4-successors-watch-2026-12-06.md`
(main checkout, gitignored scratch). HF API query evidence recorded
(`author=Qwen search=Qwen4` returns only `Qwen4-35B-A3B` and `-FP8` as of
2026-12-06): no dense 4B/27B, no Coder/Embedding/Rerank/Omni/TTS/Image
successors released. Upstream `llama.cpp` master still has no real
`LLM_ARCH_QWEN4*` (only `qwen4exp`) — recorded as the naming/vendor-patch
watch fact. Dense-hint rumor kept explicitly UNVERIFIED (flyx PR 119).
Classification table present (all candidates no-op today); follow-up tickets
deferred to released weights, per acceptance.

Gates: doc-only; `bun run audit:plan-refs` + `bun run plan:index:check`
PASS (~0.2 s each).

Risks: none.
