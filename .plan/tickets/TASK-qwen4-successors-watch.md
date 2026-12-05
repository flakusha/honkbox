# TASK: Research note — dense Qwen4 / Coder / Embedding / Image successors

Status: proposed
Priority: P3
Epic: epic-qwen4-support
Owner: unassigned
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

- [ ] Dated note in `.tmp/research/` with HF API query evidence and links.
- [ ] Each candidate release classified: no-op / vendor-bump / ash family candidate.
- [ ] UNVERIFIED community hints kept explicitly marked as such.
